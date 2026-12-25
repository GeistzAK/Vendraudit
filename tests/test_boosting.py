import copy
import json

import numpy as np
import pandas as pd
import pytest

from vendraudit.data.splits import make_splits
from vendraudit.detectors import boosting
from vendraudit.features.record_features import FEATURE_SETS, KAGGLE_COLUMNS, feature_names, feature_phrases
from vendraudit.scoring.score_file import load_scores, score_path

FEATURES = {"count_windows_days": [7, 30], "department_window_days": 90,
            "round_amount_multiple": 100, "min_earlier_invoices": 5}
CONFIG = {
    "run": {"seed": 42},
    "paths": {"raw": "raw", "processed": "processed", "scores": "scores", "results": "results"},
    "evaluation": {"budgets": [0.01, 0.05]},
    "boosting": {
        "library": "xgboost", "feature_set": "all", "features": FEATURES, "trials": 3,
        "search": {"max_depth": [2, 3], "learning_rate": [0.05, 0.3], "min_child_weight": [1, 10],
                   "subsample": [0.6, 1.0], "colsample_bytree": [0.6, 1.0]},
        "max_trees": 30, "early_stopping_rounds": 5, "threads": 1, "reasons_per_invoice": 3},
}


@pytest.fixture
def root(tmp_path):
    """300 invoices from 10 suppliers. Large amounts are labelled as fraud."""
    rng, n = np.random.default_rng(0), 300
    ids = [f"I{i:03}" for i in range(n)]
    amount = rng.lognormal(8, 1, n).round(2)
    tables = {
        "invoice": pd.DataFrame({
            "invoice_id": ids, "vendor_id": [f"S{i}" for i in rng.integers(10, size=n)],
            "department": [f"D{i}" for i in rng.integers(4, size=n)],
            "date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"), "amount": amount}),
        "source_invoice": pd.DataFrame({
            "invoice_id": ids, "payment_terms": "NET30", "invoice_type": "GOODS",
            "submission_hour": rng.integers(0, 24, n).astype(float), **{c: 0.0 for c in KAGGLE_COLUMNS}}),
        "source_vendor": pd.DataFrame({
            "vendor_id": [f"S{i}" for i in range(10)], "supplier_country": "ZA", "supplier_age_days": 400.0,
            "supplier_risk_score": 0.1, "blacklisted_flag": 0.0}),
        "label": pd.DataFrame({"record_id": ids, "entity_type": "invoice", "is_fraud": amount > np.quantile(amount, 0.8)}),
    }
    tables["split"] = make_splits(tables["label"], [0.6, 0.2, 0.2], 42)
    (tmp_path / "processed").mkdir()
    for name, df in tables.items():
        df.to_parquet(tmp_path / "processed" / f"{name}.parquet", index=False)
    return tmp_path


def config(**changes):
    out = copy.deepcopy(CONFIG)
    out["boosting"].update(changes)
    return out


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_writes_a_valid_score_file(root, feature_set):
    record = boosting.run("t", config(feature_set=feature_set), root)
    scores = load_scores("boosting", "t", root / "scores")      # load_scores checks the format
    assert len(scores) == 300 and set(scores["entity_type"]) == {"invoice"}
    assert record["best_trial"]["val_pr_auc"] > 0.8             # the labels follow the amount
    signals = json.loads(scores["signals"].iloc[0])
    assert set(signals) == {*feature_names(FEATURES, feature_set), "starting_value"}


def test_contributions_add_up_to_the_score(root):
    boosting.run("t", CONFIG, root)
    scores = load_scores("boosting", "t", root / "scores")
    log_odds = scores["signals"].map(lambda s: sum(json.loads(s).values()))
    assert np.allclose(1 / (1 + np.exp(-log_odds)), scores["score"], atol=1e-3)


def test_flags_the_top_share_of_validation_and_records_the_cutoff(root):
    boosting.run("t", CONFIG, root)
    record = json.loads((root / "results" / "boosting_t.json").read_text())
    scores = load_scores("boosting", "t", root / "scores").set_index("record_id")
    split = pd.read_parquet(root / "processed" / "split.parquet").set_index("record_id")["split"]
    val = scores.loc[split.index[split == "val"], "score"]
    assert (val > record["cutoff"]).sum() < 3 <= (val >= record["cutoff"]).sum()       # 5% of 60
    assert (scores["flagged"] == (scores["score"] >= record["cutoff"])).all()
    assert record["note"] == boosting.LEAKAGE_NOTE


def test_every_flagged_invoice_has_a_plain_reason(root):
    boosting.run("t", CONFIG, root)
    scores = load_scores("boosting", "t", root / "scores")
    reasons = scores["reasons"].map(json.loads)
    assert scores["flagged"].any()
    assert reasons[scores["flagged"]].map(len).between(1, 3).all()
    names = feature_names(FEATURES, "all")
    for text in reasons.explode().dropna().unique():
        assert "_" not in text and "SHAP" not in text and text not in names


def test_reasons_are_the_strongest_upward_pushes():
    names = ["amount", "amount_log", "amount_ratio_history", "blacklisted_flag"]
    features = pd.DataFrame([[840.0, np.log1p(840), 4.2, 0.0]] * 2, columns=names)
    pushed = np.array([[0.3, 0.3, 0.5, -2.0], [-1.0, 0.2, -0.1, -2.0]])
    phrases = feature_phrases(FEATURES)
    assert boosting.make_reasons(features, pushed, phrases, 3) == [
        ["Invoice amount is 840.00", "Amount is 4.2 times this supplier's usual invoice"], []]


def test_same_seed_gives_identical_files(root):
    boosting.run("t", CONFIG, root)
    path = score_path("boosting", "t", root / "scores")
    first = path.read_bytes()
    boosting.run("t", CONFIG, root)
    assert path.read_bytes() == first


def test_test_labels_are_not_used(root):
    boosting.run("t", CONFIG, root)
    path = score_path("boosting", "t", root / "scores")
    first = path.read_bytes()
    split = pd.read_parquet(root / "processed" / "split.parquet")
    labels = pd.read_parquet(root / "processed" / "label.parquet")
    is_test = labels["record_id"].isin(split.loc[split["split"] == "test", "record_id"])
    labels.loc[is_test, "is_fraud"] = ~labels.loc[is_test, "is_fraud"]
    labels.to_parquet(root / "processed" / "label.parquet", index=False)
    boosting.run("t", CONFIG, root)
    assert path.read_bytes() == first


def test_search_stays_in_range():
    rng, search = np.random.default_rng(0), CONFIG["boosting"]["search"]
    drawn = pd.DataFrame([boosting.draw_params(search, rng) for _ in range(200)])
    for name, (low, high) in search.items():
        assert drawn[name].between(low, high).all()
    assert set(drawn["max_depth"]) == {2, 3}


def test_other_libraries_are_rejected(root):
    with pytest.raises(ValueError, match="boosting.library"):
        boosting.run("t", config(library="lightgbm"), root)
