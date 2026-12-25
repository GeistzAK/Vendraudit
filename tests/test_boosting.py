import copy
import json

import numpy as np
import pandas as pd
import pytest

from small_data import CONFIG, FEATURES
from vendraudit.detectors import boosting
from vendraudit.features.record_features import FEATURE_SETS, feature_names, feature_phrases
from vendraudit.scoring.reasons import FACT
from vendraudit.scoring.score_file import load_scores, score_path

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
        assert "_" not in text and "SHAP" not in text and text not in names and FACT.search(text)


NAMES = ["amount", "amount_log", "amount_ratio_history", "blacklisted_flag"]


def reasons_for(pushed, flagged):
    features = pd.DataFrame([[840.0, np.log1p(840), 4.2, 0.0]], columns=NAMES)
    return boosting.make_reasons(features, np.array([pushed]), [flagged], feature_phrases(FEATURES), CONFIG["reasons"])[0]


def test_reasons_are_the_strongest_upward_pushes():
    assert reasons_for([0.3, 0.3, 0.5, -2.0], False) == [
        "Invoice amount is R 840.00", "Amount is 4.2 times this supplier's usual invoice (R 840.00 against R 200.00)"]


def test_weak_reasons_are_hidden():
    assert reasons_for([0.96, 0.0, 0.04, 0.0], True) == ["Invoice amount is R 840.00"]
    assert len(reasons_for([0.94, 0.0, 0.06, 0.0], True)) == 2


def test_only_flagged_invoices_must_have_a_reason():
    assert reasons_for([-1.0, 0.2, -0.1, -2.0], False) == []
    assert reasons_for([-1.0, 0.2, -0.1, -2.0], True) == [f"{boosting.NO_REASON} (invoice amount R 840.00)"]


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
