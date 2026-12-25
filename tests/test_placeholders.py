import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from small_data import CONFIG
from vendraudit import pipeline
from vendraudit.detectors import boosting, isolation_forest
from vendraudit.scoring import combine
from vendraudit.scoring.reasons import FACT
from vendraudit.scoring.score_file import find_detectors, load_scores, score_path

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def finished(root):
    pipeline.run("small", CONFIG, root)
    return root


def split_ids(root, name):
    split = pd.read_parquet(root / "processed" / "split.parquet")
    return split.loc[split["split"] == name, "record_id"]


def test_isolation_forest_writes_a_valid_score_file(root):
    isolation_forest.run("t", CONFIG, root)
    scores = load_scores("iforest", "t", root / "scores").set_index("record_id")
    train = scores.loc[split_ids(root, "train")]
    assert len(scores) == 300 and train["score"].min() == 0 and train["score"].max() == 1
    assert train["flagged"].sum() == 9           # 5% of 180
    assert scores["reasons"].map(json.loads).map(len).eq(2).all()


def test_isolation_forest_never_reads_labels(root):
    (root / "processed" / "label.parquet").unlink()
    isolation_forest.run("t", CONFIG, root)


def test_isolation_forest_names_the_features_furthest_from_normal():
    features = pd.DataFrame({"amount": [840.0], "amount_log": [6.7], "payment_terms_days": [90.0], "supplier_age_days": [30.0]})
    distance = pd.DataFrame({"amount": [0.1], "amount_log": [0.5], "payment_terms_days": [3.0], "supplier_age_days": [0.2]})
    phrases = isolation_forest.feature_phrases(CONFIG["boosting"]["features"])
    assert isolation_forest.make_reasons(features, distance, phrases, 2) == [
        ["Payment is due in 90 days", "Invoice amount is R 840.00"]]


def test_ranks_come_from_train_and_count_ties_as_half():
    train = pd.Series([0.0, 0.0, 0.25, 0.5])
    scores = pd.Series([0.0, 0.25, 0.4, 0.9], index=list("abcd"))
    assert combine.rank_normalise(scores, train).tolist() == [0.25, 0.625, 0.75, 1.0]


def combined_reasons(ranks, reasons, flagged=True):
    ranks = pd.DataFrame([ranks])
    columns = {name: pd.Series([texts]) for name, texts in reasons.items()}
    return combine.combine_reasons(ranks, columns, [flagged], CONFIG["reasons"])[0]


def test_combined_reasons_put_the_strongest_detector_first():
    reasons = {"rules": ["r1", "r2"], "iforest": ["i1"], "boosting": ["b1"]}
    assert combined_reasons({"rules": 0.7, "iforest": 0.8, "boosting": 0.99}, reasons) == ["b1", "i1", "r1"]


def test_combined_reasons_hide_weak_ones():
    reasons = {"rules": ["r1"], "iforest": ["i1"], "boosting": ["b1"]}
    assert combined_reasons({"rules": 0.3, "iforest": 0.52, "boosting": 0.99}, reasons) == ["b1"]    # 0.02 of 0.51
    assert combined_reasons({"rules": 0.3, "iforest": 0.4, "boosting": 0.45}, reasons, flagged=False) == []
    assert combined_reasons({"rules": 0.3, "iforest": 0.4, "boosting": 0.45}, reasons) == ["b1"]


def test_combined_reasons_do_not_repeat():
    reasons = {"rules": ["Amount is 4.2 times (R 420.00 against R 100.00)"],
               "boosting": ["Amount is 4.4 times (R 420.00 against R 95.45)", "b2"]}
    assert combined_reasons({"rules": 0.99, "boosting": 0.9}, reasons) == [reasons["rules"][0], "b2"]


def test_combined_file(finished):
    scores = load_scores("combined", "small", finished / "scores")
    invoices = scores[scores["entity_type"] == "invoice"].set_index("record_id")
    vendors = scores[scores["entity_type"] == "vendor"].set_index("record_id")
    assert len(invoices) == 300 and len(vendors) == 10
    signals = scores["signals"].map(json.loads)
    assert signals.map(lambda s: s["note"]).eq("Flags show risk for review. They do not prove fraud.").all()
    ranks = pd.DataFrame(signals[scores["entity_type"] == "invoice"].map(lambda s: s["ranks"]).tolist())
    assert np.allclose(ranks.mean(axis=1), invoices["score"], atol=1e-4)
    table = pd.read_parquet(finished / "processed" / "invoice.parquet").set_index("invoice_id")
    expected = invoices["score"].groupby(table["vendor_id"]).apply(lambda s: s.nlargest(3).mean())
    assert np.allclose(expected, vendors["score"].loc[expected.index])


def test_every_reason_has_a_fact_and_no_model_terms(finished):
    banned = ["_", "SHAP", "z-score", "feature", "model", "isolation", "probab", "gradient", "nan"]
    for detector in ["rules", "iforest", "boosting", "combined"]:
        scores = load_scores(detector, "small", finished / "scores")
        reasons = scores["reasons"].map(json.loads)
        assert reasons[scores["flagged"]].map(len).between(1, 4 if detector == "rules" else 3).all()
        for text in reasons.explode().dropna().unique():
            assert FACT.search(text), text
            assert not [word for word in banned if word.lower() in text.lower()], text


def test_pipeline_evaluates_validation_only_and_states_the_leakage(finished):
    assert find_detectors("small", finished / "scores") == ["rules", "iforest", "boosting", "combined"]
    text = (finished / "results" / "validation_small.md").read_text()
    assert boosting.LEAKAGE_NOTE in text and "| Random |" in text
    # Every file in results/ carries the line. The evaluation module's own files go elsewhere.
    assert all(boosting.LEAKAGE_NOTE in path.read_text() for path in (finished / "results").iterdir())
    assert not list(finished.rglob("*_test*"))


def test_pipeline_picks_the_feature_set_from_the_run_id(root):
    pipeline.run("small-norule", CONFIG, root)
    for path in [root / "results" / "boosting_small-norule.json", root / "evaluation" / "run_small-norule_val.json"]:
        record = json.loads(path.read_text())
        assert record.get("feature_set", record.get("config", {}).get("boosting", {}).get("feature_set")) == "no_rule_columns"


def test_pipeline_is_repeatable_and_ignores_test_labels(finished):
    paths = [score_path(d, "small", finished / "scores") for d in find_detectors("small", finished / "scores")]
    first = [path.read_bytes() for path in paths]
    labels = pd.read_parquet(finished / "processed" / "label.parquet")
    is_test = labels["record_id"].isin(split_ids(finished, "test"))
    labels.loc[is_test, "is_fraud"] = ~labels.loc[is_test, "is_fraud"]
    labels.to_parquet(finished / "processed" / "label.parquet", index=False)
    pipeline.run("small", copy.deepcopy(CONFIG), finished)
    assert [path.read_bytes() for path in paths] == first


def test_defaults_are_marked_as_proposed_and_owner_settings_stay_open():
    text = (REPO / "config.yaml").read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    lines = [line for line in text.split("\nplaceholders:\n")[1].splitlines() if line.startswith("    ")]
    assert len(lines) == sum(len(section) for section in config["placeholders"].values())
    assert all("# proposed by Himanshu, waiting for owner confirmation" in line for line in lines)
    assert set(config["rules"].values()) == set(config["scoring"].values()) == {None}
