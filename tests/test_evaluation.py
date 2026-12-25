import json

import numpy as np
import pandas as pd
import pytest

from vendraudit.data.splits import make_splits
from vendraudit.evaluation.experiments import run_evaluation
from vendraudit.evaluation.metrics import budget_to_k, evaluate, hits_at_k
from vendraudit.scoring.score_file import find_detectors, load_scores, make_scores, save_scores


def test_precision_and_recall_at_k_on_a_hand_checked_example():
    # Top 4 of 10 by score are fraud, not, fraud, fraud. There are 5 fraud records in all.
    truth = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
    labels = pd.DataFrame({"record_id": list("abcdefghij"), "is_fraud": [bool(t) for t in truth]})
    scores = pd.DataFrame({"record_id": list("abcdefghij"), "score": np.arange(10, 0, -1) / 10})
    out = evaluate(scores.sample(frac=1, random_state=1), labels, [0.4]).set_index("metric")
    assert out.loc["precision_at_k", ["value", "random", "perfect"]].tolist() == [0.75, 0.5, 1.0]
    assert out.loc["recall_at_k", ["value", "random", "perfect"]].tolist() == [0.6, 0.4, 0.8]
    # Precision at each fraud record: 1/1, 2/3, 3/4, 4/6, 5/9
    assert out.loc["pr_auc", "value"] == pytest.approx((1 + 2 / 3 + 3 / 4 + 4 / 6 + 5 / 9) / 5)


def test_ties_do_not_depend_on_row_order():
    # One clear hit, then 4 tied records of which 1 is fraud, for the 2 places left.
    truth, scores = [1, 1, 0, 0, 0, 1], [0.9, 0.5, 0.5, 0.5, 0.5, 0.1]
    assert hits_at_k(truth, scores, 3) == pytest.approx(1 + 2 * 0.25)
    assert hits_at_k(truth[::-1], scores[::-1], 3) == pytest.approx(1.5)


def test_same_score_everywhere_equals_random():
    labels = pd.DataFrame({"record_id": range(100), "is_fraud": [i % 5 == 0 for i in range(100)]})
    out = evaluate(labels.assign(score=0.5), labels, [0.05])
    assert out["value"].tolist() == pytest.approx(out["random"].tolist())


@pytest.mark.parametrize("budget, n, k", [(0.01, 60000, 600), (0.07, 100, 7), (0.01, 150, 2), (0.01, 5, 1)])
def test_k_rounds_up(budget, n, k):
    assert budget_to_k(budget, n) == k


def test_missing_scores_are_an_error():
    labels = pd.DataFrame({"record_id": ["a", "b"], "is_fraud": [True, False]})
    with pytest.raises(ValueError, match="1 of 2 records have no score"):
        evaluate(pd.DataFrame({"record_id": ["a"], "score": [0.1]}), labels, [0.5])


def make_labels(n=1000):
    return pd.DataFrame({"record_id": [f"I{i:04}" for i in range(n)], "entity_type": "invoice",
                         "is_fraud": [i % 5 == 0 for i in range(n)]})


def test_split_sizes_fraud_rate_and_repeatability():
    labels = make_labels()
    split = make_splits(labels, [0.6, 0.2, 0.2], seed=42)
    assert split["split"].value_counts().to_dict() == {"train": 600, "val": 200, "test": 200}
    assert split["record_id"].is_unique
    assert labels.merge(split).groupby("split")["is_fraud"].mean().tolist() == [0.2] * 3
    shuffled = labels.sample(frac=1, random_state=3)
    pd.testing.assert_frame_equal(split, make_splits(shuffled, [0.6, 0.2, 0.2], seed=42))
    assert not split.equals(make_splits(labels, [0.6, 0.2, 0.2], seed=1))


@pytest.mark.parametrize("shares", [None, [0.6, 0.4], [0.6, 0.3, 0.2]])
def test_bad_split_setting_is_an_error(shares):
    with pytest.raises(ValueError, match="evaluation.split"):
        make_splits(make_labels(), shares, seed=42)


def test_score_file_round_trip(tmp_path):
    made = make_scores("rules", "r1", ["a", "b"], [1, 0], [True, False], [["Possible duplicate"], []], [{"rule": "R1"}, {}])
    assert save_scores(made, tmp_path).name == "rules_r1.parquet"
    pd.testing.assert_frame_equal(load_scores("rules", "r1", tmp_path), made)
    assert json.loads(made["reasons"][0]) == ["Possible duplicate"]
    assert find_detectors("r1", tmp_path) == ["rules"]


@pytest.mark.parametrize("change, message", [
    ({"scores": [1.2, 0]}, "between 0 and 1"),
    ({"scores": [None, 0]}, "empty"),
    ({"record_ids": ["a", "a"]}, "only once"),
    ({"detector": "magic"}, "detector must be"),
    ({"reasons": [[], []]}, "at least one reason"),
    ({"entity_type": "payment"}, "entity_type"),
])
def test_score_file_rejects(change, message):
    good = {"detector": "rules", "run_id": "r1", "record_ids": ["a", "b"], "scores": [1, 0],
            "flagged": [True, False], "reasons": [["why"], []]}
    with pytest.raises(ValueError, match=message):
        make_scores(**(good | change))


def test_run_evaluation_uses_only_the_chosen_split_and_saves_everything(tmp_path):
    config = {"run": {"seed": 42}, "evaluation": {"budgets": [0.05], "split": [0.6, 0.2, 0.2]},
              "paths": {"raw": "raw", "processed": "processed", "scores": "scores", "results": "results"}}
    labels = make_labels()
    split = make_splits(labels, [0.6, 0.2, 0.2], 42)
    (tmp_path / "processed").mkdir()
    labels.to_parquet(tmp_path / "processed/label.parquet")
    split.to_parquet(tmp_path / "processed/split.parquet")
    # Perfect on validation, backwards elsewhere.
    right = labels["is_fraud"].astype(float)
    score = right.where(labels["record_id"].map(split.set_index("record_id")["split"]) == "val", 1 - right)
    save_scores(make_scores("boosting", "r1", labels["record_id"], score, [False] * 1000, [[]] * 1000), tmp_path / "scores")
    val = run_evaluation("r1", config, tmp_path)
    assert val["value"].tolist() == pytest.approx(val["perfect"].tolist())
    saved = (tmp_path / "results/metrics_r1_val.csv").read_bytes()
    assert run_evaluation("r1", config, tmp_path, "test").query("metric == 'precision_at_k'")["value"].item() == 0
    run_evaluation("r1", config, tmp_path)
    assert (tmp_path / "results/metrics_r1_val.csv").read_bytes() == saved
    assert (tmp_path / "results/pr_curves_r1_val.png").stat().st_size > 0
    assert json.loads((tmp_path / "results/run_r1_val.json").read_text())["records"] == 200
