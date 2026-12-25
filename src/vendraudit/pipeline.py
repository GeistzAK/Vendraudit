"""Run every detector for one run ID, combine them, and evaluate on validation.

python -m vendraudit.pipeline --run-id c1-all
python -m vendraudit.pipeline --run-id c1-norule

The feature set comes from boosting.runs in config.yaml. It never evaluates the test set.
"""

import argparse
import copy
from pathlib import Path

import yaml

from vendraudit.detectors import boosting, isolation_forest, rules
from vendraudit.evaluation.experiments import NAMES, run_evaluation
from vendraudit.features.record_features import FEATURE_SETS
from vendraudit.scoring import combine

ROOT = Path(__file__).resolve().parents[2]
METRICS = {"pr_auc": "PR-AUC", "precision_at_k": "Precision", "recall_at_k": "Recall"}


def run(run_id, config, root, feature_set=None):
    """Save all score files and the validation results. Returns the metrics table."""
    root, config = Path(root), copy.deepcopy(config)
    settings = config["boosting"]
    settings["feature_set"] = feature_set or settings["runs"].get(run_id, settings["feature_set"])
    for name, step in [("Rules", rules), ("Isolation Forest", isolation_forest), ("Gradient boosting", boosting),
                       ("Combined", combine)]:
        print(f"{run_id}: {name}", flush=True)
        step.run(run_id, config, root)
    # The evaluation module's own files don't carry the leakage line, so they go to a folder Git ignores.
    paths = config["paths"] | {"results": config["paths"]["evaluation_files"]}
    metrics = run_evaluation(run_id, config | {"paths": paths}, root, "val")
    path = root / config["paths"]["results"] / f"validation_{run_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary(run_id, settings["feature_set"], metrics), encoding="utf-8", newline="\n")
    return metrics


def summary(run_id, feature_set, metrics):
    """The metrics of every detector next to a random ranking, as Markdown."""
    detectors = list(metrics["detector"].unique())
    lines = [f"# Validation results: {run_id}", "", f"**{boosting.LEAKAGE_NOTE}**", "",
             f"Gradient boosting used the `{feature_set}` features. Rules and Isolation Forest don't depend on that "
             "choice. Rules, Isolation Forest and Combined are the Capstone 1 versions of Reeva's and Aditya's parts.", "",
             "| Measure | " + " | ".join(NAMES[d] for d in detectors) + " | Random | Perfect |",
             "| --- |" + " --- |" * (len(detectors) + 2)]
    for (metric, budget), rows in metrics.groupby(["metric", "budget"], sort=False, dropna=False):
        name = METRICS[metric] + ("" if metric == "pr_auc" else f", top {budget:.0%}")
        values = [*rows.set_index("detector").loc[detectors, "value"], rows["random"].iloc[0], rows["perfect"].iloc[0]]
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Run every detector and evaluate on validation.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, help="default: boosting.runs in config.yaml")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    metrics = run(args.run_id, config, ROOT, args.feature_set)
    print(metrics.drop(columns=["run_id", "split"]).round(4).to_string(index=False, na_rep=""))
    print(f"\n{boosting.LEAKAGE_NOTE}")


if __name__ == "__main__":
    main()
