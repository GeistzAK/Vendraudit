"""Evaluate every detector of a run (E1) and save the metrics, curves and run record."""

import json
import subprocess
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve

from vendraudit.evaluation.metrics import evaluate
from vendraudit.scoring.score_file import find_detectors, load_scores

NAMES = {"rules": "Rules", "iforest": "Isolation Forest", "boosting": "Gradient boosting",
         "graph": "Graph features", "gnn": "GNN", "combined": "Combined"}
# Each detector keeps its colour in every chart.
COLOURS = {"rules": "#257de0", "iforest": "#f47230", "boosting": "#00b894",
           "combined": "#f2a600", "graph": "#ee7fac", "gnn": "#008a17"}


def run_evaluation(run_id, config, root, split="val"):
    """Evaluate the invoice scores of one run on one split and return the metrics table."""
    root, paths = Path(root), config["paths"]
    score_folder, processed = root / paths["scores"], root / paths["processed"]
    detectors = find_detectors(run_id, score_folder)
    if not detectors:
        raise FileNotFoundError(f"No score files for run '{run_id}' in {score_folder}.")
    labels = pd.read_parquet(processed / "label.parquet").query("entity_type == 'invoice'")
    chosen = pd.read_parquet(processed / "split.parquet").query("split == @split")
    labels = labels[labels["record_id"].isin(chosen["record_id"])]

    tables, curves = [], {}
    for detector in detectors:
        scores = load_scores(detector, run_id, score_folder).query("entity_type == 'invoice'")
        table = evaluate(scores, labels, config["evaluation"]["budgets"])
        table.insert(0, "run_id", run_id)
        table.insert(1, "split", split)
        table.insert(2, "detector", detector)
        tables.append(table)
        joined = labels.merge(scores, on="record_id")
        precision, recall, _ = precision_recall_curve(joined["is_fraud"], joined["score"])
        curves[detector] = (recall, precision, table["value"].iloc[0])
    metrics = pd.concat(tables, ignore_index=True)

    results = root / paths["results"]
    results.mkdir(parents=True, exist_ok=True)
    # Validation and test results sit side by side, so one never overwrites the other.
    name = f"{run_id}_{split}"
    metrics.to_csv(results / f"metrics_{name}.csv", index=False, float_format="%.4f", lineterminator="\n")
    draw_curves(curves, labels["is_fraud"].mean(), f"{split} set, run {run_id}").savefig(
        results / f"pr_curves_{name}.png", dpi=150)
    record = {"run_id": run_id, "split": split, "records": len(labels), "detectors": detectors,
              "seed": config["run"]["seed"], "dataset": dataset_version(root / paths["raw"]),
              "git": git_state(root), "config": config}
    (results / f"run_{name}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return metrics


def draw_curves(curves, random_rate, subtitle):
    ink, muted = "#191919", "#666666"
    fig = Figure(figsize=(8, 5.4), layout="constrained", facecolor="#ffffff")
    ax = fig.subplots()
    ax.axhline(random_rate, color=muted, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1,
               label=f"Random ranking ({random_rate:.2f})")
    for detector, (recall, precision, area) in curves.items():
        ax.plot(recall, precision, color=COLOURS[detector], linewidth=2, drawstyle="steps-post",
                label=f"{NAMES[detector]} (PR-AUC {area:.2f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.set_xlabel("Recall: share of all labelled fraud found", color=muted)
    ax.set_ylabel("Precision: share of picks labelled fraud", color=muted)
    ax.set_title(f"Precision and recall by detector\n{subtitle}", loc="left", color=ink, fontsize=11)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color("#c2c2c2")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncols=2, frameon=False, labelcolor=ink)
    return fig


def dataset_version(raw):
    files = [raw / "manifest.json", *sorted(raw.glob("*/manifest.json"))]
    for path in files:
        if path.is_file():
            info = json.loads(path.read_text(encoding="utf-8"))
            return {key: info.get(key) for key in ("version", "generated_utc")}
    return None


def git_state(root):
    """The commit the code was at, and whether it had uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return None
