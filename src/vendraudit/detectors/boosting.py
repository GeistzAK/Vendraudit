"""Gradient boosting on the record features.

python -m vendraudit.detectors.boosting --run-id c1-all
python -m vendraudit.detectors.boosting --run-id c1-norule --feature-set no_rule_columns

Trains on `train` and tunes on `val`. Test invoices get a score, but their labels are never read.
Saves the score file and results/boosting_<run_id>.json (settings, trials and cut-off).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.metrics import average_precision_score

from vendraudit.evaluation.experiments import dataset_version, git_state
from vendraudit.evaluation.metrics import budget_to_k
from vendraudit.features.record_features import FEATURE_SETS, build_features, describe, feature_phrases, load_tables
from vendraudit.scoring.reasons import pick, with_fact
from vendraudit.scoring.score_file import make_scores, save_scores

ROOT = Path(__file__).resolve().parents[3]
LEAKAGE_NOTE = "Labels leak (E2); these results test the pipeline, not detection ability."
NO_REASON = "No single detail stands out, but the details together look unusual"


def run(run_id, config, root):
    """Train, score every invoice, and save the scores and run record. Returns the record."""
    root, paths, settings = Path(root), config["paths"], config["boosting"]
    if settings["library"] != "xgboost":
        raise ValueError("boosting.library in config.yaml must be xgboost.")
    code = git_state(root)
    processed = root / paths["processed"]
    features = build_features(load_tables(processed), settings)
    labels = load_labels(processed)
    parts = {name: labels.loc[labels["split"] == name].set_index("record_id")["is_fraud"] for name in ["train", "val"]}

    model, record = train(features, parts["train"], parts["val"], settings, config["run"]["seed"])
    data = xgb.DMatrix(features)
    best = (0, model.best_iteration + 1)
    scores = pd.Series(model.predict(data, iteration_range=best), index=features.index).astype("float64")

    budget = max(config["evaluation"]["budgets"])
    cutoff = top_share_cutoff(scores[parts["val"].index], budget)
    flagged = scores >= cutoff
    contributions = explain(model, features, scores, settings.get("explain_share", 1), best)
    reasons = make_reasons(features, contributions[:, :-1], flagged, feature_phrases(settings["features"]),
                           config["reasons"])
    save_scores(make_scores("boosting", run_id, features.index, scores, flagged, reasons,
                            make_signals(features.columns, contributions)), root / paths["scores"])

    record = {
        "note": LEAKAGE_NOTE, "run_id": run_id, "detector": "boosting", "feature_set": settings["feature_set"],
        "features": list(features.columns), "seed": config["run"]["seed"],
        "cutoff": cutoff, "cutoff_budget": budget, "cutoff_from": "val",
        "flagged_share": {"val": float(flagged[parts["val"].index].mean()), "all": float(flagged.mean())},
        **record, "dataset": dataset_version(root / paths["raw"]), "git": code, "settings": settings,
    }
    path = root / paths["results"] / f"boosting_{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return record


def explain(model, features, scores, share, trees):
    """Each feature's contribution to the score, for the riskiest `share` of invoices. The rest stay empty.

    This is the slowest step, so it uses every core. Each invoice is explained on its own, so the
    number of threads doesn't change the result.
    """
    wanted = (scores >= top_share_cutoff(scores, share)).to_numpy()
    out = np.full((len(features), features.shape[1] + 1), np.nan, dtype="float32")
    model.set_param({"nthread": os.cpu_count()})
    out[wanted] = model.predict(xgb.DMatrix(features[wanted]), pred_contribs=True, iteration_range=trees)
    return out


def load_labels(processed):
    """Train and validation labels only."""
    split = pd.read_parquet(processed / "split.parquet").query("split in ['train', 'val']")
    labels = pd.read_parquet(processed / "label.parquet").query("entity_type == 'invoice'")
    return split.merge(labels[["record_id", "is_fraud"]], on="record_id", validate="one_to_one")


def train(features, y_train, y_val, settings, seed):
    """Random search. Keeps the model with the best validation PR-AUC, and records every trial."""
    train_data = xgb.DMatrix(features.loc[y_train.index], label=y_train)
    val_data = xgb.DMatrix(features.loc[y_val.index], label=y_val)
    fixed = {
        "objective": "binary:logistic", "tree_method": "hist", "eval_metric": "logloss",
        "scale_pos_weight": float((~y_train).sum() / y_train.sum()), "seed": seed, "nthread": settings["threads"],
    }
    rng = np.random.default_rng(seed)
    best, trials = None, []
    for _ in range(settings["trials"]):
        params = draw_params(settings["search"], rng)
        model = xgb.train(fixed | params, train_data, num_boost_round=settings["max_trees"],
                          evals=[(val_data, "val")], early_stopping_rounds=settings["early_stopping_rounds"],
                          verbose_eval=False)
        predicted = model.predict(val_data, iteration_range=(0, model.best_iteration + 1))
        pr_auc = float(average_precision_score(y_val, predicted))
        trials.append(params | {"trees": model.best_iteration + 1, "val_logloss": model.best_score, "val_pr_auc": pr_auc})
        if best is None or pr_auc > best[0]:
            best = (pr_auc, model, trials[-1])
    return best[1], {"fixed_params": fixed, "best_trial": best[2], "trials": trials}


def draw_params(search, rng):
    def uniform(name):
        return float(rng.uniform(*search[name]))
    return {
        "max_depth": int(rng.integers(search["max_depth"][0], search["max_depth"][1], endpoint=True)),
        "learning_rate": float(np.exp(rng.uniform(*np.log(search["learning_rate"])))),
        "min_child_weight": uniform("min_child_weight"),
        "subsample": uniform("subsample"),
        "colsample_bytree": uniform("colsample_bytree"),
    }


def top_share_cutoff(scores, share):
    """The score of the last invoice inside the top `share`."""
    return float(scores.sort_values(ascending=False).iloc[budget_to_k(share, len(scores)) - 1])


def make_reasons(features, contributions, flagged, phrases, limits):
    """For each invoice, the features that raised its score most, in plain words, strongest first."""
    names, raised = list(features.columns), np.nan_to_num(contributions.astype("float64"))
    # The amount and its log say the same thing, so they count as one reason.
    amount, amount_log = names.index("amount"), names.index("amount_log")
    raised[:, amount] += raised[:, amount_log]
    raised[:, amount_log] = 0
    reasons = []
    for row, pushed, flag in zip(features.to_numpy(), raised, flagged):
        found = [describe(names[i], row[i], phrases, row[amount]) for i in pick(pushed, limits, always_one=flag)]
        reasons.append(found or ([with_fact(NO_REASON, row[amount])] if flag else []))
    return reasons


def make_signals(names, contributions):
    """Raw contributions to the log-odds, plus the starting value, for the team. Empty if not explained."""
    names = [*names, "starting_value"]
    known = ~np.isnan(contributions[:, 0])
    return [dict(zip(names, row)) if k else {} for k, row in zip(known, np.round(contributions.astype("float64"), 4).tolist())]


def main():
    parser = argparse.ArgumentParser(description="Train gradient boosting and save its scores.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, help="default: boosting.feature_set in config.yaml")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if args.feature_set:
        config["boosting"]["feature_set"] = args.feature_set
    record = run(args.run_id, config, ROOT)
    best = record["best_trial"]
    print(f"{args.run_id} ({record['feature_set']}): validation PR-AUC {best['val_pr_auc']:.4f}, "
          f"{best['trees']} trees, cut-off {record['cutoff']:.4f}")
    print(LEAKAGE_NOTE)


if __name__ == "__main__":
    main()
