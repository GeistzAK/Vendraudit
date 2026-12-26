# Capstone 1 version of Reeva's part (Isolation Forest). Reeva owns and presents this part;
# the code was written by Himanshu with Claude Code. Settings and reasons: docs/placeholder_defaults.md.
"""Isolation Forest: finds invoices that are easy to separate from the rest. It never sees labels.

The forest, the values that fill gaps, the score range and the cut-off all come from train only.
Settings: placeholders.isolation_forest in config.yaml; the reasons: docs/placeholder_defaults.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from vendraudit.detectors.boosting import top_share_cutoff
from vendraudit.features.record_features import build_features, describe, feature_phrases, load_tables
from vendraudit.scoring.score_file import make_scores, save_scores


def run(run_id, config, root):
    """Fit on train, score every invoice and save the score file."""
    settings, paths = config["placeholders"]["isolation_forest"], config["paths"]
    processed = Path(root) / paths["processed"]
    features = build_features(load_tables(processed), config["boosting"] | {"feature_set": settings["feature_set"]})
    split = pd.read_parquet(processed / "split.parquet")
    train = features.loc[split.loc[split["split"] == "train", "record_id"]]

    middle = train.median()
    forest = IsolationForest(n_estimators=settings["n_estimators"],
                             max_samples=min(settings["max_samples"], len(train)), random_state=config["run"]["seed"])
    forest.fit(train.fillna(middle).to_numpy())
    raw = pd.Series(-forest.score_samples(features.fillna(middle).to_numpy()), index=features.index)
    low, high = raw[train.index].min(), raw[train.index].max()
    scores = ((raw - low) / (high - low)).clip(0, 1)
    flagged = scores >= top_share_cutoff(scores[train.index], settings["flag_share"])

    distance = ((features - train.mean()) / train.std().replace(0, np.nan)).fillna(0)
    phrases = feature_phrases(config["boosting"]["features"])
    reasons = make_reasons(features, distance.abs(), phrases, settings["reasons_per_invoice"])
    signals = distance.round(4).to_dict("records")
    return save_scores(make_scores("iforest", run_id, features.index, scores, flagged, reasons, signals),
                       Path(root) / paths["scores"])


def make_reasons(features, distance, phrases, count):
    """The features furthest from normal, in plain words. The amount and its log count as one."""
    names, distance = list(features.columns), distance.to_numpy().copy()
    amount, amount_log = names.index("amount"), names.index("amount_log")
    distance[:, amount] = np.maximum(distance[:, amount], distance[:, amount_log])
    distance[:, amount_log] = 0
    furthest = np.argsort(-distance, axis=1, kind="stable")[:, :count]
    return [[describe(names[i], row[i], phrases, row[amount]) for i in top]
            for row, top in zip(features.to_numpy(), furthest)]
