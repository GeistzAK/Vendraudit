"""The shared score file. Every detector writes it; evaluation, combining and the app read it.

Write:  save_scores(make_scores("iforest", run_id, ids, scores, flagged, reasons), folder)
Read:   load_scores("iforest", run_id, folder)
"""

import json
from pathlib import Path

import pandas as pd

COLUMNS = ["run_id", "record_id", "entity_type", "detector", "score", "flagged", "reasons", "signals"]
DETECTORS = ["rules", "iforest", "boosting", "graph", "gnn", "combined"]
ENTITIES = ["invoice", "vendor"]


def make_scores(detector, run_id, record_ids, scores, flagged, reasons, signals=None, entity_type="invoice"):
    """Build a score table. `reasons` is a list of strings per record, most important first."""
    record_ids = list(record_ids)
    signals = [{}] * len(record_ids) if signals is None else signals
    df = pd.DataFrame({
        "run_id": str(run_id), "record_id": record_ids, "entity_type": entity_type, "detector": detector,
        "score": list(scores), "flagged": list(flagged),
        "reasons": [json.dumps(list(r), ensure_ascii=False) for r in reasons],
        "signals": [json.dumps(s, ensure_ascii=False, sort_keys=True) for s in signals],
    }, columns=COLUMNS)
    df = df.astype({"score": "float64", "flagged": "bool"})
    return check_scores(df)


def check_scores(df):
    """Raise ValueError if the table breaks the contract, or return it unchanged."""
    if list(df.columns) != COLUMNS:
        raise ValueError(f"A score file needs exactly these columns: {', '.join(COLUMNS)}.")
    problems = []
    if df[COLUMNS].isna().any().any():
        problems.append("no value may be empty")
    if not df["score"].between(0, 1).all():
        problems.append("every score must be between 0 and 1")
    if df["flagged"].dtype != bool:
        problems.append("flagged must be true or false")
    if not df["detector"].isin(DETECTORS).all() or df["detector"].nunique() > 1:
        problems.append(f"detector must be one of {', '.join(DETECTORS)}")
    if df["run_id"].nunique() > 1:
        problems.append("a file holds one run only")
    if not df["entity_type"].isin(ENTITIES).all():
        problems.append("entity_type must be invoice or vendor")
    if df.duplicated(["entity_type", "record_id"]).any():
        problems.append("each record may appear only once")
    if (df["flagged"] & (df["reasons"] == "[]")).any():
        problems.append("every flagged record needs at least one reason")
    if problems:
        raise ValueError("Score file problem: " + "; ".join(problems) + ".")
    return df


def score_path(detector, run_id, folder):
    return Path(folder) / f"{detector}_{run_id}.parquet"


def save_scores(df, folder):
    """Save as <detector>_<run_id>.parquet and return the path."""
    check_scores(df)
    if df.empty:
        raise ValueError("There are no scores to save.")
    path = score_path(df["detector"].iloc[0], df["run_id"].iloc[0], folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_scores(detector, run_id, folder):
    return check_scores(pd.read_parquet(score_path(detector, run_id, folder)))


def find_detectors(run_id, folder):
    """Detectors that have a score file for this run, in a fixed order."""
    return [d for d in DETECTORS if score_path(d, run_id, folder).is_file()]
