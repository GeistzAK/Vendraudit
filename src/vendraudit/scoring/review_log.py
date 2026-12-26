# Capstone 1 version of Aditya's part (review log). Aditya owns and presents this part;
# the code was written by Himanshu with Claude Code. Settings and reasons: docs/placeholder_defaults.md.
"""The review log: one row for each decision a reviewer makes.

Rows are only ever added. A changed decision is a new row, so the last row for a record is the
current decision and the earlier ones show its history.
"""

import csv
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

COLUMNS = ["record_id", "entity_type", "decision", "dismiss_reason", "note", "reviewer", "timestamp",
           "score", "top_reason", "run_id"]
DECISIONS = ["investigate", "dismiss"]
DISMISS_REASONS = ["innocent_explanation", "data_error", "already_known", "other"]
ENTITIES = ["invoice", "vendor"]


def save_decision(path, *, record_id, entity_type, decision, reviewer, score, top_reason, run_id,
                  dismiss_reason=None, note=""):
    """Add one decision to the log at `path` (paths.review_log in config.yaml) and return the row."""
    problems = []
    for name, value in {"record_id": record_id, "reviewer": reviewer, "run_id": run_id}.items():
        if not str(value or "").strip():
            problems.append(f"{name} is required")
    if entity_type not in ENTITIES:
        problems.append(f"entity_type must be one of {', '.join(ENTITIES)}")
    if decision not in DECISIONS:
        problems.append(f"decision must be one of {', '.join(DECISIONS)}")
    if decision == "dismiss" and dismiss_reason not in DISMISS_REASONS:
        problems.append(f"dismissing needs a dismiss_reason: {', '.join(DISMISS_REASONS)}")
    if decision == "investigate" and dismiss_reason:
        problems.append("dismiss_reason is only for dismissed records")
    try:
        score = float(score)
        if not 0 <= score <= 1:
            problems.append("score must be between 0 and 1")
    except (TypeError, ValueError):
        problems.append("score must be a number")
    if problems:
        raise ValueError("Decision not saved: " + "; ".join(problems) + ".")

    row = dict(zip(COLUMNS, [record_id, entity_type, decision, dismiss_reason or "", note or "", reviewer,
                             datetime.now(timezone.utc).isoformat(timespec="seconds"), score, top_reason or "", run_id]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    if not is_new:
        with path.open(encoding="utf-8", newline="") as file:
            if next(csv.reader(file)) != COLUMNS:
                raise ValueError(f"Decision not saved: {path.name} has different columns.")
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return row


def load_log(path):
    """Every decision, oldest first. An empty table if there are none yet."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    log = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    return log.astype({"score": "float64"}).assign(timestamp=pd.to_datetime(log["timestamp"], utc=True))
