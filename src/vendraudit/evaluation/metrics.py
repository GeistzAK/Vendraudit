"""PR-AUC, precision@k and recall@k, each next to a random and a perfect ranking."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def budget_to_k(budget, n):
    """k = ceil(budget * n). Rounded first so 0.07 * 100 gives 7, not 8."""
    return math.ceil(round(budget * n, 9))


def hits_at_k(truth, scores, k):
    """Fraud records in the top k.

    When records tie at the cut-off, this is the average over every way to order them,
    so a detector with many equal scores (such as rules) gains nothing from row order.
    """
    truth, scores = np.asarray(truth, dtype=bool), np.asarray(scores, dtype=float)
    if not 1 <= k <= len(scores):
        raise ValueError(f"k must be between 1 and {len(scores)}.")
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    above, tied = scores > cutoff, scores == cutoff
    return truth[above].sum() + (k - above.sum()) * truth[tied].mean()


def evaluate(scores, labels, budgets):
    """Score one detector.

    scores: record_id, score.  labels: record_id, is_fraud.  Every labelled record needs a score.
    """
    df = labels[["record_id", "is_fraud"]].merge(
        scores[["record_id", "score"]], on="record_id", how="left", validate="one_to_one")
    missing = df["score"].isna().sum()
    if missing:
        raise ValueError(f"{missing:,} of {len(df):,} records have no score.")
    truth, n, fraud = df["is_fraud"].astype(bool), len(df), int(df["is_fraud"].sum())
    if fraud == 0:
        raise ValueError("No record is labelled as fraud, so ranking can't be evaluated.")
    rate = fraud / n
    rows = [{"metric": "pr_auc", "value": average_precision_score(truth, df["score"]), "random": rate, "perfect": 1.0}]
    for budget in budgets:
        k = budget_to_k(budget, n)
        hits, best = hits_at_k(truth, df["score"], k), min(k, fraud)
        rows.append({"metric": "precision_at_k", "budget": budget, "k": k,
                     "value": hits / k, "random": rate, "perfect": best / k})
        rows.append({"metric": "recall_at_k", "budget": budget, "k": k,
                     "value": hits / fraud, "random": k / n, "perfect": best / fraud})
    out = pd.DataFrame(rows, columns=["metric", "budget", "k", "value", "random", "perfect"])
    return out.astype({"budget": "float64", "k": "Int64"})
