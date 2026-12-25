"""Train, validation and test sets, stratified so each keeps the same fraud rate."""

import pandas as pd
from sklearn.model_selection import train_test_split

NAMES = ["train", "val", "test"]


def make_splits(labels, shares, seed):
    """Return record_id and split for every labelled invoice. Row order doesn't matter."""
    if not isinstance(shares, (list, tuple)) or len(shares) != 3 or abs(sum(shares) - 1) > 1e-9 or min(shares) <= 0:
        raise ValueError("evaluation.split in config.yaml must be three shares that add up to 1, e.g. [0.6, 0.2, 0.2].")
    df = labels.loc[labels["entity_type"] == "invoice", ["record_id", "is_fraud"]].sort_values("record_id")
    train, rest = train_test_split(df, train_size=shares[0], stratify=df["is_fraud"], random_state=seed)
    val, test = train_test_split(rest, train_size=shares[1] / (shares[1] + shares[2]),
                                 stratify=rest["is_fraud"], random_state=seed)
    parts = [part[["record_id"]].assign(split=name) for name, part in zip(NAMES, [train, val, test])]
    return pd.concat(parts).sort_values("record_id", ignore_index=True)
