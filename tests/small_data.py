"""Settings and a small made-up dataset, shared by the detector and pipeline tests."""

import numpy as np
import pandas as pd

from vendraudit.data.splits import make_splits
from vendraudit.features.record_features import KAGGLE_COLUMNS

FEATURES = {"count_windows_days": [7, 30], "department_window_days": 90,
            "round_amount_multiple": 100, "min_earlier_invoices": 5, "approval_limit": 10000}
CONFIG = {
    "run": {"seed": 42},
    "paths": {"raw": "raw", "processed": "processed", "scores": "scores", "results": "results",
              "evaluation_files": "evaluation"},
    "evaluation": {"budgets": [0.01, 0.05]},
    "boosting": {
        "library": "xgboost", "feature_set": "all", "features": FEATURES, "trials": 3,
        "search": {"max_depth": [2, 3], "learning_rate": [0.05, 0.3], "min_child_weight": [1, 10],
                   "subsample": [0.6, 1.0], "colsample_bytree": [0.6, 1.0]},
        "max_trees": 30, "early_stopping_rounds": 5, "threads": 1,
        "runs": {"small-norule": "no_rule_columns"}},
    "reasons": {"min_share": 0.05, "max_count": 3},
    "placeholders": {
        "rules": {"duplicate_window_days": 30, "near_duplicate_window_days": 7, "near_duplicate_tolerance": 0.01,
                  "approval_limit": 10000, "split_window_days": 7, "split_min_invoices": 2, "split_lower_share": 0.8,
                  "high_amount_modified_zscore": 3.5, "high_amount_min_earlier": 5},
        "isolation_forest": {"feature_set": "no_rule_columns", "n_estimators": 20, "max_samples": 64,
                             "flag_share": 0.05, "reasons_per_invoice": 2},
        "combine": {"detectors": ["rules", "iforest", "boosting"], "vendor_top_invoices": 3, "flag_share": 0.05}},
}


def write_small_data(folder):
    """300 invoices from 10 suppliers. Large amounts are labelled as fraud."""
    rng, n = np.random.default_rng(0), 300
    ids = [f"I{i:03}" for i in range(n)]
    amount = rng.lognormal(8, 1, n).round(2)
    tables = {
        "invoice": pd.DataFrame({
            "invoice_id": ids, "vendor_id": [f"S{i}" for i in rng.integers(10, size=n)],
            "department": [f"D{i}" for i in rng.integers(4, size=n)],
            "date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"), "amount": amount}),
        "source_invoice": pd.DataFrame({
            "invoice_id": ids, "payment_terms": "NET30", "invoice_type": "GOODS",
            "submission_hour": rng.integers(0, 24, n).astype(float), **{c: 0.0 for c in KAGGLE_COLUMNS}}),
        "source_vendor": pd.DataFrame({
            "vendor_id": [f"S{i}" for i in range(10)], "supplier_country": "ZA", "supplier_age_days": 400.0,
            "supplier_risk_score": 0.1, "blacklisted_flag": 0.0}),
        "label": pd.DataFrame({"record_id": ids, "entity_type": "invoice", "is_fraud": amount > np.quantile(amount, 0.8)}),
    }
    tables["split"] = make_splits(tables["label"], [0.6, 0.2, 0.2], 42)
    (folder / "processed").mkdir()
    for name, df in tables.items():
        df.to_parquet(folder / "processed" / f"{name}.parquet", index=False)
    return folder
