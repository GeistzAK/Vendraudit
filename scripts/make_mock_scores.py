"""Write made-up score files (run ID "mock") so the app can be built before the detectors.

The scores are random numbers. Never report results from this run.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vendraudit.scoring.score_file import make_scores, save_scores

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    processed = ROOT / config["paths"]["processed"]
    ids = {"invoice": pd.read_parquet(processed / "invoice.parquet")["invoice_id"],
           "vendor": pd.read_parquet(processed / "vendor.parquet")["vendor_id"]}
    rng = np.random.default_rng(config["run"]["seed"])
    for detector in ["rules", "iforest", "boosting", "combined"]:
        parts = []
        for entity, records in ids.items():
            if entity == "vendor" and detector != "combined":
                continue
            scores = rng.random(len(records))
            if detector == "rules":
                scores = (scores > 0.95).astype(float)
            flagged = scores >= 0.95
            reasons = [["Mock reason, not a real result"] if f else [] for f in flagged]
            parts.append(make_scores(detector, "mock", records, scores, flagged, reasons, entity_type=entity))
        print(save_scores(pd.concat(parts, ignore_index=True), ROOT / config["paths"]["scores"]).name)


if __name__ == "__main__":
    main()
