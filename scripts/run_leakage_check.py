"""Run experiment E2 and save results/leakage_check.csv.

Run scripts/prepare_data.py first, then:  python scripts/run_leakage_check.py
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

from vendraudit.data.leakage import leakage_check

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    folder = ROOT / config["paths"]["processed"]
    names = ["invoice", "label", "source_invoice", "source_vendor"]
    if not all((folder / f"{n}.parquet").is_file() for n in names):
        sys.exit("Run scripts/prepare_data.py first.")
    result, leaks = leakage_check({n: pd.read_parquet(folder / f"{n}.parquet") for n in names}, config)
    out = ROOT / config["paths"]["results"] / "leakage_check.csv"
    out.parent.mkdir(exist_ok=True)
    result.to_csv(out, index=False, float_format="%.4f", lineterminator="\n")
    print(result.round(4).to_string(index=False))
    print("\nLeakage: YES. Report results on this data as a pipeline test, not detection ability."
          if leaks else "\nLeakage: not found at this threshold.")


if __name__ == "__main__":
    main()
