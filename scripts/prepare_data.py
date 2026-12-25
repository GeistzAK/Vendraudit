"""Convert the Kaggle files in data/raw to canonical tables in data/processed.

Run from anywhere:  python scripts/prepare_data.py
"""

import sys
from pathlib import Path

import yaml

from vendraudit.data.adapters import kaggle_invoice
from vendraudit.data.schema import DataError

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["paths"]
    try:
        tables = kaggle_invoice.to_canonical(kaggle_invoice.read_folder(ROOT / paths["raw"]))
    except DataError as error:
        sys.exit(f"The data can't be used:\n{error}")
    kaggle_invoice.save(tables, ROOT / paths["processed"])
    for name, df in tables.items():
        print(f"{name}: {len(df):,} rows")


if __name__ == "__main__":
    main()
