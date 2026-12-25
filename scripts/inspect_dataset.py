"""Print what the Kaggle files contain, to fill in criteria C1-C6 (build step 2).

Run from the repository root:  python scripts/inspect_dataset.py
Read-only: nothing is written and the invoice images are never opened.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
TABLES = [
    "invoices", "labels", "splits", "suppliers",
    "departments", "behavioural_features", "images_metadata",
]
# (child table, column, parent table)
JOINS = [
    ("invoices", "supplier_id", "suppliers"),
    ("invoices", "department_id", "departments"),
    ("labels", "invoice_id", "invoices"),
    ("splits", "invoice_id", "invoices"),
    ("behavioural_features", "invoice_id", "invoices"),
    ("images_metadata", "invoice_id", "invoices"),
]
# Words in a column name that would mean the data has these entities or links.
WANTED = {
    "Employee or approver": ["employee", "approver", "requester"],
    "Bank account": ["bank", "iban", "account"],
    "Address": ["address"],
    "Phone": ["phone"],
    "Email": ["email"],
    "Tax ID": ["tax", "vat"],
    "Purchase order": ["po_", "purchase_order"],
    "Goods receipt": ["receipt", "grn"],
    "Quantity or unit price": ["quantity", "qty", "unit_price"],
    "Payment": ["payment_id", "payment_date", "paid"],
    "Invoice number": ["invoice_number", "invoice_no"],
}


def heading(text):
    print(f"\n=== {text} ===")


def find_folder(raw):
    """Return the folder holding invoices.parquet: raw itself or one level below."""
    hits = [p.parent for p in [raw / "invoices.parquet", *raw.glob("*/invoices.parquet")] if p.is_file()]
    if len(hits) != 1:
        sys.exit(f"Expected one invoices.parquet in {raw} or one folder below it, found {len(hits)}.")
    return hits[0]


def load(folder):
    missing = [t for t in TABLES if not (folder / f"{t}.parquet").is_file()]
    if missing:
        sys.exit(f"Missing from {folder}: {', '.join(t + '.parquet' for t in missing)}")
    return {t: pd.read_parquet(folder / f"{t}.parquet") for t in TABLES}


def show_tables(data):
    for name, df in data.items():
        heading(f"{name}: {len(df):,} rows")
        print(pd.DataFrame({
            "type": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "distinct": df.nunique(),
            "example": [str(df[c].iloc[0])[:45] for c in df],
        }).to_string())


def show_joins(data):
    heading("Join keys")
    for child, col, parent in JOINS:
        orphans = (~data[child][col].isin(data[parent][col])).sum()
        repeats = data[parent][col].duplicated().sum()
        print(f"{child}.{col} -> {parent}: {orphans:,} without a match, {repeats:,} repeated keys in {parent}")
    for name in ["labels", "splits", "behavioural_features"]:
        repeats = data[name]["invoice_id"].duplicated().sum()
        absent = (~data["invoices"]["invoice_id"].isin(data[name]["invoice_id"])).sum()
        print(f"{name}: {repeats:,} repeated invoices, {absent:,} invoices absent")


def show_invoices(inv):
    heading("Invoice values")
    print(inv["invoice_amount"].describe(percentiles=[0.01, 0.5, 0.95, 0.99]).round(2).to_string())
    print(f"Zero or negative amounts: {(inv['invoice_amount'] <= 0).sum():,}")
    print(f"Dates: {inv['invoice_date'].min():%Y-%m-%d} to {inv['invoice_date'].max():%Y-%m-%d}")
    for col in ["currency", "payment_terms", "invoice_type"]:
        print(f"{col}: {inv[col].value_counts().to_dict()}")
    same = inv.duplicated(["supplier_id", "invoice_amount"], keep=False).sum()
    same_day = inv.duplicated(["supplier_id", "invoice_amount", "invoice_date"], keep=False).sum()
    print(f"Invoices sharing supplier and amount: {same:,}; also the same date: {same_day:,}")


def show_labels(labels):
    heading("Labels")
    print(f"Fraud rate: {labels['is_fraud'].mean():.2%} ({labels['is_fraud'].sum():,} of {len(labels):,})")
    print("\n" + labels.groupby(["fraud_type", "is_fraud"]).size().rename("invoices").to_string())
    print("\n" + labels.groupby(["fraud_tags", "is_fraud"]).size().rename("invoices").to_string())
    parsed = labels["explanations"].map(json.loads)
    print("\nRationale keys:", parsed.map(lambda d: ", ".join(sorted(d))).value_counts().to_dict())
    print("\n" + labels["explanations"].value_counts().to_string())


def show_splits(data):
    heading("Provided splits")
    df = (
        data["splits"]
        .merge(data["labels"][["invoice_id", "is_fraud"]], on="invoice_id")
        .merge(data["invoices"][["invoice_id", "supplier_id", "invoice_date"]], on="invoice_id")
    )
    table = df.groupby("split").agg(
        invoices=("invoice_id", "size"), flagged=("is_fraud", "sum"), rate=("is_fraud", "mean"),
        suppliers=("supplier_id", "nunique"), first=("invoice_date", "min"), last=("invoice_date", "max"),
    )
    table.insert(1, "share", table["invoices"] / len(df))
    print(table.to_string(float_format="{:.4f}".format))
    seen = set(df.loc[df["split"] == "train", "supplier_id"])
    for split in sorted(set(df["split"]) - {"train"}):
        ids = set(df.loc[df["split"] == split, "supplier_id"])
        print(f"{split}: {len(ids & seen):,} of {len(ids):,} suppliers also appear in train")


def show_coverage(data):
    heading("Entities and links our design needs (matched on column names)")
    columns = [f"{t}.{c}" for t, df in data.items() for c in df]
    for need, words in WANTED.items():
        hits = [c for c in columns if any(w in c.split(".")[1].lower() for w in words)]
        print(f"{need}: {', '.join(hits) or 'not found'}")


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    folder = find_folder(ROOT / config["paths"]["raw"])
    print(f"Folder: {folder.name}")
    data = load(folder)
    show_tables(data)
    show_joins(data)
    show_invoices(data["invoices"])
    show_labels(data["labels"])
    show_splits(data)
    show_coverage(data)


if __name__ == "__main__":
    main()
