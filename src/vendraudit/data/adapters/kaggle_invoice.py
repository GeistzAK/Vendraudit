"""Kaggle Procurement Invoice Fraud Dataset -> canonical tables.

Columns with no canonical home are kept in two extra tables, source_invoice and
source_vendor. The leakage check (E2) showed the labels are made from LABEL_RULE_COLUMNS,
so a model given these columns relearns the label rules.
"""

from pathlib import Path

import pandas as pd

from vendraudit.data.schema import DataError, make_table
from vendraudit.data.validate import check

# File -> columns used, with their types. Other columns are ignored.
REQUIRED_FILES = {
    "invoices": {
        "invoice_id": "text", "supplier_id": "text", "department_id": "text", "invoice_date": "date",
        "invoice_amount": "number", "currency": "text", "payment_terms": "text",
        "invoice_type": "text", "submission_hour": "number",
    },
    "suppliers": {
        "supplier_id": "text", "supplier_country": "text", "supplier_age_days": "number",
        "supplier_risk_score": "number", "blacklisted_flag": "number", "avg_invoice_amount": "number",
    },
}
OPTIONAL_FILES = {
    "labels": {"invoice_id": "text", "is_fraud": "number", "fraud_type": "text", "explanations": "text"},
    "splits": {"invoice_id": "text", "split": "text"},
    "behavioural_features": {
        "invoice_id": "text", "supplier_invoice_count_30d": "number", "supplier_avg_amount_90d": "number",
        "invoice_amount_zscore": "number", "duplicate_invoice_flag": "number",
        "split_invoice_flag": "number", "late_night_submission_flag": "number",
    },
    "images_metadata": {"invoice_id": "text", "ocr_total_extracted": "number", "image_tamper_flag": "number"},
}
FILES = REQUIRED_FILES | OPTIONAL_FILES

LABEL_RULE_COLUMNS = [
    "split_invoice_flag", "supplier_invoice_count_30d", "supplier_avg_amount_90d",
    "duplicate_invoice_flag", "blacklisted_flag", "invoice_amount_zscore",
    "supplier_risk_score", "submission_hour", "late_night_submission_flag",
]


def read_file(source, filename=None):
    """Read one CSV or Parquet file from a path or an uploaded file."""
    filename = str(filename or source)
    suffix = Path(filename).suffix.lower()
    if suffix not in {".parquet", ".csv"}:
        raise DataError([f"{Path(filename).name}: use a .csv or .parquet file."])
    try:
        if suffix == ".parquet":
            return pd.read_parquet(source)
        # Read as text so IDs keep leading zeros and country code "NA" isn't read as empty.
        return pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[""])
    except Exception as error:
        raise DataError([f"{Path(filename).name}: the file couldn't be read ({error})."]) from error


def read_folder(raw):
    """Read the dataset from `raw`, or from the one folder below it that has the invoices."""
    raw = Path(raw)
    folders = [f for f in [raw, *sorted(p for p in raw.glob("*") if p.is_dir())]
               if any((f / f"invoices{s}").is_file() for s in (".parquet", ".csv"))]
    if len(folders) != 1:
        raise DataError([f"Expected one invoices file in {raw} or one folder below it, found {len(folders)}."])
    data = {}
    for name in FILES:
        for suffix in (".parquet", ".csv"):
            path = folders[0] / f"{name}{suffix}"
            if path.is_file():
                data[name] = read_file(path)
                break
    return data


def clean(raw):
    """Check files and columns, and convert types. Reports every problem at once."""
    problems = [f"The {name} file is missing." for name in REQUIRED_FILES if name not in raw]
    out = {}
    for name, spec in FILES.items():
        if name not in raw:
            continue
        missing = [c for c in spec if c not in raw[name].columns]
        if missing:
            found = ", ".join(map(str, raw[name].columns))
            problems.append(f"{name}: missing column(s) {', '.join(missing)}. Columns found: {found}.")
            continue
        df = raw[name][list(spec)].reset_index(drop=True)
        for col, kind in spec.items():
            before = df[col].isna()
            if kind == "number":
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            elif kind == "date":
                df[col] = pd.to_datetime(df[col], format="ISO8601", errors="coerce").astype("datetime64[ns]")
            else:
                df[col] = df[col].astype("str")
            bad = (df[col].isna() & ~before).sum()
            if bad:
                hint = " (use YYYY-MM-DD)" if kind == "date" else ""
                problems.append(f"{name}.{col}: {bad:,} values are not a valid {kind}{hint}.")
        key = next(iter(spec))
        repeats = df[key].duplicated().sum()
        if repeats:
            problems.append(f"{name}: {repeats:,} rows repeat an existing {key}.")
        if name == "labels" and not df["is_fraud"].isin([0, 1]).all():
            problems.append("labels.is_fraud: every value must be 0 or 1.")
        out[name] = df
    if problems:
        raise DataError(problems)
    return out


def to_canonical(raw):
    """Turn {file name: DataFrame} into checked canonical tables plus the two source tables."""
    data = clean(raw)
    inv, sup = data["invoices"], data["suppliers"]
    tables = {
        "vendor": make_table("vendor", {"vendor_id": sup["supplier_id"]}),
        "employee": make_table("employee"),
        "purchase_order": make_table("purchase_order"),
        "goods_receipt": make_table("goods_receipt"),
        "invoice": make_table("invoice", {
            "invoice_id": inv["invoice_id"], "vendor_id": inv["supplier_id"], "date": inv["invoice_date"],
            "amount": inv["invoice_amount"], "department": inv["department_id"],
        }),
        "payment": make_table("payment"),
        "label": make_table("label"),
    }
    if "labels" in data:
        labels = data["labels"]
        tables["label"] = make_table("label", {
            "record_id": labels["invoice_id"], "entity_type": ["invoice"] * len(labels),
            "is_fraud": labels["is_fraud"], "fraud_type": labels["fraud_type"].where(labels["fraud_type"] != "NONE"),
            "source_rationale": labels["explanations"],
        })
    check(tables)

    source = inv.drop(columns=["supplier_id", "department_id", "invoice_date", "invoice_amount"])
    for name in ["splits", "behavioural_features", "images_metadata"]:
        if name in data:
            unmatched = (~data[name]["invoice_id"].isin(inv["invoice_id"])).sum()
            if unmatched:
                raise DataError([f"{name}: {unmatched:,} rows have no matching invoice."])
            source = source.merge(data[name], on="invoice_id", how="left", validate="one_to_one")
    tables["source_invoice"] = source
    tables["source_vendor"] = sup.rename(columns={"supplier_id": "vendor_id"})
    return tables


def save(tables, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(folder / f"{name}.parquet", index=False)
