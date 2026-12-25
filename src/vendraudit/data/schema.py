"""Canonical tables. Every adapter outputs these, and everything downstream reads them."""

import pandas as pd


class DataError(ValueError):
    """The data can't be used. `problems` lists every reason in plain words."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


# Column types: text, number, date, flag
TABLES = {
    "vendor": {
        "vendor_id": "text", "name": "text", "registration_date": "date", "bank_account": "text",
        "address": "text", "phone": "text", "email": "text", "tax_id": "text",
    },
    "employee": {
        "employee_id": "text", "name": "text", "role": "text", "approval_limit": "number",
        "bank_account": "text", "address": "text", "phone": "text", "email": "text", "tax_id": "text",
    },
    "purchase_order": {
        "po_number": "text", "vendor_id": "text", "requester_id": "text", "approver_id": "text",
        "date": "date", "items": "text", "quantities": "text", "unit_prices": "text", "total": "number",
    },
    "goods_receipt": {
        "receipt_id": "text", "po_number": "text", "date": "date", "quantities_received": "text",
    },
    "invoice": {
        "invoice_id": "text", "invoice_number": "text", "vendor_id": "text", "po_number": "text",
        "date": "date", "amount": "number", "approver_id": "text", "department": "text",
    },
    "payment": {
        "payment_id": "text", "invoice_id": "text", "date": "date", "amount": "number",
        "destination_bank_account": "text",
    },
    "label": {
        "record_id": "text", "entity_type": "text", "is_fraud": "flag", "fraud_type": "text",
        "source_rationale": "text",
    },
}

# Columns that must be filled in on every row.
REQUIRED = {
    "vendor": ["vendor_id"],
    "employee": ["employee_id"],
    "purchase_order": ["po_number", "vendor_id"],
    "goods_receipt": ["receipt_id", "po_number"],
    "invoice": ["invoice_id", "vendor_id", "date", "amount"],
    "payment": ["payment_id", "invoice_id", "date", "amount"],
    "label": ["record_id", "entity_type", "is_fraud"],
}

# Columns that identify a row.
KEYS = {
    "vendor": ["vendor_id"],
    "employee": ["employee_id"],
    "purchase_order": ["po_number"],
    "goods_receipt": ["receipt_id"],
    "invoice": ["invoice_id"],
    "payment": ["payment_id"],
    "label": ["entity_type", "record_id"],
}

# (table, column, table it points to, column there). Empty values are allowed.
LINKS = [
    ("purchase_order", "vendor_id", "vendor", "vendor_id"),
    ("purchase_order", "requester_id", "employee", "employee_id"),
    ("purchase_order", "approver_id", "employee", "employee_id"),
    ("goods_receipt", "po_number", "purchase_order", "po_number"),
    ("invoice", "vendor_id", "vendor", "vendor_id"),
    ("invoice", "po_number", "purchase_order", "po_number"),
    ("invoice", "approver_id", "employee", "employee_id"),
    ("payment", "invoice_id", "invoice", "invoice_id"),
]

DTYPES = {"text": "str", "number": "float64", "date": "datetime64[ns]", "flag": "bool"}


def make_table(name, columns=None):
    """Build a canonical table from {column: values}. Columns not given are left empty."""
    columns = columns or {}
    unknown = set(columns) - set(TABLES[name])
    if unknown:
        raise KeyError(f"Not in the {name} table: {sorted(unknown)}")
    rows = len(next(iter(columns.values()))) if columns else 0
    out = {}
    for col, kind in TABLES[name].items():
        if col in columns:
            out[col] = pd.Series(columns[col]).reset_index(drop=True).astype(DTYPES[kind])
        else:
            out[col] = pd.Series([None] * rows, dtype="object").astype(DTYPES[kind])
    return pd.DataFrame(out)
