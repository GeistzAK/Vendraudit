"""Checks on the canonical tables, whichever dataset they came from."""

from vendraudit.data.schema import DTYPES, KEYS, LINKS, REQUIRED, TABLES, DataError


def missing_from(ids, parent_ids):
    """How many IDs aren't in the parent table. Plain Python text compares far faster here."""
    return int((~ids.astype(object).isin(set(parent_ids.dropna()))).sum())


def find_problems(tables):
    """Return a list of plain-language problems. An empty list means the tables are usable."""
    problems = []
    for name, spec in TABLES.items():
        if name not in tables:
            problems.append(f"The {name} table is missing.")
        elif list(tables[name].columns) != list(spec):
            problems.append(f"The {name} table should have exactly these columns: {', '.join(spec)}.")
        else:
            for col, kind in spec.items():
                if tables[name][col].dtype != DTYPES[kind]:
                    problems.append(f"{name}.{col} should be stored as {kind}.")
    if problems:
        return problems

    for name, df in tables.items():
        if name not in TABLES:
            continue
        for col in REQUIRED[name]:
            count = df[col].isna().sum()
            if count:
                problems.append(f"{name}.{col} is empty on {count:,} rows.")
        repeats = df.duplicated(KEYS[name]).sum()
        if repeats:
            problems.append(f"{name}: {repeats:,} rows repeat an existing {' + '.join(KEYS[name])}.")

    for child, col, parent, parent_col in LINKS:
        values = tables[child][col].dropna()
        count = missing_from(values, tables[parent][parent_col])
        if count:
            problems.append(f"{child}.{col}: {count:,} rows point to a {parent} that isn't in the data.")

    for entity in ["invoice", "vendor"]:
        ids = tables["label"].loc[tables["label"]["entity_type"] == entity, "record_id"]
        count = missing_from(ids, tables[entity][f"{entity}_id"])
        if count:
            problems.append(f"label: {count:,} labels have no matching {entity} in the data.")

    for name, col in [("invoice", "amount"), ("payment", "amount"), ("purchase_order", "total")]:
        count = (tables[name][col] < 0).sum()
        if count:
            problems.append(f"{name}.{col} is negative on {count:,} rows.")

    paid = tables["payment"].merge(tables["invoice"], on="invoice_id", suffixes=("", "_invoice"))
    count = (paid["date"] < paid["date_invoice"]).sum()
    if count:
        problems.append(f"payment: {count:,} payments are dated before their invoice.")
    return problems


def check(tables):
    """Raise DataError listing every problem, or return the tables unchanged."""
    problems = find_problems(tables)
    if problems:
        raise DataError(problems)
    return tables
