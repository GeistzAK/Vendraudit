"""One row of features per invoice, for the record-level detectors.

Read:   build_features(load_tables(folder), config["boosting"])
Names:  describe(name, value, feature_phrases(config["boosting"]["features"]), amount) puts one value in plain words.

Supplier and department history uses invoices dated before the invoice's own date. Invoices from
the same day are left out, because the data doesn't say which came first. Labels are never read.
Some Kaggle columns in the "all" set do use later invoices (see docs/boosting_decisions.md).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from vendraudit.data.adapters.kaggle_invoice import LABEL_RULE_COLUMNS
from vendraudit.scoring.reasons import rand, with_fact

FEATURE_SETS = ["all", "no_rule_columns"]
INPUT_TABLES = ["invoice", "source_invoice", "source_vendor"]

# Kaggle's ready-made columns, only in the "all" set. Left out of both sets: avg_invoice_amount
# (an average over the whole year), split (Kaggle's own split) and currency (always ZAR).
KAGGLE_COLUMNS = [
    "supplier_invoice_count_30d", "supplier_avg_amount_90d", "invoice_amount_zscore",
    "duplicate_invoice_flag", "split_invoice_flag", "late_night_submission_flag",
    "ocr_total_extracted", "image_tamper_flag",
]
INVOICE_TYPES = {"GOODS": 0.0, "SERVICES": 1.0}


def load_tables(folder):
    """Read only the tables the features need. The label table is not one of them."""
    return {name: pd.read_parquet(Path(folder) / f"{name}.parquet") for name in INPUT_TABLES}


def feature_phrases(settings):
    """Every feature name -> (what it says in plain words, what to say otherwise).

    Yes/no features use the first phrase for yes and the second for no. The others use the second
    when the value is empty; None means it never is. See `describe` for the parts in braces.
    """
    days = settings["department_window_days"]
    few = f"Supplier has fewer than {settings['min_earlier_invoices']} earlier invoices to compare this amount with"
    phrases = {
        "amount": ("Invoice amount is {amount}", None),
        "amount_log": ("Invoice amount is {amount}", None),
        "amount_zscore_history": ("Amount is {short} times the usual variation {side} this supplier's average so far", few),
        "amount_ratio_history": ("Amount is {short} times this supplier's usual invoice ({amount} against {usual})", few),
        "days_since_previous": ("Supplier's previous invoice was {value:.0f} day(s) earlier",
                                "This is the supplier's first invoice in the data"),
    }
    for window in settings["count_windows_days"]:
        phrases[f"invoices_previous_{window}d"] = (
            f"Supplier sent {{value:.0f}} other invoice(s) in the previous {window} days", None)
    return phrases | {
        "share_of_approval_limit": (f"Amount is {{share}} the {rand(settings['approval_limit'])} approval limit", None),
        "amount_is_round": (f"Amount is a round number (a multiple of {settings['round_amount_multiple']:,})",
                            "Amount is not a round number"),
        "supplier_age_days": ("Supplier has been registered for {value:,.0f} days", "Supplier's age is not recorded"),
        "supplier_country_share": ("{value:.1%} of all suppliers are from this supplier's country",
                                   "Supplier's country is not recorded"),
        "supplier_risk_score": ("Supplier's risk score in the source data is {value:.2f}",
                                "Supplier has no risk score in the source data"),
        "blacklisted_flag": ("Supplier is marked as blacklisted in the source data",
                             "Supplier is not marked as blacklisted in the source data"),
        "invoice_is_services": ("Invoice is for services", "Invoice is for goods"),
        "payment_terms_days": ("Payment is due in {value:.0f} days", "Payment terms are not recorded"),
        "submission_hour": ("Invoice was submitted in the hour from {value:02.0f}:00", "Submission time is not recorded"),
        f"departments_previous_{days}d": (f"Supplier billed {{value:.0f}} department(s) in the previous {days} days", None),
        f"department_spend_share_{days}d": (
            f"Supplier received {{value:.2%}} of this department's spending in the previous {days} days",
            f"This department has no spending in the previous {days} days to compare with"),
        "supplier_invoice_count_30d": ("Source data counts {value:.0f} invoice(s) from this supplier in 30 days",
                                       "Source data has no 30-day invoice count for this supplier"),
        "supplier_avg_amount_90d": ("Source data gives this supplier's 90-day average invoice as {rand}",
                                    "Source data has no 90-day average for this supplier"),
        "invoice_amount_zscore": ("Amount is {short} times the usual variation {side} the average of all invoices",
                                  "Source data doesn't compare this amount with all invoices"),
        "duplicate_invoice_flag": ("Source data marks this invoice as a possible duplicate",
                                   "Source data does not mark this invoice as a duplicate"),
        "split_invoice_flag": ("Source data marks this invoice as possibly split",
                               "Source data does not mark this invoice as split"),
        "late_night_submission_flag": ("Source data marks this invoice as submitted late at night",
                                       "Source data does not mark this invoice as submitted late at night"),
        "ocr_total_extracted": ("Total read from the invoice image is {rand}",
                                "There is no total read from an invoice image"),
        "image_tamper_flag": ("Source data marks the invoice image as possibly altered",
                              "Source data does not mark an invoice image as altered"),
    }


def describe(name, value, phrases, amount):
    """One feature of one invoice in plain words, with a fact to check. `amount` is the invoice's."""
    phrase, otherwise = phrases[name]
    is_yes_no = "{" not in phrase
    if np.isnan(value) or (is_yes_no and value == 0):
        if otherwise is None:
            raise ValueError(f"{name} should never be empty.")
        return with_fact(otherwise, amount)
    size = abs(value)
    text = phrase.format(value=value, short=f"{size:,.1f}" if size >= 1 else f"{size:.2f}",
                         side="above" if value >= 0 else "below", rand=rand(value), amount=rand(amount),
                         share=f"{value:.0%} of" if value < 1 else f"{value:,.1f} times",
                         usual=rand(amount / value) if name == "amount_ratio_history" else "")
    return with_fact(text, amount)


def feature_names(settings, feature_set):
    names = list(feature_phrases(settings))
    if feature_set == "all":
        return names
    if feature_set == "no_rule_columns":
        return [n for n in names if n not in LABEL_RULE_COLUMNS and n not in KAGGLE_COLUMNS]
    raise ValueError(f"boosting.feature_set in config.yaml must be one of {', '.join(FEATURE_SETS)}.")


def build_features(tables, boosting):
    """Return the chosen feature set, indexed by invoice_id in the invoice table's order.

    `boosting` is that section of config.yaml. Empty values mean there is not enough history.
    """
    settings = boosting["features"]
    names = feature_names(settings, boosting["feature_set"])
    source_vendor = tables["source_vendor"]
    invoices = tables["invoice"][["invoice_id", "vendor_id", "department", "date", "amount"]]
    df = (invoices.merge(tables["source_invoice"], on="invoice_id", how="left", validate="one_to_one")
          .merge(source_vendor, on="vendor_id", how="left", validate="many_to_one"))
    # A fixed order, so the result doesn't depend on how the rows were stored.
    df = df.sort_values(["vendor_id", "date", "invoice_id"], ignore_index=True)

    df["amount_log"] = np.log1p(df["amount"])
    # How close the amount is to the approval limit: just under 1 is "just below the limit".
    df["share_of_approval_limit"] = df["amount"] / settings["approval_limit"]
    cents = (df["amount"] * 100).round().astype("int64")
    df["amount_is_round"] = (cents % (settings["round_amount_multiple"] * 100) == 0).astype(float)
    add_supplier_history(df, settings)
    add_department_links(df, cents, settings["department_window_days"])

    df["supplier_country_share"] = df["supplier_country"].map(source_vendor["supplier_country"].value_counts(normalize=True))
    df["invoice_is_services"] = to_number(df["invoice_type"], df["invoice_type"].map(INVOICE_TYPES))
    terms = df["payment_terms"].str.extract(r"^NET(\d+)$", expand=False).astype(float)
    df["payment_terms_days"] = to_number(df["payment_terms"], terms)
    return df.set_index("invoice_id")[names].astype("float64").loc[invoices["invoice_id"]]


def to_number(original, converted):
    """Stop on a value we don't know how to convert, so it isn't mistaken for an empty one."""
    unknown = original[original.notna() & converted.isna()].unique()
    if len(unknown):
        raise ValueError(f"{original.name}: can't convert {', '.join(sorted(unknown))}.")
    return converted


def add_supplier_history(df, settings):
    """Add the supplier's earlier amounts and timing. `df` is sorted by supplier and date."""
    vendor, day = pd.factorize(df["vendor_id"])[0], day_numbers(df["date"])
    first = window_start(vendor, day)
    before = window_start(vendor, day, 0)       # the supplier's first row on the invoice's own date
    earlier = before - first
    history = df.groupby(vendor)["amount"].expanding()
    mean, std = history.mean().to_numpy(), history.std().to_numpy()
    last = np.maximum(before - 1, 0)            # the last earlier invoice, where there is one
    enough = earlier >= settings["min_earlier_invoices"]
    mean, std = np.where(enough, mean[last], np.nan), np.where(enough, std[last], np.nan)
    df["amount_zscore_history"] = (df["amount"] - mean) / np.where(std > 0, std, np.nan)
    df["amount_ratio_history"] = df["amount"] / np.where(mean > 0, mean, np.nan)
    df["days_since_previous"] = np.where(earlier > 0, day - day[last], np.nan)
    for window in settings["count_windows_days"]:
        df[f"invoices_previous_{window}d"] = before - window_start(vendor, day, window)


def add_department_links(df, cents, window):
    """Add how many departments the supplier billed, and its share of this department's spend."""
    day, department = day_numbers(df["date"]), pd.factorize(df["department"], sort=True)[0]
    vendor = pd.factorize(df["vendor_id"])[0]
    known = department >= 0

    one_hot = np.zeros((len(df), department.max(initial=0) + 1), dtype="float32")
    one_hot[np.flatnonzero(known), department[known]] = 1
    counts = np.zeros(len(df))
    for rows in df.groupby(vendor).indices.values():
        gap = day[rows][:, None] - day[rows][None, :]
        in_window = ((gap > 0) & (gap <= window)).astype("float32")
        counts[rows] = (in_window @ one_hot[rows] > 0).sum(axis=1)
    df[f"departments_previous_{window}d"] = counts

    pair = vendor.astype("int64") * (department.max(initial=0) + 1) + department
    supplier_spend = spend_before(pair, day, cents.to_numpy(), window)
    department_spend = spend_before(department, day, cents.to_numpy(), window)
    usable = known & (department_spend > 0)
    df[f"department_spend_share_{window}d"] = np.where(usable, supplier_spend / np.where(usable, department_spend, 1), np.nan)


def spend_before(group, day, cents, window):
    """Cents spent within `group` in the `window` days before each row's date."""
    order = np.lexsort((day, group))
    group, day = group[order], day[order]
    total = np.concatenate([[0], np.cumsum(cents[order])])
    out = np.empty(len(order), dtype="int64")
    out[order] = total[window_start(group, day, 0)] - total[window_start(group, day, window)]
    return out


def day_numbers(dates):
    return (dates - dates.min()).dt.days.to_numpy()


def window_start(group, day, window=None):
    """First position of each row's group dated `window` days before it or later.

    Rows must be sorted by group and day. Without a window, the first position of the group.
    """
    span = int(day.max(initial=0)) + 1
    keys = group.astype("int64") * span + day
    start = np.zeros(len(day), dtype="int64") if window is None else np.maximum(day - window, 0)
    return np.searchsorted(keys, group.astype("int64") * span + start, side="left")
