# Capstone 1 version of Reeva's part (rule baseline). Reeva owns and presents this part;
# the code was written by Himanshu with Claude Code. Settings and reasons: docs/placeholder_defaults.md.
"""Four rules: duplicate, split, unusually high amount, blacklisted supplier.

Score = share of the rules that fired. Rules look at the supplier's invoices up to the invoice's own
date. Settings: placeholders.rules in config.yaml; the reasons for them: docs/placeholder_defaults.md.

Not possible with this data: bank account match (no bank accounts or employees) and purchase order
mismatch (no purchase orders).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from vendraudit.features.record_features import load_tables
from vendraudit.scoring.reasons import rand, with_fact
from vendraudit.scoring.score_file import make_scores, save_scores

RULES = ["duplicate", "split", "high_amount", "blacklisted"]
UNSUPPORTED = ["bank_account_match", "purchase_order_mismatch"]
# Turns the median absolute deviation into the scale of a standard deviation.
MAD_SCALE = 0.6745


def run(run_id, config, root):
    """Score every invoice and save the score file."""
    processed = Path(root) / config["paths"]["processed"]
    split = pd.read_parquet(processed / "split.parquet")
    train_ids = split.loc[split["split"] == "train", "record_id"]
    found = apply_rules(load_tables(processed), train_ids, config["placeholders"]["rules"])
    fired = found.notna()
    reasons = [[r for r in row if isinstance(r, str)] for row in found.to_numpy(dtype=object)]
    signals = fired.astype(int).to_dict("records")
    return save_scores(make_scores("rules", run_id, found.index, fired.mean(axis=1), fired.any(axis=1), reasons, signals),
                       Path(root) / config["paths"]["scores"])


def apply_rules(tables, train_ids, settings):
    """One row per invoice and one column per rule: the reason if it fired, otherwise empty."""
    invoices = tables["invoice"]
    df = invoices[["invoice_id", "vendor_id", "date", "amount"]].sort_values(
        ["vendor_id", "date", "invoice_id"], ignore_index=True)
    df["day"] = (df["date"] - df["date"].min()).dt.days
    df["is_train"] = df["invoice_id"].isin(set(train_ids))
    found = pd.DataFrame(None, index=df.index, columns=RULES, dtype=object)
    for rows in df.groupby("vendor_id").indices.values():
        supplier = df.iloc[rows]
        # Days from each invoice (row) back to each other invoice (column).
        gap = supplier["day"].to_numpy()[:, None] - supplier["day"].to_numpy()[None, :]
        for name, rule in [("duplicate", duplicate), ("split", split_invoices), ("high_amount", high_amount)]:
            for position, reason in rule(supplier, gap, settings):
                found.at[rows[position], name] = reason
    vendors = tables["source_vendor"]
    blacklisted = df["vendor_id"].isin(vendors.loc[vendors["blacklisted_flag"] == 1, "vendor_id"])
    found.loc[blacklisted, "blacklisted"] = [
        with_fact("Supplier is on the blacklist", a) for a in df.loc[blacklisted, "amount"]]
    found.index = pd.Index(df["invoice_id"])
    return found.loc[invoices["invoice_id"]]


def duplicate(supplier, gap, settings):
    """Same amount within the longer window, or nearly the same amount within the shorter one."""
    ids, amounts = supplier["invoice_id"].to_numpy(), supplier["amount"].to_numpy()
    cents = np.round(amounts * 100).astype("int64")
    other = (gap >= 0) & ~np.eye(len(ids), dtype=bool)
    same = other & (gap <= settings["duplicate_window_days"]) & (cents[:, None] == cents[None, :])
    near = (other & (gap <= settings["near_duplicate_window_days"])
            & (np.abs(cents[:, None] - cents[None, :]) <= settings["near_duplicate_tolerance"] * cents[None, :]))
    for i in np.flatnonzero((same | near).any(axis=1)):
        matches = np.flatnonzero(same[i] if same[i].any() else near[i])
        j = matches[np.argmin(gap[i, matches])]         # the most recent one
        when = "on the same day" if gap[i, j] == 0 else f"{gap[i, j]} day{'s' if gap[i, j] > 1 else ''} earlier"
        if same[i, j]:
            yield i, f"Same supplier and amount ({rand(amounts[i])}) as invoice {ids[j]}, {when}"
        else:
            yield i, (f"Same supplier and nearly the same amount ({rand(amounts[i])} against {rand(amounts[j])}) "
                      f"as invoice {ids[j]}, {when}")


def split_invoices(supplier, gap, settings):
    """Several invoices close together, each just under the approval limit and above it in total."""
    limit, window, amounts = settings["approval_limit"], settings["split_window_days"], supplier["amount"].to_numpy()
    just_under = (amounts >= settings["split_lower_share"] * limit) & (amounts < limit)
    group = (gap >= 0) & (gap <= window) & just_under[None, :]
    count, total = group.sum(axis=1), group @ amounts
    for i in np.flatnonzero(just_under & (count >= settings["split_min_invoices"]) & (total > limit)):
        yield i, (f"{count[i]} invoices from this supplier in {window} days, each just under the R{limit:,} limit, "
                  f"{rand(total[i])} in total")


def high_amount(supplier, gap, settings):
    """Far above the supplier's usual amount, by the median and spread of its earlier training invoices."""
    amounts = supplier["amount"].to_numpy()
    earlier = (gap > 0) & supplier["is_train"].to_numpy()[None, :]
    enough = earlier.sum(axis=1) >= max(settings["high_amount_min_earlier"], 1)
    usual = row_median(np.broadcast_to(amounts, gap.shape), earlier)
    spread = row_median(np.abs(amounts[None, :] - usual[:, None]), earlier)
    for i in np.flatnonzero(enough & (spread > 0)):     # no spread: nothing to measure against
        if MAD_SCALE * (amounts[i] - usual[i]) / spread[i] > settings["high_amount_modified_zscore"]:
            yield i, (f"Amount is {amounts[i] / usual[i]:,.1f} times this supplier's usual invoice "
                      f"({rand(amounts[i])} against {rand(usual[i])})")


def row_median(values, keep):
    """Median of the kept values in each row, or empty if there are none."""
    ordered, count = np.sort(np.where(keep, values, np.inf), axis=1), keep.sum(axis=1)
    rows, last = np.arange(len(values)), np.maximum(count, 1)
    middle = (ordered[rows, (last - 1) // 2] + ordered[rows, last // 2]) / 2
    return np.where(count > 0, middle, np.nan)
