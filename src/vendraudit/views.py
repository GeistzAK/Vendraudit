"""What the app's screens show, read from the canonical tables, score files and review log."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vendraudit.evaluation.metrics import budget_to_k
from vendraudit.scoring.review_log import load_log
from vendraudit.scoring.score_file import find_detectors, score_path

# Plain names for reviewers. The Evaluation screen uses the technical names.
CHECKS = {"rules": "Rule checks", "iforest": "Unusual-pattern check", "boosting": "Learned-pattern check"}
CHECK_HELP = {
    "rules": "Fixed checks: duplicates, split invoices, unusually high amounts and blacklisted suppliers.",
    "iforest": "How much the invoice stands out from the rest, whatever the reason.",
    "boosting": "How closely the invoice resembles past invoices that were labelled as fraud in this dataset.",
}
# Type of concern -> the rules that raise it.
CONCERNS = {"Duplicate or split invoice": ["duplicate", "split"], "Unusually high amount": ["high_amount"],
            "Blacklisted supplier": ["blacklisted"]}
NO_RULE = "Unusual pattern, no rule matched"
STATUS = {"investigate": "Investigate", "dismiss": "Dismissed"}
NOT_REVIEWED = "Not reviewed"

BARE_AMOUNT = re.compile(r"Invoice amount is (R [\d,]+\.\d\d)$")
LIMIT = re.compile(r"the (R[\d,]+) limit")


@dataclass(frozen=True)
class Run:
    run_id: str
    title: str
    processed: Path
    scores: Path
    evaluation: Path
    budget: float


def list_runs(config, root):
    """Every finished run: the preferred saved run, then the app's own (newest first), then the rest."""
    root, paths = Path(root), config["paths"]
    largest = max(config["evaluation"]["budgets"])
    own = []
    for file in sorted((root / config["app"]["runs"]).glob("*/run.json"), reverse=True):
        info = json.loads(file.read_text(encoding="utf-8"))
        title = f"{pd.Timestamp(info['started']):%d %b %Y, %H:%M} · {info['invoices']:,} uploaded invoices"
        own.append(Run(info["run_id"], title, file.parent / "processed", file.parent / "scores",
                       file.parent / "results", info["budget"]))
    folder = root / paths["scores"]
    names = sorted(p.stem.removeprefix("combined_") for p in folder.glob("combined_*.parquet"))
    saved = [Run(n, f"Project dataset · {n}", root / paths["processed"], folder, root / paths["evaluation_files"], largest)
             for n in names if n != "mock"]
    first = [r for r in saved if r.run_id == config["app"]["saved_run"]]
    return first + own + [r for r in saved if r not in first]


def short_id(value):
    """The first block of a long generated ID, which is easier to read in a table."""
    return value[:8] if re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", value) else value


class Wording:
    """Makes stored reasons easier to judge, without changing what they say."""

    def __init__(self, amounts):
        self.ordered = np.sort(np.asarray(amounts, dtype="float64"))

    def __call__(self, reason, from_rule=False):
        if not from_rule:       # the rules compare with the median, the other checks with the average
            reason = reason.replace("times this supplier's usual invoice", "times this supplier's average invoice")
        reason = LIMIT.sub(r"the assumed \1 approval limit", reason)
        return BARE_AMOUNT.sub(self.compare, reason)

    def compare(self, match):
        """A bare amount says nothing about risk, so place it among all the invoices."""
        amount, total = float(match[1][2:].replace(",", "")), len(self.ordered)
        if amount >= self.ordered[-1]:
            return f"Invoice amount of {match[1]} is the highest in this data"
        if amount <= self.ordered[0]:
            return f"Invoice amount of {match[1]} is the lowest in this data"
        lower = np.searchsorted(self.ordered, amount, side="left") / total
        higher = 1 - np.searchsorted(self.ordered, amount, side="right") / total
        side, share = ("higher", lower) if lower >= higher else ("lower", higher)
        # Rounded down, so it never claims more than the data shows.
        return f"Invoice amount of {match[1]} is {side} than {np.floor(share * 1000) / 10:.1f}% of all invoices in this data"


def read_scores(run, detector, columns, entity="invoice"):
    df = pd.read_parquet(score_path(detector, run.run_id, run.scores), columns=["record_id", *columns],
                         filters=[("entity_type", "==", entity)])
    return df.set_index("record_id")


def load_invoices(run):
    """One row per invoice, riskiest first, with a plain rank from 1."""
    invoices = pd.read_parquet(run.processed / "invoice.parquet",
                               columns=["invoice_id", "vendor_id", "date", "amount", "department"])
    source = pd.read_parquet(run.processed / "source_invoice.parquet", columns=["invoice_id", "currency"])
    df = invoices.merge(source, on="invoice_id", how="left").set_index("invoice_id")
    combined = read_scores(run, "combined", ["score", "reasons"])
    df["score"] = combined["score"]
    wording = Wording(df["amount"])
    by_rule = read_scores(run, "rules", ["reasons", "signals"]).loc[df.index]
    df["reason"] = [wording(main_reason(json.loads(rule), json.loads(overall)), from_rule=rule != "[]")
                    for rule, overall in zip(by_rule["reasons"], combined["reasons"].loc[df.index])]
    flagged = {CHECKS[d]: read_scores(run, d, ["flagged"])["flagged"].loc[df.index].to_numpy()
               for d in find_detectors(run.run_id, run.scores) if d in CHECKS}
    df["flagged_by"] = [[n for n, on in zip(flagged, row) if on] for row in zip(*flagged.values())]
    fired = pd.DataFrame(by_rule["signals"].map(json.loads).tolist())
    raised = {name: fired[rules].any(axis=1).to_numpy() for name, rules in CONCERNS.items()}
    df["concerns"] = [[n for n, on in zip(raised, row) if on] or [NO_RULE] for row in zip(*raised.values())]
    return ranked(df)


def main_reason(rule_reasons, combined_reasons):
    """The one reason a table shows: a rule's if one fired, since it is the easiest to check, then
    the strongest that says more than the amount."""
    found = rule_reasons + combined_reasons
    return next((r for r in found if not BARE_AMOUNT.match(r)), found[0] if found else "Nothing unusual found")


def load_vendors(run, invoices):
    """One row per supplier, riskiest first. `invoices` comes from load_invoices."""
    combined = read_scores(run, "combined", ["score", "signals"], "vendor")
    grouped = invoices.assign(is_flagged=invoices["flagged_by"].map(bool)).groupby("vendor_id")
    top = combined["signals"].map(lambda text: json.loads(text)["top_invoices"])
    df = pd.DataFrame({"score": combined["score"], "top_invoices": top,
                       "reason": [invoices.at[ids[0], "reason"] for ids in top]}, index=combined.index)
    df = df.join(grouped.agg(invoices=("amount", "size"), flagged_invoices=("is_flagged", "sum"),
                             total=("amount", "sum"), currency=("currency", "first")))
    df.index.name = "vendor_id"
    return ranked(df)


def ranked(df):
    """Riskiest first. Ties go by ID, so the order never changes between visits."""
    df = df.rename_axis("id").reset_index().sort_values(["score", "id"], ascending=[False, True]).set_index("id")
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


def within_budget(df, budget):
    """The top share of a ranked table: what a reviewer has time for."""
    return df.head(budget_to_k(budget, len(df)))


def check_results(run, record_id, wording):
    """For one invoice: each check's score, whether it flagged it, and all its reasons."""
    rows = []
    for detector in find_detectors(run.run_id, run.scores):
        if detector in CHECKS:
            row = pd.read_parquet(score_path(detector, run.run_id, run.scores), columns=["score", "flagged", "reasons"],
                                  filters=[("record_id", "==", record_id), ("entity_type", "==", "invoice")]).iloc[0]
            rows.append({"check": CHECKS[detector], "help": CHECK_HELP[detector], "score": float(row["score"]),
                         "flagged": bool(row["flagged"]),
                         "reasons": [wording(r, from_rule=detector == "rules") for r in json.loads(row["reasons"])]})
    return rows


def source_fields(run, record_id, entity):
    """The record's own columns from the source files, without the ones the screens already show."""
    table, key = ("source_invoice", "invoice_id") if entity == "invoice" else ("source_vendor", "vendor_id")
    return pd.read_parquet(run.processed / f"{table}.parquet", filters=[(key, "==", record_id)]).iloc[0]


def names(invoice_id, reasons):
    """Whether any reason mentions this invoice."""
    return any(re.search(rf"\b{re.escape(invoice_id)}\b", r) for r in reasons)


def related(invoices, invoice_id, reasons, limit=20):
    """Other invoices from the same supplier: those a reason names first, then the nearest in time."""
    this = invoices.loc[invoice_id]
    others = invoices[(invoices["vendor_id"] == this["vendor_id"]) & (invoices.index != invoice_id)]
    named = others.index.map(lambda i: names(i, reasons))
    days = (others["date"] - this["date"]).dt.days
    others = others.assign(named=np.asarray(named, dtype=bool), days=days, distance=days.abs())
    return others.sort_values(["named", "distance", "score"], ascending=[False, True, False], kind="stable").head(limit)


def decisions(path, run_id, entity):
    """Every decision for one run and record type, oldest first."""
    log = load_log(path)
    return log[(log["run_id"] == run_id) & (log["entity_type"] == entity)]


def statuses(log, ids):
    """Each record's current status: its last decision."""
    latest = log.drop_duplicates("record_id", keep="last").set_index("record_id")["decision"].map(STATUS)
    return latest.reindex(ids).fillna(NOT_REVIEWED)
