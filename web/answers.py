"""What each screen of the web app shows, as plain data ready to send to the browser."""

import json
import threading

import numpy as np
import pandas as pd

from vendraudit import views
from vendraudit.evaluation.experiments import NAMES
from vendraudit.scoring.review_log import DISMISS_REASONS, save_decision

METRICS = {"pr_auc": "PR-AUC", "precision_at_k": "Precision", "recall_at_k": "Recall"}
PAGE = 50


class NotFound(Exception):
    """The run or record asked for is not here."""


def clean(value):
    """Numpy and pandas values as plain ones. Missing values become None."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return f"{value:%Y-%m-%d}"
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


class Answers:
    def __init__(self, config, root):
        self.config, self.root = config, root
        self.log_path = root / config["paths"]["review_log"]
        self.cache, self.lock, self.saving = {}, threading.Lock(), threading.Lock()

    # Runs and their tables

    def run(self, run_id=None):
        runs = views.list_runs(self.config, self.root)
        found = next((r for r in runs if r.run_id == run_id), None) if run_id else next(iter(runs), None)
        if found is None:
            raise NotFound("Those results are not on this computer.")
        return found

    def tables(self, run):
        """(invoices, suppliers, wording), kept in memory until the run's scores are written again."""
        stamp = max(p.stat().st_mtime_ns for p in run.scores.glob(f"*_{run.run_id}.parquet"))
        with self.lock:
            kept = self.cache.pop(run.run_id, None)
            if kept is None or kept[0] != stamp:
                invoices = views.load_invoices(run)
                kept = (stamp, (invoices, views.load_vendors(run, invoices), views.Wording(invoices["amount"])))
            self.cache[run.run_id] = kept       # last in the dictionary means used last
            while len(self.cache) > 3:
                self.cache.pop(next(iter(self.cache)))
            return kept[1]

    def start(self):
        """Everything the app needs once, when it opens."""
        return {"runs": [{"id": r.run_id, "title": r.title, "budget": r.budget} for r in views.list_runs(self.config, self.root)],
                "budgets": self.config["evaluation"]["budgets"], "concerns": [*views.CONCERNS, views.NO_RULE],
                "checks": list(views.CHECKS.values()), "statuses": [views.NOT_REVIEWED, *views.STATUS.values()],
                "dismiss_reasons": DISMISS_REASONS, "top_invoices": self.config["placeholders"]["combine"]["vendor_top_invoices"]}

    # Lists

    def listed(self, run, entity, budget):
        """The riskiest share of a table, with each record's review status."""
        invoices, vendors, _ = self.tables(run)
        df = views.within_budget(invoices if entity == "invoice" else vendors, budget)
        log = views.decisions(self.log_path, run.run_id, entity)
        return df.assign(status=views.statuses(log, df.index).to_numpy())

    @staticmethod
    def filtered(df, entity, wanted):
        """`wanted` holds the filters from the address bar. Anything missing is not applied."""
        if entity == "invoice":
            if concerns := set(wanted.get("concern", [])):
                df = df[df["concerns"].map(lambda have: bool(concerns & set(have)))]
            if checks := set(wanted.get("check", [])):
                df = df[df["flagged_by"].map(lambda have: bool(checks & set(have)))]
            if least := wanted.get("least"):
                df = df[df["score"] * 100 >= least]
        if status := wanted.get("status"):
            df = df[df["status"] == status]
        if text := wanted.get("q", "").strip().lower():
            found = df.index.str.lower().str.contains(text, regex=False)
            if entity == "invoice":
                found |= df["vendor_id"].str.lower().str.contains(text, regex=False).to_numpy()
            df = df[found]
        return df

    @staticmethod
    def rows(df, entity):
        columns = (["rank", "score", "vendor_id", "date", "amount", "currency", "reason", "concerns", "status"] if entity == "invoice" else
                   ["rank", "score", "total", "currency", "invoices", "flagged_invoices", "reason", "status"])
        shown = df.reindex(columns=columns)
        return [clean({"id": i, "name": views.short_id(i), **row}) for i, row in zip(shown.index, shown.to_dict("records"))]

    def listing(self, run_id, entity, budget, wanted, offset=0):
        run = self.run(run_id)
        everything = self.listed(run, entity, budget)
        df = self.filtered(everything, entity, wanted)
        counts = everything["concerns"].explode().value_counts() if entity == "invoice" else {}
        return clean({"rows": self.rows(df.iloc[offset:offset + PAGE], entity), "found": len(df), "in_list": len(everything),
                      "reviewed": int((everything["status"] != views.NOT_REVIEWED).sum()), "concern_counts": dict(counts),
                      "lowest": float(everything["score"].min() * 100) if len(everything) else 0})

    def overview(self, run_id, budget):
        run = self.run(run_id)
        invoices, vendors, _ = self.tables(run)
        df = self.listed(run, "invoice", budget)
        waiting = df[df["status"] == views.NOT_REVIEWED]
        currencies = df["currency"].dropna().unique()
        return clean({
            "listed": len(df), "checked": len(invoices), "suppliers": df["vendor_id"].nunique(), "all_suppliers": len(vendors),
            # Amounts in different currencies are never added up.
            "total": df["amount"].sum() if len(currencies) <= 1 else None, "currency": currencies[0] if len(currencies) else "",
            "reviewed": len(df) - len(waiting), "investigate": int((df["status"] == views.STATUS["investigate"]).sum()),
            "concerns": [{"name": n, "count": c} for n, c in df["concerns"].explode().value_counts().items()],
            "next": self.rows(waiting.head(5), "invoice")})

    def ledger(self):
        """The intro's page of figures: the riskiest invoice among others from the same supplier."""
        invoices, _, _ = self.tables(self.run())
        top = invoices.iloc[0]
        near = views.related(invoices, invoices.index[0], [], limit=8)
        page = pd.concat([near, invoices.head(1)]).sort_values("date", kind="stable")
        return clean([{"id": i, "date": r["date"], "amount": r["amount"], "currency": r["currency"], "marked": i == top.name}
                      for i, r in page.iterrows()])

    # One record

    def item(self, run_id, entity, record_id, budget, wanted):
        run = self.run(run_id)
        invoices, vendors, wording = self.tables(run)
        table = invoices if entity == "invoice" else vendors
        if record_id not in table.index:
            raise NotFound(f"There is no {'invoice' if entity == 'invoice' else 'supplier'} {record_id} in these results.")
        record, source = table.loc[record_id], views.source_fields(run, record_id, entity)
        log = views.decisions(self.log_path, run.run_id, entity)
        checks = views.check_results(run, record_id, wording) if entity == "invoice" else []
        reasons = [r for c in checks for r in c["reasons"]]
        vendor_id = record["vendor_id"] if entity == "invoice" else record_id
        same = invoices[invoices["vendor_id"] == vendor_id]
        marked = {record_id} if entity == "invoice" else set(record["top_invoices"])
        points = [{"id": i, "date": d, "amount": a, "marked": i in marked, "named": i not in marked and views.names(i, reasons)}
                  for i, d, a in zip(same.index, same["date"], same["amount"])]
        others = views.related(invoices, record_id, reasons) if entity == "invoice" else same.head(PAGE)
        past = log[log["record_id"] == record_id].iloc[::-1]
        return clean({
            "entity": entity, "id": record_id, "name": views.short_id(record_id), "vendor_id": vendor_id, "vendor_name": views.short_id(vendor_id),
            "rank": record["rank"], "of": len(table), "score": record["score"], "currency": record["currency"], "reason": record["reason"],
            "amount": record["amount" if entity == "invoice" else "total"], "concerns": record["concerns"] if entity == "invoice" else [],
            "status": views.statuses(log, [record_id]).iloc[0], "blacklisted": bool(source.get("blacklisted_flag") == 1),
            "checks": checks, "points": points, "middle": same["amount"].median(), "fields": self.fields(entity, record, source),
            "top": self.rows(invoices.loc[record["top_invoices"]], "invoice") if entity == "vendor" else [],
            "others": self.rows(others, "invoice"), "place": self.place(run, entity, record_id, budget, wanted),
            "history": [{"status": views.STATUS[r.decision], "why": r.dismiss_reason, "note": r.note, "reviewer": r.reviewer,
                         "when": r.timestamp.isoformat()} for r in past.itertuples()]})

    @staticmethod
    def fields(entity, record, source):
        if entity == "invoice":
            hour = source.get("submission_hour")
            return [["Date", record["date"]], ["Department", record["department"]], ["Type", source.get("invoice_type")],
                    ["Payment terms", source.get("payment_terms")],
                    ["Submitted", None if pd.isna(hour) else f"In the hour from {int(hour):02d}:00"]]
        days, black = source["supplier_age_days"], source["blacklisted_flag"]
        return [["Country", source["supplier_country"]], ["Registered for", None if pd.isna(days) else f"{days:,.0f} days"],
                ["Blacklisted in the source data", None if pd.isna(black) else "Yes" if black == 1 else "No"],
                ["Invoices", f"{record['invoices']:,.0f}"], ["Flagged by any check", f"{record['flagged_invoices']:,.0f}"]]

    def place(self, run, entity, record_id, budget, wanted):
        """Where the record sits in the list it was opened from, for Previous and Next."""
        everything = self.listed(run, entity, budget)
        # A record that was just reviewed no longer matches "Not reviewed", but still has a place there.
        status = wanted.get("status")
        df = self.filtered(everything, entity, wanted | {"status": None})
        if record_id not in df.index:
            return None
        if status:
            df = df[(df["status"] == status) | (df.index == record_id)]
        at = df.index.get_loc(record_id)
        waiting = df.index[at + 1:][(df["status"].iloc[at + 1:] == views.NOT_REVIEWED).to_numpy()]
        return {"at": at + 1, "of": len(df), "previous": df.index[at - 1] if at else None,
                "next": df.index[at + 1] if at + 1 < len(df) else None, "next_waiting": waiting[0] if len(waiting) else None}

    def decide(self, run_id, entity, record_id, decision, reviewer, why, note):
        run = self.run(run_id)
        invoices, vendors, _ = self.tables(run)
        table = invoices if entity == "invoice" else vendors
        if record_id not in table.index:
            raise NotFound("That record is not in these results.")
        record = table.loc[record_id]
        with self.saving:
            save_decision(self.log_path, record_id=record_id, entity_type=entity, decision=decision, reviewer=reviewer.strip(),
                          score=record["score"], top_reason=record["reason"], run_id=run.run_id, dismiss_reason=why or None, note=note.strip())
        return {"status": views.STATUS[decision]}

    # Evaluation

    def evaluation(self, run_id):
        run, sets = self.run(run_id), []
        for file in sorted(run.evaluation.glob(f"metrics_{run.run_id}_*.csv")):
            split = file.stem.removeprefix(f"metrics_{run.run_id}_")
            metrics = pd.read_csv(file)
            metrics["measure"] = [METRICS[m] if pd.isna(b) else f"{METRICS[m]}, top {b:.0%}" for m, b in zip(metrics["metric"], metrics["budget"])]
            table = metrics.pivot(index="measure", columns="detector", values="value")
            table = table[[d for d in NAMES if d in table]].rename(columns=NAMES)
            table = table.join(metrics.drop_duplicates("measure").set_index("measure")[["random", "perfect"]].rename(
                columns={"random": "Random ranking", "perfect": "Perfect ranking"})).loc[metrics["measure"].drop_duplicates()]
            record = file.with_name(f"run_{run.run_id}_{split}.json")
            info = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
            sets.append({"split": split, "columns": list(table), "rows": [[m, *v] for m, v in zip(table.index, table.to_numpy())],
                         "chart": self.chart(run, split).is_file(), "seed": info.get("seed"), "records": info.get("records"),
                         "version": (info.get("dataset") or {}).get("version"), "code": str((info.get("git") or {}).get("commit") or "")[:7]})
        leakage = self.root / self.config["paths"]["results"] / "leakage_check.csv"
        checks = pd.read_csv(leakage) if leakage.is_file() else None
        return clean({"run": run.run_id, "sets": sets, "threshold": self.config["leakage"]["agreement_threshold"],
                      "leakage": None if checks is None else {"columns": list(checks), "rows": checks.to_numpy(dtype=object)}})

    @staticmethod
    def chart(run, split):
        return run.evaluation / f"pr_curves_{run.run_id}_{split}.png"
