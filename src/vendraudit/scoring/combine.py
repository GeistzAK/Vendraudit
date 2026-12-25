# Capstone 1 version of Aditya's part (combined risk score). Aditya owns and presents this part;
# the code was written by Himanshu with Claude Code. Settings and reasons: docs/placeholder_defaults.md.
"""Combine the detectors into one score per invoice and one per supplier.

Invoice score = equal-weight mean of the detectors' rank-normalised scores.
Supplier score = mean of its highest invoice scores. It is for the app's vendor tab and can't be
evaluated, because there are no supplier labels.
Settings: placeholders.combine in config.yaml; the reasons: docs/placeholder_defaults.md.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from vendraudit.detectors.boosting import top_share_cutoff
from vendraudit.evaluation.metrics import budget_to_k
from vendraudit.scoring.reasons import pick, rand
from vendraudit.scoring.score_file import load_scores, make_scores, save_scores

NOTE = "Flags show risk for review. They do not prove fraud."


def run(run_id, config, root):
    """Combine the run's score files and save the invoice and supplier scores in one file."""
    root, paths, settings = Path(root), config["paths"], config["placeholders"]["combine"]
    invoices = pd.read_parquet(root / paths["processed"] / "invoice.parquet").set_index("invoice_id")
    split = pd.read_parquet(root / paths["processed"] / "split.parquet")
    train_ids = split.loc[split["split"] == "train", "record_id"]
    files = {name: load_scores(name, run_id, root / paths["scores"]).set_index("record_id").loc[invoices.index]
             for name in settings["detectors"]}

    ranks = pd.DataFrame({name: rank_normalise(f["score"], f.loc[train_ids, "score"]) for name, f in files.items()})
    scores = ranks.mean(axis=1)
    flagged = scores >= top_share_cutoff(scores[train_ids], settings["flag_share"])
    reasons = pd.Series(combine_reasons(ranks, {n: f["reasons"].map(json.loads) for n, f in files.items()},
                                        flagged, config["reasons"]), index=ranks.index)
    signals = [{"note": NOTE, "ranks": row} for row in ranks.round(4).to_dict("records")]
    by_invoice = make_scores("combined", run_id, ranks.index, scores, flagged, reasons, signals)
    by_vendor = score_vendors(run_id, invoices.assign(score=scores, reasons=reasons), settings)
    return save_scores(pd.concat([by_invoice, by_vendor], ignore_index=True), root / paths["scores"])


def rank_normalise(scores, train_scores):
    """The share of training invoices that score lower, counting ties as half."""
    ordered = np.sort(train_scores.to_numpy())
    below, up_to = (np.searchsorted(ordered, scores, side=side) for side in ("left", "right"))
    return pd.Series((below + up_to) / (2 * len(ordered)), index=scores.index)


def combine_reasons(ranks, reasons, flagged, limits):
    """The main reason from each detector that raised the score, strongest detector first.

    A detector raised the score if it ranks the invoice above the middle (0.5). The minimum share in
    `limits` applies to how far above. Two reasons that differ only in their numbers count as one.
    """
    names, combined = list(ranks.columns), []
    columns = [reasons[name].tolist() for name in names]
    for row, (rank, flag) in enumerate(zip(ranks.to_numpy(), flagged)):
        shown, kinds = [], set()
        for i in pick(rank - 0.5, limits, always_one=flag):
            for text in columns[i][row]:
                kind = re.sub(r"\(.*?\)|\d[\d.,]*", "", text)
                if kind not in kinds:
                    shown.append(text)
                    kinds.add(kind)
                    break
        if flag and not shown:      # the detectors above the middle gave no reason
            shown = next((columns[i][row][:1] for i in np.argsort(-rank, kind="stable") if columns[i][row]), [])
        combined.append(shown)
    return combined


def score_vendors(run_id, invoices, settings):
    """Mean of each supplier's highest invoice scores. The top share of suppliers is flagged."""
    ordered = invoices.reset_index().sort_values(["vendor_id", "score", "invoice_id"], ascending=[True, False, True])
    top = ordered.groupby("vendor_id").head(settings["vendor_top_invoices"])
    scores = top.groupby("vendor_id")["score"].mean()
    ranked = scores.sort_values(ascending=False, kind="stable")
    flagged = scores >= ranked.iloc[budget_to_k(settings["flag_share"], len(ranked)) - 1]
    reasons, signals = [], []
    for _, rows in top.groupby("vendor_id"):
        reasons.append([f"Invoice {r.invoice_id} ({rand(r.amount)}): {r.reasons[0] if r.reasons else 'nothing unusual found'}"
                        for r in rows.itertuples()])
        signals.append({"note": NOTE, "top_invoices": rows["invoice_id"].tolist()})
    return make_scores("combined", run_id, scores.index, scores, flagged, reasons, signals, entity_type="vendor")
