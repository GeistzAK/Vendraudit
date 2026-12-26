"""Shared rules for reasons: which ones to show, and that each has a fact the reviewer can check."""

import re

import numpy as np

# An amount in rand, a number of days, an invoice ID given as "invoice <ID>",
# or a supplier ID given as "Supplier <ID>".
FACT = re.compile(r"\bR ?\d|\d day|\b[Ii]nvoice [A-Za-z_-]*\d|\b[Ss]upplier [A-Za-z0-9_-]*\d")


def rand(amount):
    return f"R {amount:,.2f}"


def with_fact(text, amount):
    """Add the invoice amount if the text has nothing to check."""
    return text if FACT.search(text) else f"{text} (invoice amount {rand(amount)})"


def pick(raised, limits, always_one):
    """Positions of the reasons to show, strongest first.

    raised: how much each detail raised the score. Only those with at least `min_share` of the
    total rise are shown, up to `max_count`. With `always_one`, the strongest is shown regardless.
    """
    raised = np.maximum(np.asarray(raised, dtype="float64"), 0)
    total = raised.sum()
    if total == 0:
        return []
    order = np.argsort(-raised, kind="stable")[:limits["max_count"]]
    return [int(i) for n, i in enumerate(order)
            if raised[i] > 0 and (raised[i] / total >= limits["min_share"] or (always_one and n == 0))]
