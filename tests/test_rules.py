import json

import numpy as np
import pandas as pd
import pytest

from small_data import CONFIG
from vendraudit.detectors import rules
from vendraudit.scoring.reasons import FACT
from vendraudit.scoring.score_file import load_scores

SETTINGS = CONFIG["placeholders"]["rules"]


def apply(rows, train_ids=None, blacklisted=()):
    """rows: (invoice_id, vendor_id, day, amount). Returns the reasons by invoice and rule."""
    invoice = pd.DataFrame(rows, columns=["invoice_id", "vendor_id", "date", "amount"])
    invoice["date"] = pd.Timestamp("2023-01-01") + pd.to_timedelta(invoice["date"], unit="D")
    invoice["amount"] = invoice["amount"].astype(float)
    vendors = sorted(invoice["vendor_id"].unique())
    tables = {"invoice": invoice, "source_vendor": pd.DataFrame({
        "vendor_id": vendors, "blacklisted_flag": [float(v in blacklisted) for v in vendors]})}
    return rules.apply_rules(tables, invoice["invoice_id"] if train_ids is None else train_ids, SETTINGS)


def fired(found, rule):
    return found.index[found[rule].notna()].tolist()


def test_duplicate():
    found = apply([("I1", "S1", 0, 500), ("I2", "S1", 30, 500)])
    assert found.loc["I2", "duplicate"] == "Same supplier and amount (R 500.00) as invoice I1, 30 days earlier"
    assert fired(found, "duplicate") == ["I2"]          # not the first one


@pytest.mark.parametrize("second", [("I2", "S1", 31, 500), ("I2", "S2", 5, 500), ("I2", "S1", 8, 501)])
def test_duplicate_near_miss(second):
    assert fired(apply([("I1", "S1", 0, 500), second]), "duplicate") == []


def test_near_duplicate():
    found = apply([("I1", "S1", 0, 500), ("I2", "S1", 7, 505)])
    assert found.loc["I2", "duplicate"] == (
        "Same supplier and nearly the same amount (R 505.00 against R 500.00) as invoice I1, 7 days earlier")
    assert fired(apply([("I1", "S1", 0, 500), ("I2", "S1", 7, 505.01)]), "duplicate") == []


def test_an_exact_match_is_named_before_a_closer_near_match():
    found = apply([("I1", "S1", 0, 500), ("I2", "S1", 9, 501), ("I3", "S1", 10, 500)])
    assert "as invoice I1, 10 days earlier" in found.loc["I3", "duplicate"]


def test_duplicates_on_the_same_day_are_both_flagged():
    found = apply([("I1", "S1", 0, 500), ("I2", "S1", 0, 500)])
    assert fired(found, "duplicate") == ["I1", "I2"]
    assert found.loc["I1", "duplicate"].endswith("as invoice I2, on the same day")


def test_split():
    found = apply([("I1", "S1", 0, 8000), ("I2", "S1", 7, 9999.99)])
    assert found.loc["I2", "split"] == (
        "2 invoices from this supplier in 7 days, each just under the R10,000 limit, R 17,999.99 in total")
    assert fired(found, "split") == ["I2"]


@pytest.mark.parametrize("second", [
    ("I2", "S1", 8, 9500), ("I2", "S2", 3, 9500), ("I2", "S1", 3, 7999.99), ("I2", "S1", 3, 10000)])
def test_split_near_miss(second):
    assert fired(apply([("I1", "S1", 0, 9000), second]), "split") == []


HISTORY = [(f"H{i}", "S1", i * 40, a) for i, a in enumerate([90, 95, 100, 105, 110])]     # median 100, MAD 5


def test_high_amount():
    found = apply([*HISTORY, ("I1", "S1", 200, 420)])
    assert found.loc["I1", "high_amount"] == (
        "Amount is 4.2 times this supplier's usual invoice (R 420.00 against R 100.00)")
    # Modified z-score of 3.5 is an amount of 100 + 3.5 x 5 / 0.6745 = 125.95.
    assert fired(apply([*HISTORY, ("I1", "S1", 200, 125.96)]), "high_amount") == ["I1"]
    assert fired(apply([*HISTORY, ("I1", "S1", 200, 125.94)]), "high_amount") == []


def test_high_amount_needs_five_earlier_training_invoices():
    rows = [*HISTORY, ("I1", "S1", 200, 9000)]
    assert fired(apply(rows[1:]), "high_amount") == []
    assert fired(apply(rows, train_ids=["H0", "H1", "H2", "H3"]), "high_amount") == []
    assert fired(apply(rows, train_ids=["H0", "H1", "H2", "H3", "H4"]), "high_amount") == ["I1"]


def test_blacklisted_supplier():
    found = apply([("I1", "S1", 0, 500), ("I2", "S2", 0, 700)], blacklisted=["S1"])
    assert fired(found, "blacklisted") == ["I1"]
    assert found.loc["I1", "blacklisted"] == "Supplier is on the blacklist (invoice amount R 500.00)"


def test_row_median():
    values, keep = np.array([[1.0, 9, 5, 3], [1, 9, 5, 3], [1, 9, 5, 3]]), np.array([[1, 1, 1, 1], [1, 1, 0, 1], [0] * 4])
    assert rules.row_median(values, keep.astype(bool)).tolist() == pytest.approx([4, 3, np.nan], nan_ok=True)


def test_writes_a_valid_score_file(root):
    rules.run("t", CONFIG, root)
    scores = load_scores("rules", "t", root / "scores")
    count = scores["signals"].map(lambda s: sum(json.loads(s).values()))
    reasons = scores["reasons"].map(json.loads)
    assert len(scores) == 300 and scores["flagged"].any()
    assert (scores["score"] == count / 4).all() and (reasons.map(len) == count).all()
    assert (scores["flagged"] == (count > 0)).all()
    assert reasons.explode().dropna().map(lambda text: bool(FACT.search(text))).all()
