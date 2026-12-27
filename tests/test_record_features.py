import copy

import numpy as np
import pandas as pd
import pytest

from vendraudit.data.adapters.kaggle_invoice import LABEL_RULE_COLUMNS
from vendraudit.features.record_features import (FEATURE_SETS, KAGGLE_COLUMNS, build_features, describe,
                                                 feature_phrases)
from vendraudit.scoring.reasons import FACT

SETTINGS = {"count_windows_days": [7, 30], "department_window_days": 90,
            "round_amount_multiple": 100, "min_earlier_invoices": 2, "approval_limit": 10000}


def boosting(feature_set="all"):
    return {"feature_set": feature_set, "features": SETTINGS}


def make_tables(rows):
    """rows: (invoice_id, vendor_id, department, date, amount)"""
    invoice = pd.DataFrame(rows, columns=["invoice_id", "vendor_id", "department", "date", "amount"])
    invoice["date"] = pd.to_datetime(invoice["date"])
    invoice["amount"] = invoice["amount"].astype(float)
    source = pd.DataFrame({"invoice_id": invoice["invoice_id"], "currency": "ZAR", "payment_terms": "NET60",
                           "invoice_type": "SERVICES", "submission_hour": 9.0, "split": "train"})
    vendors = sorted(invoice["vendor_id"].unique())
    return {
        "invoice": invoice,
        "source_invoice": source.assign(**{c: 0.0 for c in KAGGLE_COLUMNS}),
        "source_vendor": pd.DataFrame({
            "vendor_id": vendors, "supplier_country": "ZA", "supplier_age_days": 400.0,
            "supplier_risk_score": 0.1, "blacklisted_flag": 0.0, "avg_invoice_amount": 150.0}),
    }


@pytest.fixture
def tables():
    return make_tables([
        ("I1", "S1", "D1", "2023-01-01", 100),
        ("I2", "S1", "D2", "2023-01-05", 300),
        ("I3", "S1", "D1", "2023-01-10", 400),
        ("I4", "S1", "D1", "2023-01-10", 9999.5),   # same day as I3
        ("I5", "S1", "D1", "2023-06-01", 50.25),    # after I3
        ("I6", "S2", "D1", "2023-01-02", 300),
    ])


def random_tables(n=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 200, n), unit="D")
    return make_tables([(f"I{i:03}", f"S{rng.integers(6)}", f"D{rng.integers(5)}", dates[i],
                         round(rng.lognormal(8, 1), 2)) for i in range(n)])


def test_history_features_by_hand(tables):
    row = build_features(tables, boosting()).loc["I3"]     # history: I1 (100) and I2 (300)
    assert row["amount_ratio_history"] == pytest.approx(400 / 200)
    assert row["amount_zscore_history"] == pytest.approx((400 - 200) / np.std([100, 300], ddof=1))
    assert row["days_since_previous"] == 5
    assert row["invoices_previous_7d"] == 1
    assert row["invoices_previous_30d"] == 2
    assert row["departments_previous_90d"] == 2
    assert row["department_spend_share_90d"] == pytest.approx(100 / 400)     # I1 of I1 + I6


def test_first_invoice_has_no_history(tables):
    row = build_features(tables, boosting()).loc["I1"]
    assert row[["amount_ratio_history", "amount_zscore_history", "days_since_previous",
                "department_spend_share_90d"]].isna().all()
    assert (row[["invoices_previous_7d", "invoices_previous_30d", "departments_previous_90d"]] == 0).all()


def test_later_and_same_day_invoices_change_nothing(tables):
    before = build_features(tables, boosting())
    tables["invoice"].loc[tables["invoice"]["invoice_id"].isin(["I4", "I5"]), ["amount", "department"]] = [1.0, "D9"]
    after = build_features(tables, boosting())
    pd.testing.assert_frame_equal(before.loc[["I1", "I2", "I3", "I6"]], after.loc[["I1", "I2", "I3", "I6"]])


def test_removing_the_future_changes_nothing():
    tables = random_tables()
    cutoff = pd.Timestamp("2023-04-10")
    past = copy.deepcopy(tables)
    past["invoice"] = past["invoice"][past["invoice"]["date"] <= cutoff]
    part = build_features(past, boosting("no_rule_columns"))
    assert 0 < len(part) < len(tables["invoice"])
    pd.testing.assert_frame_equal(part, build_features(tables, boosting("no_rule_columns")).loc[part.index])


def test_matches_a_slow_plain_calculation():
    tables = random_tables(seed=1)
    built, inv = build_features(tables, boosting()), tables["invoice"]
    for row in inv.itertuples():
        gap = (row.date - inv["date"]).dt.days
        own = inv[(inv["vendor_id"] == row.vendor_id) & (gap > 0)]
        recent = inv[(gap > 0) & (gap <= 90)]
        spend = recent[recent["department"] == row.department]
        expected = {
            "amount_ratio_history": row.amount / own["amount"].mean() if len(own) > 1 else np.nan,
            "amount_zscore_history": (row.amount - own["amount"].mean()) / own["amount"].std() if len(own) > 1 else np.nan,
            "days_since_previous": gap[own.index].min() if len(own) else np.nan,
            "invoices_previous_7d": (gap[own.index] <= 7).sum(),
            "invoices_previous_30d": (gap[own.index] <= 30).sum(),
            "departments_previous_90d": recent.loc[recent["vendor_id"] == row.vendor_id, "department"].nunique(),
            "department_spend_share_90d":
                spend.loc[spend["vendor_id"] == row.vendor_id, "amount"].sum() / spend["amount"].sum() if len(spend) else np.nan,
        }
        assert built.loc[row.invoice_id, list(expected)].to_dict() == pytest.approx(expected, nan_ok=True)


def test_row_order_does_not_matter():
    tables = random_tables()
    built = build_features(tables, boosting())
    assert built.index.tolist() == tables["invoice"]["invoice_id"].tolist()
    shuffled = {name: df.sample(frac=1, random_state=3) for name, df in tables.items()}
    pd.testing.assert_frame_equal(build_features(shuffled, boosting()).loc[built.index], built)


def test_both_feature_sets_build(tables):
    everything, reduced = (build_features(tables, boosting(s)) for s in FEATURE_SETS)
    assert {*LABEL_RULE_COLUMNS, *KAGGLE_COLUMNS} <= set(everything.columns)
    assert not set(reduced.columns) & {*LABEL_RULE_COLUMNS, *KAGGLE_COLUMNS}
    assert set(reduced.columns) < set(everything.columns)
    for built in (everything, reduced):
        assert len(built) == len(tables["invoice"])
        assert not {"avg_invoice_amount", "split", "is_fraud"} & set(built.columns)


def test_unknown_feature_set_is_rejected(tables):
    with pytest.raises(ValueError, match="feature_set"):
        build_features(tables, boosting("everything"))


def test_labels_are_not_needed_or_used(tables):
    expected = build_features(tables, boosting())
    tables["label"] = pd.DataFrame({"record_id": tables["invoice"]["invoice_id"], "is_fraud": True})
    pd.testing.assert_frame_equal(build_features(tables, boosting()), expected)


@pytest.mark.parametrize("amount, is_round", [(5000, 1), (300, 1), (350, 0), (299.99, 0), (100.01, 0)])
def test_round_amounts(amount, is_round):
    built = build_features(make_tables([("I1", "S1", "D1", "2023-01-01", amount)]), boosting())
    assert built.loc["I1", "amount_is_round"] == is_round


def test_missing_department_is_left_out_of_the_links(tables):
    tables["invoice"].loc[0, "department"] = None      # I1
    built = build_features(tables, boosting())
    assert np.isnan(built.loc["I1", "department_spend_share_90d"])
    assert built.loc["I3", "departments_previous_90d"] == 1


def test_unknown_payment_terms_stop_the_build(tables):
    tables["source_invoice"]["payment_terms"] = "CASH"
    with pytest.raises(ValueError, match="payment_terms.*CASH"):
        build_features(tables, boosting())


def test_ratio_and_zscore_need_enough_earlier_invoices():
    rows = [(f"I{i}", "S1", "D1", f"2023-01-0{i}", 100 * i) for i in range(1, 8)]
    settings = SETTINGS | {"min_earlier_invoices": 5}
    built = build_features(make_tables(rows), {"feature_set": "all", "features": settings})
    columns = ["amount_ratio_history", "amount_zscore_history"]
    assert built.loc[["I1", "I2", "I3", "I4", "I5"], columns].isna().all().all()
    assert built.loc["I6", "amount_ratio_history"] == pytest.approx(600 / 300)     # exactly 5 earlier
    assert built.loc[["I6", "I7"], columns].notna().all().all()


def test_every_feature_has_plain_words(tables):
    phrases = feature_phrases(SETTINGS)
    built = build_features(tables, boosting())
    assert set(phrases) == set(built.columns)
    for name, (phrase, otherwise) in phrases.items():
        texts = [describe(name, value, phrases, 840.0) for value in [1.0, *built[name]] if otherwise or not np.isnan(value)]
        texts += [describe(name, 0.0 if "{" not in phrase else np.nan, phrases, 840.0)] if otherwise else []
        assert all(FACT.search(text) and not set("{}_") & set(text) and "nan" not in text for text in texts), name


@pytest.mark.parametrize("name, value, expected", [
    ("amount_ratio_history", 4.2, "Amount is 4.2 times this supplier's usual invoice (R 840.00 against R 200.00)"),
    ("amount_ratio_history", 0.21, "Amount is 0.21 times this supplier's usual invoice (R 840.00 against R 4,000.00)"),
    ("amount_zscore_history", -1.5, "Amount is 1.5 times the usual variation below this supplier's average so far "
                                    "(invoice amount R 840.00)"),
    ("amount_log", np.log1p(840), "Invoice amount is R 840.00"),
    ("days_since_previous", np.nan, "This is the supplier's first invoice in the data (invoice amount R 840.00)"),
    ("blacklisted_flag", 1.0, "Supplier is marked as blacklisted in the source data (invoice amount R 840.00)"),
    ("blacklisted_flag", 0.0, "Supplier is not marked as blacklisted in the source data (invoice amount R 840.00)"),
])
def test_plain_words(name, value, expected):
    assert describe(name, value, feature_phrases(SETTINGS), 840.0) == expected


def test_share_of_approval_limit(tables):
    built = build_features(tables, boosting("no_rule_columns"))
    amounts = tables["invoice"].set_index("invoice_id")["amount"].loc[built.index]
    assert np.allclose(built["share_of_approval_limit"], amounts / 10000)
    phrases = feature_phrases(SETTINGS)
    assert describe("share_of_approval_limit", 0.95, phrases, 9500) == "Amount is 95% of the R 10,000.00 approval limit"
    assert describe("share_of_approval_limit", 12.33, phrases, 123300) == "Amount is 12.3 times the R 10,000.00 approval limit"


def test_approval_limit_matches_the_rules():
    import yaml
    from pathlib import Path
    config = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text(encoding="utf-8"))
    assert config["boosting"]["features"]["approval_limit"] == config["placeholders"]["rules"]["approval_limit"]
