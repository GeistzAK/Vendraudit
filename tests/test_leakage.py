import copy

import pandas as pd
import pytest

from vendraudit.data.leakage import leakage_check, rebuild_rules, score

CONFIG = {
    "run": {"seed": 42},
    "leakage": {
        "tree_max_depth": 3, "agreement_threshold": 0.91,
        "rebuilt_rules": {
            "split_invoices_30d_above": 3, "split_share_of_90d_average_below": 0.45,
            "amount_zscore_above": 3, "risk_score_above": 0.6, "hour_before": 6,
        },
    },
}
QUIET = {"vendor_id": "S0", "amount": 100.0, "supplier_invoice_count_30d": 1, "supplier_avg_amount_90d": 100.0,
         "blacklisted_flag": 0, "invoice_amount_zscore": 0.0, "supplier_risk_score": 0.1, "submission_hour": 12}


def rules_for(*rows):
    df = pd.DataFrame([{**QUIET, "amount": 100.0 + i, **row} for i, row in enumerate(rows)])
    return rebuild_rules(df, CONFIG["leakage"]["rebuilt_rules"])


@pytest.mark.parametrize("rule, fires, near_miss", [
    ("SPLIT", {"supplier_invoice_count_30d": 4, "amount": 44.0}, {"supplier_invoice_count_30d": 3, "amount": 43.0}),
    ("SPLIT", {"supplier_invoice_count_30d": 4, "amount": 44.0}, {"supplier_invoice_count_30d": 4, "amount": 46.0}),
    ("GHOST_SUPPLIER", {"blacklisted_flag": 1}, {}),
    ("INFLATED", {"invoice_amount_zscore": 3.1}, {"invoice_amount_zscore": 2.9}),
    ("DOC_TAMPER", {"supplier_risk_score": 0.7, "submission_hour": 5}, {"supplier_risk_score": 0.7, "submission_hour": 6}),
    ("DOC_TAMPER", {"supplier_risk_score": 0.7, "submission_hour": 5}, {"supplier_risk_score": 0.6, "submission_hour": 5}),
])
def test_rule_fires_and_stays_quiet_on_a_near_miss(rule, fires, near_miss):
    out = rules_for(fires, near_miss)
    assert out[rule].tolist() == [True, False]
    assert out.drop(columns=rule).to_numpy().sum() == 0


def test_duplicate_needs_same_supplier_and_amount():
    out = rules_for({"amount": 9.0}, {"amount": 9.0}, {"amount": 9.0, "vendor_id": "S1"})
    assert out["DUPLICATE"].tolist() == [True, True, False]


def test_score_on_a_hand_checked_example():
    row = score("x", pd.Series([True, True, False, False]), pd.Series([True, False, True, True]))
    assert (row["precision"], round(row["recall"], 4), row["f1"]) == (0.5, 0.3333, 0.4)


def make_tables(labels_follow_rule):
    n = 40
    ids = [f"I{i}" for i in range(n)]
    ghost = [i % 4 == 0 for i in range(n)]
    fraud = ghost if labels_follow_rule else [i % 5 == 0 for i in range(n)]
    return {
        "invoice": pd.DataFrame({"invoice_id": ids, "vendor_id": ["bad" if g else "ok" for g in ghost],
                                 "amount": [100.0 + i for i in range(n)]}),
        "source_invoice": pd.DataFrame({
            "invoice_id": ids, "supplier_invoice_count_30d": 1.0, "supplier_avg_amount_90d": 100.0,
            "invoice_amount_zscore": 0.0, "submission_hour": 12.0, "split_invoice_flag": 0.0,
            "duplicate_invoice_flag": 0.0}),
        "source_vendor": pd.DataFrame({"vendor_id": ["bad", "ok"], "blacklisted_flag": [1.0, 0.0],
                                       "supplier_risk_score": [0.1, 0.1]}),
        "label": pd.DataFrame({
            "record_id": ids, "entity_type": "invoice", "is_fraud": fraud,
            "source_rationale": ['{"rules": ["GHOST_SUPPLIER"]}' if g else '{"reason": "NONE"}' for g in ghost]}),
    }


@pytest.mark.parametrize("labels_follow_rule", [True, False])
def test_verdict_follows_the_labels(labels_follow_rule):
    result, leaks = leakage_check(make_tables(labels_follow_rule), CONFIG)
    assert leaks is labels_follow_rule
    assert result["differs_from_rationale"].dropna().eq(0).all()


def test_refuses_to_run_without_an_agreed_threshold():
    config = copy.deepcopy(CONFIG)
    config["leakage"]["agreement_threshold"] = None
    with pytest.raises(ValueError, match="agreement_threshold"):
        leakage_check(make_tables(True), config)
