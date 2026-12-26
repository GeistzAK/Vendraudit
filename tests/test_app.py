import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from small_data import CONFIG
from vendraudit import analysis, views
from vendraudit.evaluation.metrics import budget_to_k
from vendraudit.scoring.review_log import load_log, save_decision

REPO = Path(__file__).resolve().parents[1]
APP = CONFIG | {"app": {"saved_run": "c1", "settings_from": "c1", "explain_share": 0.2, "runs": "runs"},
                "paths": CONFIG["paths"] | {"review_log": "review_log.csv"},
                "leakage": {"agreement_threshold": 0.91},
                "evaluation": CONFIG["evaluation"] | {"split": [0.6, 0.2, 0.2]}}


def raw_files(labels=True):
    """300 invoices from 10 suppliers in the Kaggle layout. Large amounts are labelled."""
    rng, n = np.random.default_rng(0), 300
    amount = rng.lognormal(8, 1, n).round(2)
    files = {
        "invoices": pd.DataFrame({
            "invoice_id": [f"I{i:03}" for i in range(n)], "supplier_id": [f"S{i}" for i in rng.integers(10, size=n)],
            "department_id": [f"D{i}" for i in rng.integers(4, size=n)],
            "invoice_date": (pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")).strftime("%Y-%m-%d"),
            "invoice_amount": amount, "currency": "ZAR", "payment_terms": "NET30", "invoice_type": "GOODS",
            "submission_hour": rng.integers(0, 24, n)}),
        "suppliers": pd.DataFrame({
            "supplier_id": [f"S{i}" for i in range(10)], "supplier_country": "ZA", "supplier_age_days": 400,
            "supplier_risk_score": 0.1, "blacklisted_flag": [1] + [0] * 9, "avg_invoice_amount": 1.0}),
    }
    if labels:
        files["labels"] = pd.DataFrame({"invoice_id": files["invoices"]["invoice_id"], "fraud_type": "NONE", "explanations": "{}",
                                        "is_fraud": (amount > np.quantile(amount, 0.8)).astype(int)})
    return files


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A project folder with one finished analysis."""
    root = tmp_path_factory.mktemp("project")
    (root / "results").mkdir()
    best = {"max_depth": 2, "learning_rate": 0.1, "min_child_weight": 2.5, "subsample": 0.8, "colsample_bytree": 0.7}
    (root / "results" / "boosting_c1.json").write_text(json.dumps({"best_trial": best, "feature_set": "no_rule_columns"}))
    (root / "config.yaml").write_text(yaml.safe_dump(APP))
    tables, problems = analysis.check_files(raw_files())
    assert problems == {}
    steps = []
    run_id = analysis.analyse(tables, APP, root, 0.05, steps.append)
    assert steps == ["prepare", "rules", "iforest", "boosting", "combined", "evaluate"]
    return root, run_id


@pytest.fixture
def project(finished, tmp_path, monkeypatch):
    """A fresh copy for each test, so decisions don't carry over."""
    root = tmp_path / "project"
    shutil.copytree(finished[0], root)
    monkeypatch.setenv("VENDRAUDIT_ROOT", str(root))
    monkeypatch.delitem(sys.modules, "common", raising=False)       # it reads the folder when first loaded
    return root, finished[1]


def the_run(root):
    return views.list_runs(APP, root)[0]


# Uploads and analysis

@pytest.mark.parametrize("name, expected", [
    ("invoices.csv", "invoices"), ("Invoices (1).parquet", "invoices"), ("suppliers.csv", "suppliers"), ("sales.csv", None)])
def test_files_are_recognised_by_name(name, expected):
    assert analysis.recognise(name) == expected


def test_file_problems_are_listed_under_their_file():
    files = raw_files()
    files["invoices"] = files["invoices"].rename(columns={"invoice_amount": "total"})
    del files["suppliers"]
    tables, problems = analysis.check_files(files)
    assert tables is None
    assert "missing column(s) invoice_amount" in problems["invoices"][0]
    assert problems[""] == ["The suppliers file is missing."]


def test_analysis_trains_one_model_with_the_earlier_settings(finished):
    root, run_id = finished
    record = json.loads((root / "runs" / run_id / "results" / f"boosting_{run_id}.json").read_text())
    assert len(record["trials"]) == 1 and record["feature_set"] == "no_rule_columns"
    assert record["best_trial"]["max_depth"] == 2 and record["best_trial"]["learning_rate"] == pytest.approx(0.1)
    # The project's own results folder is left alone.
    assert [p.name for p in (root / "results").iterdir()] == ["boosting_c1.json"]


def test_only_the_riskiest_invoices_are_explained(finished):
    root, run_id = finished
    scores = pd.read_parquet(root / "runs" / run_id / "scores" / f"boosting_{run_id}.parquet").sort_values("score", ascending=False)
    explained = scores["signals"] != "{}"
    assert 60 <= explained.sum() < 300 and explained[:60].all()
    assert (scores.loc[scores["flagged"], "reasons"] != "[]").all()


def test_same_files_give_the_same_scores(finished):
    root, run_id = finished
    config = copy.deepcopy(APP) | {"app": APP["app"] | {"runs": "again"}}
    again = analysis.analyse(analysis.check_files(raw_files())[0], config, root, 0.05)
    for detector in ["rules", "iforest", "boosting", "combined"]:
        first, second = [pd.read_parquet(root / folder / r / "scores" / f"{detector}_{r}.parquet").drop(columns="run_id")
                         for folder, r in [("runs", run_id), ("again", again)]]
        pd.testing.assert_frame_equal(first, second)


def test_files_without_labels_skip_boosting(finished, tmp_path):
    tables, _ = analysis.check_files(raw_files(labels=False))
    assert analysis.detectors_for(tables) == ["rules", "iforest"]
    analysis.analyse(tables, APP, tmp_path, 0.05)
    run = the_run(tmp_path)
    invoices = views.load_invoices(run)
    assert len(invoices) == 300 and len(views.load_vendors(run, invoices)) == 10
    assert not run.evaluation.exists()


def test_an_unfinished_analysis_is_not_listed(project):
    root, run_id = project
    (root / "runs" / run_id / "run.json").unlink()
    assert views.list_runs(APP, root) == []


# What the screens show

def test_invoices_are_ranked_and_budgeted(finished):
    invoices = views.load_invoices(the_run(finished[0]))
    assert invoices["score"].is_monotonic_decreasing and invoices["rank"].tolist() == list(range(1, 301))
    assert len(views.within_budget(invoices, 0.05)) == budget_to_k(0.05, 300) == 15
    blacklisted = invoices[invoices["vendor_id"] == "S0"]
    assert blacklisted["concerns"].map(lambda c: "Blacklisted supplier" in c).all()
    assert blacklisted["flagged_by"].map(lambda c: "Rule checks" in c).all()


def test_wording_places_a_bare_amount_and_marks_the_assumed_limit():
    wording = views.Wording([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
    assert wording("Invoice amount is R 900.00") == "Invoice amount of R 900.00 is higher than 80.0% of all invoices in this data"
    assert wording("Invoice amount is R 200.00") == "Invoice amount of R 200.00 is lower than 80.0% of all invoices in this data"
    assert wording("Invoice I1 (R 1,000.00): Invoice amount is R 1,000.00") == (
        "Invoice I1 (R 1,000.00): Invoice amount of R 1,000.00 is the highest in this data")
    assert "just under the assumed R10,000 approval limit" in wording("2 invoices, each just under the R10,000 limit, R 1.00 in total")
    usual = "Amount is 2.0 times this supplier's usual invoice (R 900.00 against R 450.00)"
    assert wording(usual, from_rule=True) == usual and "average invoice" in wording(usual)
    unchanged = "Supplier is marked as blacklisted in the source data (invoice amount R 900.00)"
    assert wording(unchanged) == unchanged


def test_main_reason_prefers_a_rule_then_anything_beyond_the_amount():
    amount = "Invoice amount is R 900.00"
    assert views.main_reason(["rule"], [amount, "other"]) == "rule"
    assert views.main_reason([], [amount, "other"]) == "other"
    assert views.main_reason([], [amount]) == amount
    assert views.main_reason([], []) == "Nothing unusual found"


def test_related_invoices_put_the_named_one_first(finished):
    invoices = views.load_invoices(the_run(finished[0]))
    this = invoices.index[0]
    same = invoices[(invoices["vendor_id"] == invoices.loc[this, "vendor_id"]) & (invoices.index != this)]
    furthest = (same["date"] - invoices.loc[this, "date"]).abs().idxmax()
    found = views.related(invoices, this, [f"Same supplier and amount as invoice {furthest}, 3 days earlier"])
    assert found.index[0] == furthest and this not in found.index
    assert found["vendor_id"].nunique() == 1


def test_status_is_the_last_decision_of_the_same_run(tmp_path):
    path = tmp_path / "log.csv"
    common = {"record_id": "I1", "entity_type": "invoice", "reviewer": "A", "score": 0.5, "top_reason": "r"}
    save_decision(path, **common, run_id="r1", decision="investigate")
    save_decision(path, **common, run_id="r1", decision="dismiss", dismiss_reason="other")
    save_decision(path, **common, run_id="r2", decision="investigate")
    log = views.decisions(path, "r1", "invoice")
    assert views.statuses(log, ["I1", "I2"]).tolist() == ["Dismissed", "Not reviewed"]


# The screens themselves

def open_app(**state):
    app = AppTest.from_file(str(REPO / "app" / "Home.py"), default_timeout=60)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def click(app, label):
    next(b for b in app.button if b.label == label).click()
    app.run()
    assert not app.exception, app.exception
    return app


def text_of(app):
    return " ".join(str(e.value) for kind in ["title", "header", "subheader", "markdown", "caption", "info", "error", "success", "warning"]
                    for e in getattr(app, kind))


def test_ranked_list_shows_the_top_items_and_the_note(project):
    app = click(open_app(), "Start reviewing")
    assert app.title[0].value == "Ranked list"
    assert "They do not prove fraud" in text_of(app)
    assert len(app.dataframe[0].value) == 15
    app.multiselect[0].set_value(["Blacklisted supplier"]).run()
    assert not app.exception
    assert app.dataframe[0].value["vendor_id"].eq("S0").all()


def test_a_decision_is_saved_and_shown(project):
    root, run_id = project
    top = views.load_invoices(the_run(root)).index[0]
    app = click(open_app(run_id=run_id, item=("invoice", top)), "Start reviewing")
    app.switch_page("screens/item_detail.py").run()
    assert not app.exception and app.title[0].value == f"Invoice {top}"
    click(app, "Save decision")
    assert "Add your name and a decision" in text_of(app)
    app.text_input[0].set_value("Test Reviewer")
    app.radio[0].set_value("dismiss").run()
    click(app, "Save decision")
    assert "a reason for dismissing" in text_of(app)
    app.selectbox[0].set_value("data_error")
    app.text_area[0].set_value("Typed twice")
    click(app, "Save decision")
    assert "Saved as Dismissed" in text_of(app)
    log = load_log(root / "review_log.csv")
    assert log[["record_id", "decision", "dismiss_reason", "note", "run_id"]].values.tolist() == [
        [top, "dismiss", "data_error", "Typed twice", run_id]]


def test_home_sums_up_the_list(project):
    root, run_id = project
    top = views.load_invoices(the_run(root)).head(15)
    save_decision(root / "review_log.csv", record_id=top.index[0], entity_type="invoice", reviewer="A", score=0.5, top_reason="r",
                  run_id=run_id, decision="investigate")
    app = open_app()
    assert not app.exception
    shown = {m.label: m.value for m in app.metric}
    assert shown["Invoices to review"] == "15" and shown["Reviewed so far"] == "1"
    assert shown["Value of those invoices"] == f"ZAR {top['amount'].sum():,.0f}"
    assert "1 to investigate, 0 dismissed" in text_of(app) and "They do not prove fraud" in text_of(app)
    assert app.dataframe[0].value["id"].tolist() == top.index[1:6].tolist()


def test_after_a_decision_the_next_unreviewed_item_is_offered(project):
    root, run_id = project
    first, second, third = views.load_invoices(the_run(root)).index[:3]
    save_decision(root / "review_log.csv", record_id=second, entity_type="invoice", reviewer="A", score=0.5, top_reason="r",
                  run_id=run_id, decision="investigate")
    app = open_app(run_id=run_id, item=("invoice", first))
    app.switch_page("screens/item_detail.py").run()
    assert next(b for b in app.button if b.label == "Previous").disabled
    assert click(app, "Next").title[0].value == f"Invoice {second}"
    click(app, "Previous")
    app.text_input[0].set_value("Test Reviewer")
    app.radio[0].set_value("investigate").run()
    click(app, "Save decision")
    assert click(app, "Review next invoice").title[0].value == f"Invoice {third}"
    assert "Saved as" not in text_of(app)


def test_filters_are_kept_when_coming_back(project):
    app = click(open_app(), "Start reviewing")
    app.multiselect[0].set_value(["Blacklisted supplier"]).run()
    app.switch_page("screens/item_detail.py").run()
    app.switch_page("screens/ranked_list.py").run()
    assert not app.exception and app.multiselect[0].value == ["Blacklisted supplier"]


def test_different_currencies_are_not_added_up(project):
    sys.path.insert(0, str(REPO / "app"))
    try:
        import common
    finally:
        sys.path.pop(0)
    df = pd.DataFrame({"amount": [2_500_000.0, 1_000_000.0], "currency": ["ZAR", "USD"]})
    assert common.short_money(df) == "Several currencies"
    assert common.short_money(df.assign(currency="ZAR")) == "ZAR 3.5 million"


def test_supplier_and_evaluation_screens_open(project):
    root, run_id = project
    app = open_app(run_id=run_id, item=("vendor", "S0"))
    app.switch_page("screens/item_detail.py").run()
    assert not app.exception and "Supplier S0" in text_of(app) and "is blacklisted" in text_of(app)
    app.switch_page("screens/evaluation.py").run()
    assert not app.exception and "not detection ability" in text_of(app)
    assert "Random ranking" in app.table[0].value.columns


def test_run_screen_needs_files_first_then_runs(project):
    app = open_app()
    app.switch_page("screens/run_analysis.py").run()
    assert "Upload your files first" in text_of(app)
    app.session_state["uploaded"] = analysis.check_files(raw_files(labels=False))[0]
    app.run()
    assert "Skipped" in text_of(app)
    click(app, "Run analysis")
    assert "Analysis finished" in text_of(app)
    click(app, "Open the ranked list")
    assert app.title[0].value == "Ranked list" and len(app.dataframe[0].value) == 15


def test_no_results_points_to_upload(project):
    root, run_id = project
    shutil.rmtree(root / "runs")
    app = open_app()
    assert not app.exception and "There are no results yet" in text_of(app)
    assert app.title[0].value == "Vendraudit"
    assert click(app, "Upload files").title[0].value == "Upload files"


def test_reviewer_screens_use_plain_words():
    banned = ["Isolation Forest", "gradient", "boosting", "SHAP", "z-score", "PR-AUC", "fraudulent", "proven"]
    shown = " ".join([*views.CHECKS.values(), *views.CHECK_HELP.values(), *views.CONCERNS, views.NO_RULE])
    assert not [word for word in banned if word.lower() in shown.lower()]
