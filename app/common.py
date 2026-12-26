"""Shared by every screen: settings, the chosen results, and small display helpers."""

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from vendraudit import views

# VENDRAUDIT_ROOT lets the tests point the app at a small made-up dataset.
ROOT = Path(os.environ.get("VENDRAUDIT_ROOT") or Path(__file__).resolve().parents[1])
NOTE = "Flags show risk for review. They do not prove fraud."
# Not in a folder called "pages": Streamlit would build its own menu from it.
PAGES = {
    "Home": ("home.py", ":material/home:"), "Upload": ("upload.py", ":material/upload_file:"),
    "Run analysis": ("run_analysis.py", ":material/play_circle:"),
    "Ranked list": ("ranked_list.py", ":material/format_list_numbered:"),
    "Item detail": ("item_detail.py", ":material/description:"), "Evaluation": ("evaluation.py", ":material/monitoring:"),
}


def go_to(name):
    st.switch_page(f"screens/{PAGES[name][0]}")


def config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def log_path():
    return ROOT / config()["paths"]["review_log"]


def choose_run(label="Results from"):
    """A picker for the finished runs. Stops the page with a way forward if there are none."""
    runs = {run.run_id: run for run in views.list_runs(config(), ROOT)}
    if not runs:
        st.info("There are no results yet. Upload your files and run the analysis first.")
        if st.button("Upload files", type="primary"):
            go_to("Upload")
        st.stop()
    ids = list(runs)
    current = st.session_state.get("run_id")
    chosen = st.selectbox(label, ids, index=ids.index(current) if current in runs else 0,
                          format_func=lambda i: runs[i].title)
    if chosen != current:
        st.session_state["run_id"] = chosen
        st.session_state.pop("item", None)      # it belonged to the other results
    return runs[chosen]


def stamp(run):
    """Changes when a run's scores are written again, so the cache never shows old ones."""
    return max(p.stat().st_mtime_ns for p in run.scores.glob(f"*_{run.run_id}.parquet"))


@st.cache_data(show_spinner="Loading the results…", max_entries=3)
def _tables(run, stamp_value):
    invoices = views.load_invoices(run)
    return invoices, views.load_vendors(run, invoices)


def tables(run):
    """(invoices, suppliers), each riskiest first."""
    return _tables(run, stamp(run))


@st.cache_resource(show_spinner=False, max_entries=3)
def _wording(run, stamp_value):
    return views.Wording(tables(run)[0]["amount"])


def wording(run):
    return _wording(run, stamp(run))


def money(amount, currency):
    text = f"{amount:,.2f}"
    return f"{currency} {text}" if pd.notna(currency) and currency else text


def points(score):
    """Risk scores are stored from 0 to 1 and shown from 0 to 100."""
    return f"{score * 100:.1f}"


def plain(text):
    """Text from the data, safe to show where Streamlit would read it as formatting."""
    for mark in "\\`*_{}[]<>()#+-.!|$~:":
        text = str(text).replace(mark, "\\" + mark)
    return re.sub(r"\bR (?=\d)", "R\u00a0", text)      # keeps "R 1,000.00" on one line


def risk_note():
    st.info(NOTE, icon=":material/info:")
