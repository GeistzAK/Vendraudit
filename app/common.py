"""Shared by every screen: settings, the chosen results, and small display helpers."""

import os
import re
from pathlib import Path

import altair as alt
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

ASSETS = Path(__file__).parent / "assets"
INK, MUTED, GRID, ACCENT, STRONG = "#0f172a", "#475569", "#e2e8f0", "#0369a1", "#c2410c"
# One colour per type of concern on every screen. The words are always shown too.
CONCERN_COLOURS = {"Duplicate or split invoice": "blue", "Unusually high amount": "orange", "Blacklisted supplier": "violet",
                   views.NO_RULE: "gray"}
CONCERN_SHORT = {"Duplicate or split invoice": "Duplicate or split", "Unusually high amount": "High amount",
                 "Blacklisted supplier": "Blacklisted", views.NO_RULE: "Unusual pattern"}
STYLE = """<style>
.stApp {background: #f8fafc;}
.stAppHeader {background: transparent;}
.stMainBlockContainer {padding-top: 2.5rem; padding-bottom: 4rem; padding-left: 3rem; padding-right: 3rem; max-width: 1360px;}
[class*="st-key-card"] {background: #ffffff; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);}
[data-testid="stCaptionContainer"] {color: #475569; opacity: 1;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {font-variant-numeric: tabular-nums;}
[data-testid="stMetricLabel"] p {color: #475569;}
/* On small screens the cards wrap instead of being squeezed. */
@media (max-width: 1200px) {
  [data-testid="stColumn"]:has(> div [class*="st-key-card_fact"]) {min-width: 15rem;}
  [data-testid="stColumn"]:has(> div [class*="st-key-card_concerns"]), [data-testid="stColumn"]:has(> div [class*="st-key-card_next"]) {min-width: 26rem;}
}
/* The decision stays in view while the reasons scroll. */
@media (min-width: 900px) {
  [data-testid="stColumn"]:has(.st-key-card_decision) {position: sticky; top: 3.5rem; align-self: flex-start;}
}
</style>"""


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


def short_money(df, column="amount"):
    """A total for a headline, such as "ZAR 334.7 million". Different currencies are never added up."""
    if df["currency"].nunique() > 1:
        return "Several currencies"
    total = df[column].sum()
    size, word = next(((s, w) for s, w in [(1e9, " billion"), (1e6, " million")] if total >= s), (1, ""))
    currency = df["currency"].dropna()
    return f"{currency.iloc[0] + ' ' if len(currency) else ''}{total / size:,.{1 if word else 0}f}{word}"


def header(title, text=""):
    st.title(title, anchor=False)
    if text:
        st.markdown(f":gray[{text}]")


def risk_note():
    st.caption(f":material/info: **{NOTE}**")


def tags(concerns):
    return " ".join(f":{CONCERN_COLOURS[c]}-badge[{c}]" for c in concerns)


def concern_column():
    """The same coloured tags, inside a table."""
    return st.column_config.MultiselectColumn("Type of concern", options=list(CONCERN_COLOURS), color=list(CONCERN_COLOURS.values()),
                                              width=205, format_func=CONCERN_SHORT.get)


def amount_columns(df, label, column="amount", width=105):
    """(column names, settings) for an amount. One shared currency goes in the heading instead of its own column."""
    currencies = df["currency"].dropna().unique()
    single = len(currencies) == 1 and df["currency"].notna().all()
    settings = {column: st.column_config.NumberColumn(f"{label} ({currencies[0]})" if single else label, format="%,.2f", width=width),
                "currency": st.column_config.TextColumn("Currency", width=70)}
    return [column] if single else [column, "currency"], settings


def remember(key, default):
    """Call before drawing a control with this key. Brings back its last value after visiting another screen."""
    if key not in st.session_state:
        st.session_state[key] = st.session_state.setdefault("kept", {}).get(key, default)


def keep(*keys):
    """Call after drawing the controls."""
    st.session_state.setdefault("kept", {}).update({key: st.session_state[key] for key in keys})


def open_item(entity, record_id, queue=None):
    """Show one record. `queue` is the list it was opened from, for the Next button."""
    st.session_state["item"] = (entity, record_id)
    if queue is not None:
        st.session_state["queue"] = (entity, list(queue))


def styled(chart):
    return chart.configure(font="Source Sans, Segoe UI, sans-serif", background="#ffffff").configure_view(stroke=None).configure_axis(
        labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID, tickColor=GRID, labelFontSize=12, titleFontSize=12,
        titleFontWeight="normal").configure_legend(labelColor=INK, labelFontSize=12, title=None, orient="top", symbolSize=90)


def concern_chart(df):
    """How many of these invoices raise each type of concern."""
    counts = df["concerns"].explode().value_counts().rename_axis("concern").reset_index(name="invoices")
    base = alt.Chart(counts).encode(
        y=alt.Y("concern:N", sort="-x", title=None, axis=alt.Axis(
            labelLimit=240, labelColor=INK, labelFontSize=13, domain=False, ticks=False, labelPadding=8)),
        x=alt.X("invoices:Q", axis=None, scale=alt.Scale(domain=[0, float(counts["invoices"].max()) * 1.35])),
        tooltip=[alt.Tooltip("concern:N", title="Type of concern"), alt.Tooltip("invoices:Q", title="Invoices", format=",")])
    bars = base.mark_bar(color=ACCENT, height=18, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=6, color=INK, fontSize=13).encode(text=alt.Text("invoices:Q", format=","))
    st.altair_chart(styled((bars + labels).properties(height=44 * len(counts))), theme=None,
                    alt="; ".join(f"{r.concern}: {r.invoices:,} invoices" for r in counts.itertuples()))


def amount_chart(df, marked, marked_label, named=()):
    """Every invoice from one supplier by date and amount, with the ones that matter picked out."""
    other, also = "Other invoices", "Named in a reason"
    kind = pd.Series(other, index=df.index)
    kind[df.index.isin(named)] = also
    kind[df.index.isin(marked)] = marked_label
    data = df[["date", "amount"]].assign(kind=kind, invoice=df.index).reset_index(drop=True)
    look = {other: ("#64748b", "circle", 0.45, 45), also: (ACCENT, "square", 1, 110), marked_label: (STRONG, "diamond", 1, 170)}
    data = data.sort_values("kind", key=lambda k: k.map(list(look).index), kind="stable")      # the last ones are drawn on top
    # Set as plain values: hiding their legends would also hide the colour and shape legend.
    data["see"], data["size"] = data["kind"].map(lambda k: look[k][2]), data["kind"].map(lambda k: look[k][3])
    names = [n for n in [other, also, marked_label] if (data["kind"] == n).any()]

    def scale(i):
        return alt.Scale(domain=names, range=[look[n][i] for n in names])

    middle = float(data["amount"].median())
    currency = df["currency"].dropna().iloc[0] if df["currency"].notna().any() else ""
    points = alt.Chart(data).mark_point(filled=True, stroke="#ffffff", strokeWidth=1).encode(
        x=alt.X("date:T", title="Invoice date", axis=alt.Axis(grid=False, format="%b %Y", tickCount=6)),
        y=alt.Y("amount:Q", title=f"Amount ({currency})" if currency else "Amount",
                axis=alt.Axis(format=",.0f", tickCount=5, domain=False, ticks=False)),
        color=alt.Color("kind:N", scale=scale(0)), shape=alt.Shape("kind:N", scale=scale(1)),
        opacity=alt.Opacity("see:Q", scale=None, legend=None), size=alt.Size("size:Q", scale=None, legend=None),
        tooltip=[alt.Tooltip("invoice:N", title="Invoice"), alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                 alt.Tooltip("amount:Q", title="Amount", format=",.2f")])
    line = alt.Chart(pd.DataFrame({"amount": [middle]})).mark_rule(color=INK, strokeDash=[5, 4]).encode(y="amount:Q")
    st.altair_chart(styled((line + points).properties(height=270)), theme=None,
                    alt=f"Amounts of {len(df)} invoices from this supplier by date. Half are below {middle:,.2f}.")
    st.caption(f"Dashed line: half of this supplier's {len(df):,} invoices are below {plain(money(middle, currency))}. "
               "The checks compare with its earlier invoices only, so their usual amount can differ.")
