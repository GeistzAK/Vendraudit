import streamlit as st

import common
from vendraudit import views

st.title("Ranked list")
top = st.columns([3, 2])
with top[0]:
    run = common.choose_run()
budgets = common.config()["evaluation"]["budgets"]
wanted = st.session_state.get("budget", run.budget)
with top[1]:
    budget = st.segmented_control("Show the riskiest", budgets, default=wanted if wanted in budgets else budgets[-1],
                                  format_func=lambda b: f"{b:.0%}", required=True)
st.session_state["budget"] = budget
common.risk_note()

invoices, vendors = common.tables(run)
SCORE = st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.1f", width="small")


def show(df, entity, columns, column_config):
    """The filtered table. Choosing a row opens it."""
    if df.empty:
        st.info("Nothing matches these filters.")
        return
    shown = df.assign(score=df["score"] * 100).reset_index()
    event = st.dataframe(shown, column_order=columns, column_config={"score": SCORE} | column_config, hide_index=True,
                         width="stretch", height=560, on_select="rerun", selection_mode="single-row", key=f"table_{entity}")
    if event.selection.rows:
        st.session_state["item"] = (entity, shown["id"].iloc[event.selection.rows[0]])
        common.go_to("Item detail")


def search(df, text, columns):
    text = text.strip().lower()
    found = [df[c].astype(str).str.lower().str.contains(text, regex=False) for c in columns]
    return df[sum(found) > 0] if text else df


invoice_tab, vendor_tab = st.tabs(["Invoices", "Suppliers"])
with invoice_tab:
    df = views.within_budget(invoices, budget)
    log = views.decisions(common.log_path(), run.run_id, "invoice")
    df = df.assign(status=views.statuses(log, df.index))
    for column, (label, value) in zip(st.columns(3), [
            ("Invoices checked", len(invoices)), ("To review", len(df)),
            ("Reviewed so far", int((df["status"] != views.NOT_REVIEWED).sum()))]):
        column.metric(label, f"{value:,}")
    row = st.columns([3, 3, 2, 2, 2])
    concerns = row[0].multiselect("Type of concern", [*views.CONCERNS, views.NO_RULE], placeholder="All types")
    checks = row[1].multiselect("Flagged by", [n for n in views.CHECKS.values()], placeholder="Any check")
    status = row[2].selectbox("Status", ["All", views.NOT_REVIEWED, *views.STATUS.values()])
    text = row[3].text_input("Find by ID", placeholder="Invoice or supplier", key="find_invoice")
    lowest = float(df["score"].min() * 100)
    if lowest < 99.9:
        least = row[4].slider("Lowest risk score", int(lowest), 100, int(lowest))
        df = df[df["score"] * 100 >= least]
    if concerns:
        df = df[df["concerns"].map(lambda have: any(c in have for c in concerns))]
    if checks:
        df = df[df["flagged_by"].map(lambda have: any(c in have for c in checks))]
    if status != "All":
        df = df[df["status"] == status]
    df = search(df.assign(invoice=df.index), text, ["invoice", "vendor_id"])
    df = df.assign(supplier=df["vendor_id"].map(views.short_id))
    st.caption(f"{len(df):,} invoices, riskiest first. Tick the box beside an invoice to open it.")
    show(df, "invoice", ["rank", "score", "id", "supplier", "amount", "currency", "date", "status", "reason", "concerns", "flagged_by"], {
        "rank": st.column_config.NumberColumn("Rank", width=60), "id": "Invoice", "supplier": "Supplier",
        "amount": st.column_config.NumberColumn("Amount", format="%,.2f"), "currency": st.column_config.TextColumn("Currency", width=70),
        "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"), "reason": st.column_config.TextColumn("Main reason", width="large"),
        "concerns": st.column_config.ListColumn("Type of concern"), "flagged_by": st.column_config.ListColumn("Flagged by"),
        "status": "Status"})
    with st.expander("What these files can't show"):
        st.write("Some risks need records that aren't in this data. A bank account shared by a supplier and an employee needs "
                 "supplier bank details and employee records. An invoice above its purchase order needs purchase orders.")

with vendor_tab:
    df = views.within_budget(vendors, budget)
    log = views.decisions(common.log_path(), run.run_id, "vendor")
    df = df.assign(status=views.statuses(log, df.index), full=df.index)
    text = st.text_input("Find a supplier", placeholder="ID", key="find_vendor")
    df = search(df, text, ["full"]).assign(supplier=lambda d: d["full"].map(views.short_id))
    st.caption(f"{len(df):,} of {len(vendors):,} suppliers, riskiest first. The score is the average of each supplier's "
               f"{common.config()['placeholders']['combine']['vendor_top_invoices']} riskiest invoices.")
    show(df, "vendor", ["rank", "score", "supplier", "invoices", "flagged_invoices", "total", "currency", "status", "reason"], {
        "rank": st.column_config.NumberColumn("Rank", width=60), "supplier": "Supplier",
        "invoices": st.column_config.NumberColumn("Invoices", format="localized"),
        "flagged_invoices": st.column_config.NumberColumn("Flagged by any check", format="localized"),
        "total": st.column_config.NumberColumn("Total billed", format="%,.2f"), "currency": st.column_config.TextColumn("Currency", width=70),
        "reason": st.column_config.TextColumn("Main reason", width="large"), "status": "Status"})

path = common.log_path()
if path.is_file():
    st.download_button("Download the review log", path.read_bytes(), "review_log.csv", "text/csv", icon=":material/download:",
                       on_click="ignore")
