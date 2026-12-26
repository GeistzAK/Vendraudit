import streamlit as st

import common
from vendraudit import views

common.header("Ranked list", "The riskiest invoices and suppliers first.")
top = st.columns([3, 2], vertical_alignment="bottom")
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
SCORE = st.column_config.NumberColumn("Risk score", format="%.1f", width=85, help="From 0 to 100. Higher means riskier.")


def show(df, entity, columns, column_config):
    """The filtered table. Choosing a row opens it."""
    if df.empty:
        st.info("Nothing matches these filters. Clear one to see more.")
        return
    shown = df.assign(score=df["score"] * 100).reset_index()
    event = st.dataframe(shown, column_order=columns, column_config={"score": SCORE} | column_config, hide_index=True, row_height=40,
                         width="stretch", height=600, on_select="rerun", selection_mode="single-row", key=f"table_{entity}")
    if event.selection.rows:
        common.open_item(entity, shown["id"].iloc[event.selection.rows[0]], shown["id"])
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
    in_list, reviewed = len(df), int((df["status"] != views.NOT_REVIEWED).sum())
    lowest = int(df["score"].min() * 100)

    for key, default in {"concerns": [], "status": "All", "find_invoice": "", "checks": [], "least": lowest}.items():
        common.remember(key, default)
    st.session_state["least"] = min(max(st.session_state["least"], lowest), 99)     # the range changes with the list length
    row = st.columns([4, 2, 3, 2], vertical_alignment="bottom")
    concerns = row[0].multiselect("Type of concern", [*views.CONCERNS, views.NO_RULE], placeholder="All types", key="concerns")
    status = row[1].selectbox("Status", ["All", views.NOT_REVIEWED, *views.STATUS.values()], key="status")
    text = row[2].text_input("Find by ID", placeholder="Invoice or supplier", key="find_invoice")
    extra = bool(st.session_state["checks"]) + (st.session_state["least"] > lowest)
    with row[3].popover(f"More filters ({extra} on)" if extra else "More filters", icon=":material/tune:", width="stretch"):
        checks = st.multiselect("Flagged by", list(views.CHECKS.values()), placeholder="Any check", key="checks")
        if lowest < 99:
            least = st.slider("Lowest risk score", lowest, 99, key="least")
            if least > lowest:
                df = df[df["score"] * 100 >= least]
    common.keep("concerns", "status", "find_invoice", "checks", "least")

    if concerns:
        df = df[df["concerns"].map(lambda have: any(c in have for c in concerns))]
    if checks:
        df = df[df["flagged_by"].map(lambda have: any(c in have for c in checks))]
    if status != "All":
        df = df[df["status"] == status]
    df = search(df.assign(invoice=df.index), text, ["invoice", "vendor_id"])
    df = df.assign(supplier=df["vendor_id"].map(views.short_id))
    st.markdown(f"**{len(df):,}** of {in_list:,} invoices · **{reviewed:,}** reviewed so far · Tick the box beside an invoice to open it.")
    amount, settings = common.amount_columns(invoices, "Amount")
    show(df, "invoice", ["rank", "id", *amount, "score", "concerns", "reason", "supplier", "date", "status", "flagged_by"], settings | {
        "rank": st.column_config.NumberColumn("Rank", width=60), "id": st.column_config.TextColumn("Invoice", width=105),
        "supplier": st.column_config.TextColumn("Supplier", width=90),
        "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD", width=95),
        "reason": st.column_config.TextColumn("Main reason", width=345), "concerns": common.concern_column(),
        "flagged_by": st.column_config.ListColumn("Flagged by"), "status": st.column_config.TextColumn("Status", width=105)})
    with st.expander("What these files can't show"):
        st.write("Some risks need records that aren't in this data. A bank account shared by a supplier and an employee needs "
                 "supplier bank details and employee records. An invoice above its purchase order needs purchase orders.")

with vendor_tab:
    df = views.within_budget(vendors, budget)
    log = views.decisions(common.log_path(), run.run_id, "vendor")
    df = df.assign(status=views.statuses(log, df.index), full=df.index)
    common.remember("find_vendor", "")
    text = st.text_input("Find a supplier", placeholder="ID", key="find_vendor", width=320)
    common.keep("find_vendor")
    df = search(df, text, ["full"]).assign(supplier=lambda d: d["full"].map(views.short_id))
    st.markdown(f"**{len(df):,}** of {len(vendors):,} suppliers. The score is the average of each supplier's "
                f"{common.config()['placeholders']['combine']['vendor_top_invoices']} riskiest invoices.")
    amount, settings = common.amount_columns(vendors, "Total billed", "total", 145)
    show(df, "vendor", ["rank", "supplier", *amount, "score", "reason", "invoices", "flagged_invoices", "status"], settings | {
        "rank": st.column_config.NumberColumn("Rank", width=60), "supplier": st.column_config.TextColumn("Supplier", width=90),
        "invoices": st.column_config.NumberColumn("Invoices", format="localized", width=75),
        "flagged_invoices": st.column_config.NumberColumn("Flagged by any check", format="localized", width=145),
        "reason": st.column_config.TextColumn("Main reason", width=430), "status": st.column_config.TextColumn("Status", width=105)})

path = common.log_path()
if path.is_file():
    st.download_button("Download the review log", path.read_bytes(), "review_log.csv", "text/csv", icon=":material/download:",
                       on_click="ignore")
