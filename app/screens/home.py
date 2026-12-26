import streamlit as st

import common
from vendraudit import views

STEPS = [("1. Upload", "Add your exported invoice and supplier files, as CSV or Parquet. Each one is checked first."),
         ("2. Run analysis", "Every invoice is checked in up to three ways and given a risk score from 0 to 100."),
         ("3. Review", "Start at the top of the ranked list. Open an item to see why it is there."),
         ("4. Decide", "Mark each item Investigate or Dismiss. People make every decision.")]


def how_it_works():
    for i, (column, (title, text)) in enumerate(zip(st.columns(4), STEPS)):
        with column.container(border=True, height="stretch", key=f"card_step_{i}"):
            st.markdown(f"**{title}**")
            st.write(text)


common.header("Vendraudit", "Find the invoices and suppliers most worth checking, and see why.")
if not views.list_runs(common.config(), common.ROOT):
    st.write("There are no results yet. Upload your files and run the analysis to start.")
    if st.button("Upload files", type="primary", icon=":material/upload_file:"):
        common.go_to("Upload")
    how_it_works()
    common.risk_note()
    st.caption("Everything runs on this computer. Your files are not sent anywhere.")
    st.stop()

pick, start, new = st.columns([3, 1.3, 1.1], vertical_alignment="bottom")
with pick:
    run = common.choose_run()
invoices, vendors = common.tables(run)
budget = st.session_state.get("budget", run.budget)
df = views.within_budget(invoices, budget)
df = df.assign(status=views.statuses(views.decisions(common.log_path(), run.run_id, "invoice"), df.index))
if start.button("Start reviewing", type="primary", width="stretch"):
    common.go_to("Ranked list")
if new.button("Upload files", width="stretch"):
    common.go_to("Upload")

reviewed = int((df["status"] != views.NOT_REVIEWED).sum())
investigate = int((df["status"] == views.STATUS["investigate"]).sum())
facts = [("Invoices to review", f"{len(df):,}", f"The riskiest {budget:.0%} of {len(invoices):,} invoices checked"),
         ("Value of those invoices", common.short_money(df), "What they add up to. This is not a loss figure."),
         ("Suppliers involved", f"{df['vendor_id'].nunique():,}", f"Of {len(vendors):,} suppliers checked"),
         ("Reviewed so far", f"{reviewed:,}", f"{investigate:,} to investigate, {reviewed - investigate:,} dismissed")]
for i, (column, (label, value, text)) in enumerate(zip(st.columns([1, 1.25, 1, 1]), facts)):
    with column.container(border=True, height="stretch", key=f"card_fact_{i}", gap="xsmall"):
        st.metric(label, value)
        st.caption(text)
common.risk_note()

left, right = st.columns([2, 3])
with left.container(border=True, height="stretch", key="card_concerns"):
    st.subheader("Why invoices are on the list", anchor=False)
    common.concern_chart(df)
    st.caption("An invoice can raise more than one concern.")
with right.container(border=True, height="stretch", key="card_next"):
    st.subheader("Next to review", anchor=False)
    waiting = df[df["status"] == views.NOT_REVIEWED].head(5).reset_index()
    if waiting.empty:
        st.write("Every invoice on this list has been reviewed.")
    else:
        amount, settings = common.amount_columns(waiting, "Amount")
        event = st.dataframe(waiting, column_order=["rank", "id", *amount, "reason"], hide_index=True, width="stretch",
                             on_select="rerun", selection_mode="single-row", key="home_next", column_config=settings | {
                                 "rank": st.column_config.NumberColumn("Rank", width=50), "id": "Invoice",
                                 "reason": st.column_config.TextColumn("Main reason", width="large")})
        st.caption("Tick the box beside an invoice to open it.")
        if event.selection.rows:
            common.open_item("invoice", waiting["id"].iloc[event.selection.rows[0]], df.index)
            common.go_to("Item detail")

with st.expander("How it works"):
    how_it_works()
st.caption("Everything runs on this computer. Your files are not sent anywhere.")
