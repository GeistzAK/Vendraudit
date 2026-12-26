import pandas as pd
import streamlit as st

import common
from vendraudit import views
from vendraudit.scoring.review_log import DISMISS_REASONS, save_decision

st.title("Item detail")
if st.button("Back to the ranked list", icon=":material/arrow_back:"):
    common.go_to("Ranked list")
if "item" not in st.session_state:
    st.info("Choose an invoice or supplier in the ranked list to see it here.")
    st.stop()

runs = {run.run_id: run for run in views.list_runs(common.config(), common.ROOT)}
run = runs.get(st.session_state.get("run_id"))
if run is None:
    st.info("Those results are no longer on this computer. Go back to the ranked list to pick others.")
    st.stop()
entity, record_id = st.session_state["item"]
invoices, vendors = common.tables(run)
table, wording = (invoices if entity == "invoice" else vendors), common.wording(run)
item = table.loc[record_id]
log = views.decisions(common.log_path(), run.run_id, entity)
status = views.statuses(log, [record_id]).iloc[0]


def open_item(kind, new_id):
    st.session_state["item"] = (kind, new_id)
    st.rerun()


def field_table(fields):
    st.dataframe(pd.DataFrame({"Field": list(fields), "Value": [str(v) for v in fields.values()]}), hide_index=True, width="stretch")


def show(value, form="{}"):
    return "Not recorded" if pd.isna(value) else form.format(value)


def invoice_table(df, key):
    """Invoices from this supplier. Choosing a row opens it."""
    shown = df.assign(score=df["score"] * 100).reset_index()
    event = st.dataframe(shown, column_order=["id", "date", "amount", "currency", "score", "reason"], hide_index=True, width="stretch",
                         on_select="rerun", selection_mode="single-row", key=f"{key}_{record_id}", column_config={
                             "id": "Invoice", "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                             "amount": st.column_config.NumberColumn("Amount", format="%,.2f"), "currency": "Currency",
                             "score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.1f"),
                             "reason": st.column_config.TextColumn("Main reason", width="large")})
    if event.selection.rows:
        open_item("invoice", shown["id"].iloc[event.selection.rows[0]])


st.header(f"{'Invoice' if entity == 'invoice' else 'Supplier'} {common.plain(views.short_id(record_id))}", anchor=False)
facts = [("Risk score (0 to 100)", common.points(item["score"])), ("Rank", f"{item['rank']:,} of {len(table):,}"),
         ("Amount" if entity == "invoice" else "Total billed",
          common.money(item["amount" if entity == "invoice" else "total"], item["currency"])), ("Status", status)]
for column, (label, value) in zip(st.columns([1, 1.1, 1.6, 1.2]), facts):
    column.metric(label, value)
common.risk_note()

source = views.source_fields(run, record_id, entity)
main, side = st.columns([3, 2], gap="large")
with main:
    st.subheader("Why it is on the list", anchor=False)
    if entity == "invoice":
        checks = views.check_results(run, record_id, wording)
        reasons = [r for c in checks for r in c["reasons"]]
        for check in checks:
            with st.container(border=True):
                mark = ":orange-badge[Flagged]" if check["flagged"] else ":gray-badge[Not flagged]"
                st.markdown(f"**{check['check']}** {mark} Score {common.points(check['score'])}", help=check["help"])
                if check["flagged"]:
                    st.markdown("\n".join(f"- {common.plain(r)}" for r in check["reasons"]))
                elif check["reasons"]:
                    st.caption("Below this check's cut-off. What stood out most:")
                    st.markdown("\n".join(f"- {common.plain(r)}" for r in check["reasons"]))
                else:
                    st.caption("Nothing stood out enough to list.")
    else:
        if source["blacklisted_flag"] == 1:
            st.markdown("**This supplier is blacklisted in the source data**, so the rule checks flag all its invoices.")
        st.write("Its score is the average of its riskiest invoices:")
        for invoice_id in item["top_invoices"]:
            row = invoices.loc[invoice_id]
            st.markdown(f"- **{common.plain(invoice_id)}**, {common.plain(common.money(row['amount'], row['currency']))}, "
                        f"score {common.points(row['score'])}: {common.plain(row['reason'])}")

    st.subheader("Record", anchor=False)
    if entity == "invoice":
        hour = source.get("submission_hour")
        field_table({"Invoice": record_id, "Supplier": item["vendor_id"], "Date": f"{item['date']:%Y-%m-%d}",
                     "Amount": common.money(item["amount"], item["currency"]), "Department": show(item["department"]),
                     "Type": show(source.get("invoice_type")), "Payment terms": show(source.get("payment_terms")),
                     "Submitted": "Not recorded" if pd.isna(hour) else f"In the hour from {int(hour):02d}:00"})
        if st.button("Open this supplier"):
            open_item("vendor", item["vendor_id"])
    else:
        blacklisted = source["blacklisted_flag"]
        field_table({"Supplier": record_id, "Country": show(source["supplier_country"]),
                     "Registered for": show(source["supplier_age_days"], "{:,.0f} days"),
                     "Blacklisted in the source data": "Not recorded" if pd.isna(blacklisted) else ("Yes" if blacklisted == 1 else "No"),
                     "Invoices": f"{item['invoices']:,.0f}", "Invoices flagged by any check": f"{item['flagged_invoices']:,.0f}"})

with side:
    st.subheader("Your decision", anchor=False)
    if message := st.session_state.pop("saved", None):
        st.success(message)
    with st.container(border=True):
        reviewer = st.text_input("Your name", value=st.session_state.get("reviewer", ""), key=f"name_{record_id}")
        decision = st.radio("Decision", ["investigate", "dismiss"], index=None, format_func=str.capitalize, horizontal=True,
                            key=f"decision_{record_id}")
        why = None
        if decision == "dismiss":
            why = st.selectbox("Why dismiss it?", DISMISS_REASONS, index=None, placeholder="Choose a reason",
                               format_func=lambda r: r.replace("_", " ").capitalize(), key=f"why_{record_id}")
        note = st.text_area("Note (optional)", key=f"note_{record_id}")
        if st.button("Save decision", type="primary"):
            missing = [text for text, absent in [("your name", not reviewer.strip()), ("a decision", decision is None),
                                                 ("a reason for dismissing", decision == "dismiss" and why is None)] if absent]
            if missing:
                st.error(f"Add {' and '.join(missing)}.")
            else:
                try:
                    save_decision(common.log_path(), record_id=record_id, entity_type=entity, decision=decision,
                                  reviewer=reviewer.strip(), score=item["score"], top_reason=item["reason"], run_id=run.run_id,
                                  dismiss_reason=why, note=note.strip())
                except PermissionError:
                    st.error("The review log is open in another program, such as Excel. Close it, then save again.")
                except ValueError as error:
                    st.error(common.plain(error))
                else:
                    st.session_state["reviewer"] = reviewer.strip()
                    st.session_state["saved"] = f"Saved as {views.STATUS[decision]}."
                    st.rerun()
    past = log[log["record_id"] == record_id].iloc[::-1]
    if len(past):
        st.markdown("**Earlier decisions**")
        for row in past.itertuples():
            why = f" ({row.dismiss_reason.replace('_', ' ')})" if row.dismiss_reason else ""
            when = row.timestamp.to_pydatetime().astimezone()
            st.markdown(f"**{views.STATUS[row.decision]}**{why} by {common.plain(row.reviewer)}, {when:%d %b %Y %H:%M}")
            if row.note:
                st.caption(common.plain(row.note))

if entity == "invoice":
    st.subheader("Other invoices from this supplier", anchor=False)
    others = views.related(invoices, record_id, reasons)
    if others.empty:
        st.write("There are no others.")
    else:
        st.caption("Any invoice named in a reason comes first, then the closest by date. Tick the box beside one to open it.")
        invoice_table(others, "related")
else:
    st.subheader("This supplier's riskiest invoices", anchor=False)
    st.caption("Up to 50, riskiest first. Tick the box beside one to open it.")
    invoice_table(invoices[invoices["vendor_id"] == record_id].head(50), "supplier")
