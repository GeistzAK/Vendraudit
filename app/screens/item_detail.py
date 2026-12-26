import pandas as pd
import streamlit as st

import common
from vendraudit import views
from vendraudit.scoring.review_log import DISMISS_REASONS, save_decision

bar = st.columns([3, 3, 1.3, 1.3], vertical_alignment="center")
if bar[0].button("Back to the ranked list", icon=":material/arrow_back:", type="tertiary"):
    common.go_to("Ranked list")
if "item" not in st.session_state:
    common.header("Item detail")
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
    common.open_item(kind, new_id)
    st.rerun()


# The list this item was opened from, or the riskiest items if it was opened another way.
kind, queue = st.session_state.get("queue", (None, []))
if kind != entity or record_id not in queue:
    queue = list(views.within_budget(table, st.session_state.get("budget", run.budget)).index)
place = queue.index(record_id) if record_id in queue else None
if place is not None:
    bar[1].markdown(f":gray[{place + 1:,} of {len(queue):,} in your list]", text_alignment="right")
    if bar[2].button("Previous", icon=":material/chevron_left:", disabled=place == 0, width="stretch"):
        open_item(entity, queue[place - 1])
    if bar[3].button("Next", icon=":material/chevron_right:", icon_position="right", disabled=place == len(queue) - 1, width="stretch"):
        open_item(entity, queue[place + 1])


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
                             "score": st.column_config.NumberColumn("Risk score", format="%.1f"),
                             "reason": st.column_config.TextColumn("Main reason", width="large")})
    if event.selection.rows:
        open_item("invoice", shown["id"].iloc[event.selection.rows[0]])


def list_reasons(reasons):
    st.markdown("\n".join(f"- {common.plain(r)}" for r in reasons))


source = views.source_fields(run, record_id, entity)
word = "Invoice" if entity == "invoice" else "Supplier"
checks = views.check_results(run, record_id, wording) if entity == "invoice" else []
flagged = [c for c in checks if c["flagged"]]
reasons = [r for c in checks for r in c["reasons"]]

with st.container(border=True, key="card_summary"):
    st.title(f"{word} {common.plain(views.short_id(record_id))}", anchor=False)
    st.markdown(f"#### {common.plain(item['reason'])}")
    if entity == "invoice":
        st.markdown(f"{common.tags(item['concerns'])} &nbsp; Flagged by {len(flagged)} of {len(checks)} checks.")
    elif source["blacklisted_flag"] == 1:
        st.markdown(f"{common.tags(['Blacklisted supplier'])} &nbsp; **This supplier is blacklisted in the source data**, so the rule "
                    "checks flag all its invoices.")
    facts = [("Amount" if entity == "invoice" else "Total billed",
              common.money(item["amount" if entity == "invoice" else "total"], item["currency"])),
             ("Risk score (0 to 100)", common.points(item["score"])), ("Rank", f"{item['rank']:,} of {len(table):,}"), ("Status", status)]
    for column, (label, value) in zip(st.columns([1.5, 1, 1.2, 1.1]), facts):
        column.metric(label, value)
common.risk_note()

main, side = st.columns([3, 2], gap="medium")
with main:
    same = invoices[invoices["vendor_id"] == (item["vendor_id"] if entity == "invoice" else record_id)]
    with st.container(border=True, key="card_chart"):
        st.subheader("Compared with this supplier's other invoices" if entity == "invoice" else "This supplier's invoices", anchor=False)
        if entity == "invoice":
            named = [i for i in same.index if i != record_id and views.names(i, reasons)]
            common.amount_chart(same, [record_id], "This invoice", named)
        else:
            common.amount_chart(same, item["top_invoices"], "Its riskiest invoices")

    with st.container(border=True, key="card_why"):
        st.subheader("Why it is on the list", anchor=False)
        if entity == "invoice":
            for check in flagged:
                st.markdown(f"**{check['check']}** :orange-badge[:material/flag: Flagged] Score {common.points(check['score'])}",
                            help=check["help"])
                list_reasons(check["reasons"])
            if not flagged:
                st.write("No single check flagged it. It is on the list because its scores are high when taken together.")
            quiet = [c for c in checks if not c["flagged"]]
            if quiet:
                with st.expander(f"Checks that did not flag it ({len(quiet)})", expanded=not flagged):
                    for check in quiet:
                        st.markdown(f"**{check['check']}** Score {common.points(check['score'])}", help=check["help"])
                        if check["reasons"]:
                            st.caption("Below this check's cut-off. What stood out most:")
                            list_reasons(check["reasons"])
                        else:
                            st.caption("Nothing stood out enough to list.")
        else:
            st.write("Its score is the average of its riskiest invoices:")
            for invoice_id in item["top_invoices"]:
                row = invoices.loc[invoice_id]
                st.markdown(f"- **{common.plain(invoice_id)}**, {common.plain(common.money(row['amount'], row['currency']))}, "
                            f"score {common.points(row['score'])}: {common.plain(row['reason'])}")

    with st.container(border=True, key="card_record"):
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
    with st.container(border=True, key="card_decision"):
        st.subheader("Your decision", anchor=False)
        if st.session_state.get("saved", (None,))[0] == record_id:
            st.success(st.session_state["saved"][1], icon=":material/check_circle:")
            if place is not None:
                later = queue[place + 1:]
                left = views.statuses(log, later)
                left = left[left == views.NOT_REVIEWED]
                if len(left) and st.button(f"Review next {word.lower()}", type="primary", icon=":material/arrow_forward:", width="stretch"):
                    open_item(entity, left.index[0])
        reviewer = st.text_input("Your name", value=st.session_state.get("reviewer", ""), key=f"name_{record_id}")
        decision = st.radio("Decision", ["investigate", "dismiss"], index=None, format_func=str.capitalize, horizontal=True,
                            key=f"decision_{record_id}")
        why = None
        if decision == "dismiss":
            why = st.selectbox("Why dismiss it?", DISMISS_REASONS, index=None, placeholder="Choose a reason",
                               format_func=lambda r: r.replace("_", " ").capitalize(), key=f"why_{record_id}")
        note = st.text_area("Note (optional)", key=f"note_{record_id}")
        if st.button("Save decision", type="secondary" if status != views.NOT_REVIEWED else "primary", width="stretch"):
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
                    st.session_state["saved"] = (record_id, f"Saved as {views.STATUS[decision]}.")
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
