import streamlit as st

import common

st.title("Vendraudit")
st.markdown("#### Find the invoices and suppliers most worth checking, and see why.")
left, right, _ = st.columns([1, 1, 3])
if left.button("Upload files", type="primary", width="stretch"):
    common.go_to("Upload")
if right.button("See latest results", width="stretch"):
    common.go_to("Ranked list")

st.subheader("How it works", anchor=False)
steps = [("1. Upload", "Add your exported invoice and supplier files, as CSV or Parquet. Each one is checked first."),
         ("2. Run analysis", "Every invoice is checked in up to three ways and given a risk score from 0 to 100."),
         ("3. Review", "Start at the top of the ranked list. Open an item to see why it is there."),
         ("4. Decide", "Mark each item Investigate or Dismiss. People make every decision.")]
for column, (title, text) in zip(st.columns(4), steps):
    with column.container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        st.write(text)

common.risk_note()
st.caption("Everything runs on this computer. Your files are not sent anywhere.")
