import time

import streamlit as st

import common
from vendraudit.analysis import analyse, detectors_for
from vendraudit.views import CHECK_HELP, CHECKS

STEPS = {"prepare": "Preparing the records", "rules": "Running the rule checks", "iforest": "Looking for unusual patterns",
         "boosting": "Learning from known outcomes", "combined": "Combining the scores", "evaluate": "Measuring the results"}

common.header("Run analysis", "Check every invoice and give it a risk score.")
tables = st.session_state.get("uploaded")
if tables is None:
    st.info("Upload your files first. You can also open results that are already finished.")
    left, right, _ = st.columns([1, 1, 3])
    if left.button("Upload files", type="primary", width="stretch"):
        common.go_to("Upload")
    if right.button("See latest results", width="stretch"):
        common.go_to("Ranked list")
    st.stop()

config = common.config()
detectors = detectors_for(tables)
st.write(f"**{len(tables['invoice']):,}** invoices from **{len(tables['vendor']):,}** suppliers.")
with st.container(border=True, key="card_checks"):
    st.subheader("Checks that will run", anchor=False)
    for name, title in CHECKS.items():
        runs = name in detectors
        skipped = "" if runs else " *Skipped: these files have no known outcomes to learn from.*"
        st.markdown(f"{':blue[:material/check_circle:]' if runs else ':gray[:material/do_not_disturb_on:]'} **{title}.** "
                    f"{CHECK_HELP[name]}{skipped}")

budgets = config["evaluation"]["budgets"]
budget = st.radio("How much can you review?", budgets, index=len(budgets) - 1, horizontal=True,
                  format_func=lambda b: f"Top {b:.0%}", help="Sets how long the ranked list is. You can change it later.")

if st.button("Run analysis", type="primary"):
    began, seen = time.perf_counter(), []
    st.caption("Keep this page open until it finishes. 300,000 invoices take a few minutes.")
    with st.status("Starting…", expanded=True) as status:

        def on_step(name):
            seen.append(name)
            status.update(label=f"{STEPS[name]}…", expanded=True)
            st.write(STEPS[name])

        try:
            run_id = analyse(tables, config, common.ROOT, budget, on_step)
        except Exception as error:      # show it plainly; the full details go to the terminal
            status.update(label="The analysis didn't finish", state="error")
            st.error(f"It stopped at “{STEPS[seen[-1]] if seen else 'Starting'}”. Nothing was saved to your results. "
                     "There may be too few invoices or known outcomes to analyse.")
            st.code(f"{type(error).__name__}: {error}", language=None)
            print(f"Analysis failed: {error!r}")
            st.stop()
        status.update(label="Finished", state="complete")
    st.session_state["run_id"] = run_id
    st.session_state["budget"] = budget
    st.session_state.pop("item", None)
    st.session_state["finished"] = (run_id, time.perf_counter() - began)

if "finished" in st.session_state:
    run_id, seconds = st.session_state["finished"]
    st.success(f"Analysis finished in {int(seconds // 60)} min {seconds % 60:.0f} s.")
    if st.button("Open the ranked list", type="primary"):
        st.session_state["run_id"] = run_id
        common.go_to("Ranked list")
