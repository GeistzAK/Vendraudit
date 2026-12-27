import streamlit as st

import common
from vendraudit.analysis import check_files, detectors_for, recognise
from vendraudit.data.adapters.kaggle_invoice import FILES, REQUIRED_FILES, read_file
from vendraudit.data.schema import DataError

USES = {"invoices": "One row per invoice", "suppliers": "One row per supplier",
        "labels": "Known outcomes. Needed for the learned-pattern check and the Evaluation screen",
        "behavioural_features": "Ready-made columns. Kept, but not used in the scores",
        "images_metadata": "Invoice image details. Kept, but not used in the scores",
        "splits": "The dataset's own split. Not used in the scores"}

common.header("Upload files", "Add the **invoices** and **suppliers** files. The others are optional. Files stay on this computer.")

with st.expander("Expected files and columns"):
    st.dataframe([{"File name": name, "Needed": "Yes" if name in REQUIRED_FILES else "Optional", "What it holds": USES[name],
                   "Columns": ", ".join(columns)} for name, columns in FILES.items()], hide_index=True, width="stretch",
                 row_height=52, column_config={"Columns": st.column_config.TextColumn(width="large")})
    st.caption("Name each file as shown, ending in .csv or .parquet. Dates must be written as YYYY-MM-DD.")


SKIPPED = f"Skipped: Vendraudit doesn't use this file. It uses: {', '.join(FILES)}."


def check(uploads):
    """(one row per file for the table, problems not tied to a file, canonical tables or None)."""
    files, results = {}, []
    for upload in uploads:
        name = recognise(upload.name)
        row = {"File": upload.name, "Rows": None, "Result": ""}
        results.append((name, row))
        if name is None:
            # Files Vendraudit doesn't use, such as the Kaggle departments table, are skipped, not refused.
            row["Result"] = SKIPPED
        elif name in files:
            row["Result"] = f"There is already a file for {name}. Remove one of them."
        else:
            try:
                files[name] = read_file(upload, upload.name)
                row["Rows"] = len(files[name])
            except DataError as error:
                row["Result"] = " ".join(error.problems)
    unusable = any(row["Result"] and row["Result"] != SKIPPED for _, row in results)
    tables, problems = check_files(files)
    if tables is not None and tables["invoice"].empty:
        tables, problems = None, {"invoices": ["The file has no invoices in it."]}
    for name, row in results:
        row["Result"] = row["Result"] or " ".join(problems.get(name, [])) or "OK"
    return [row for _, row in results], problems.get("", []), None if unusable else tables


uploads = st.file_uploader("Choose files", type=["csv", "parquet"], accept_multiple_files=True)
if uploads:
    # Checked once for each set of files, not again on every click.
    chosen = [upload.file_id for upload in uploads]
    if st.session_state.get("checked", {}).get("chosen") != chosen:
        with st.spinner("Checking the files…"):
            rows, problems, tables = check(uploads)
        st.session_state["checked"] = {"chosen": chosen, "rows": rows, "problems": problems, "tables": tables}
    rows, problems, tables = (st.session_state["checked"][k] for k in ["rows", "problems", "tables"])
    st.dataframe([{"Check": "Ready" if row["Result"] == "OK" else "Skipped" if row["Result"] == SKIPPED else "Problem", **row} for row in rows], hide_index=True, width="stretch",
                 column_config={"Check": st.column_config.TextColumn(width=70), "Rows": st.column_config.NumberColumn(format="localized"),
                                "Result": st.column_config.TextColumn(width="large")})
    for row in rows:      # in full, because a long message is cut off in the table
        if row["Result"] != "OK":
            st.error(f"**{common.plain(row['File'])}:** {common.plain(row['Result'])}")
    for text in problems:
        st.error(common.plain(text))

    if tables is None:
        st.session_state.pop("uploaded", None)
        st.write("Add or fix the files listed above to continue.")
    else:
        st.session_state["uploaded"] = tables
        st.success(f"Ready: {len(tables['invoice']):,} invoices from {len(tables['vendor']):,} suppliers.")
        if "boosting" not in detectors_for(tables):
            st.warning("There are no known outcomes in these files, so the learned-pattern check will be skipped. "
                       "The rule and unusual-pattern checks still run.")
        if st.button("Continue to Run analysis", type="primary"):
            common.go_to("Run analysis")
elif "uploaded" in st.session_state:
    st.success(f"{len(st.session_state['uploaded']['invoice']):,} invoices are already uploaded and ready.")
    if st.button("Continue to Run analysis", type="primary"):
        common.go_to("Run analysis")
