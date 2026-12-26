import json

import pandas as pd
import streamlit as st

import common
from vendraudit.evaluation.experiments import NAMES

METRICS = {"pr_auc": "PR-AUC", "precision_at_k": "Precision", "recall_at_k": "Recall"}

st.title("Evaluation")
st.caption("For the project team. This screen uses technical terms.")
run = common.choose_run("Run")
st.warning("**The labels leak, so these results test the pipeline, not detection ability.** Simple rules reproduce this "
           "dataset's labels almost completely (see the leakage check below).")

files = sorted(run.evaluation.glob(f"metrics_{run.run_id}_*.csv"))
if not files:
    st.info("This run has no evaluation, because its files have no labels." if run.run_id.startswith("run-") else
            f"This run hasn't been evaluated here. Run: python -m vendraudit.pipeline --run-id {run.run_id}")
for file in files:
    split = file.stem.removeprefix(f"metrics_{run.run_id}_")
    st.subheader({"val": "Validation set", "test": "Test set"}.get(split, split), anchor=False)
    metrics = pd.read_csv(file)
    metrics["Measure"] = [METRICS[m] if pd.isna(b) else f"{METRICS[m]}, top {b:.0%}" for m, b in zip(metrics["metric"], metrics["budget"])]
    table = metrics.pivot(index="Measure", columns="detector", values="value")
    table = table[[d for d in NAMES if d in table]].rename(columns=NAMES)
    table = table.join(metrics.drop_duplicates("Measure").set_index("Measure")[["random", "perfect"]].rename(
        columns={"random": "Random ranking", "perfect": "Perfect ranking"}))
    st.table(table.loc[metrics["Measure"].drop_duplicates()].style.format("{:.3f}"))
    chart = file.with_name(file.name.replace("metrics_", "pr_curves_")).with_suffix(".png")
    if chart.is_file():
        st.image(str(chart), width=800)

st.subheader("Leakage check (E2)", anchor=False)
config = common.config()
leakage = common.ROOT / config["paths"]["results"] / "leakage_check.csv"
if leakage.is_file():
    st.write(f"Agreed threshold: F1 of {config['leakage']['agreement_threshold']} or more counts as reproducing the labels.")
    st.dataframe(pd.read_csv(leakage), hide_index=True, width="stretch")
    st.caption("Run on the project's Kaggle dataset, not on uploaded files.")
else:
    st.info("The leakage check hasn't been run. Run: python scripts/run_leakage_check.py")

st.subheader("Run details", anchor=False)
records = sorted(run.evaluation.glob(f"run_{run.run_id}_*.json"))
for file in records:
    info = json.loads(file.read_text(encoding="utf-8"))
    code, data = info.get("git") or {}, info.get("dataset") or {}
    st.write(f"Run {run.run_id} · seed {info['seed']} · {info['records']:,} invoices evaluated · "
             f"dataset {data.get('version', 'uploaded files')} · code {str(code.get('commit', 'unknown'))[:7]}"
             f"{' with uncommitted changes' if code.get('uncommitted_changes') else ''}")
    with st.expander("All settings"):
        st.json(info["config"], expanded=1)
