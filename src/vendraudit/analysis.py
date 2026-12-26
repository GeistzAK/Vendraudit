"""Analyse uploaded records: what the app's Run button does.

Each analysis gets its own folder (app.runs in config.yaml) with its tables, scores, evaluation and
run.json. run.json is written last, so an analysis that was stopped half way is never listed.

With labels, all three detectors run, and gradient boosting trains one model with the settings that
an earlier full search chose (app.settings_from). Without labels there is nothing to learn from, so
only the rules and Isolation Forest run.
"""

import copy
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from vendraudit.data.adapters import kaggle_invoice
from vendraudit.data.schema import DataError
from vendraudit.data.splits import make_splits
from vendraudit.detectors import boosting, isolation_forest, rules
from vendraudit.evaluation.experiments import run_evaluation
from vendraudit.scoring import combine

STEPS = {"rules": rules, "iforest": isolation_forest, "boosting": boosting}


def recognise(filename):
    """Which expected file this is, from its name. Copies such as "invoices (1).csv" count."""
    stem = re.sub(r"\s*\(\d+\)$", "", Path(filename).stem).strip().lower()
    return stem if stem in kaggle_invoice.FILES else None


def check_files(files):
    """Check {file name: DataFrame}. Returns (canonical tables or None, {file name: its problems}).

    Problems that don't belong to one file are under "".
    """
    try:
        return kaggle_invoice.to_canonical(files), {}
    except DataError as error:
        problems = {}
        for text in error.problems:
            owner = re.match(r"(\w+)[.:]", text)
            owner = owner[1] if owner and owner[1] in files else ""
            problems.setdefault(owner, []).append(text)
        return None, problems


def detectors_for(tables):
    """The detectors these records allow."""
    labels = tables["label"]["is_fraud"]
    return list(STEPS) if labels.nunique() == 2 else ["rules", "iforest"]


def analyse(tables, config, root, budget, on_step=lambda name: None):
    """Score the records and return the new run ID. `on_step` is called with each step's name."""
    root, config = Path(root), copy.deepcopy(config)
    started = datetime.now()
    run_id = f"run-{started:%Y%m%d-%H%M%S}"
    home = Path(config["app"]["runs"]) / run_id
    detectors = detectors_for(tables)
    tuned = tuned_settings(config, root) if "boosting" in detectors else config["boosting"]
    config["paths"] |= {name: (home / name).as_posix() for name in ["raw", "processed", "scores", "results"]}
    config["placeholders"]["combine"]["detectors"] = detectors

    on_step("prepare")
    if "boosting" in detectors:
        split = make_splits(tables["label"], config["evaluation"]["split"], config["run"]["seed"])
        config["boosting"] = tuned
    else:       # nothing to tune or evaluate, so every invoice helps to set what is normal
        split = pd.DataFrame({"record_id": tables["invoice"]["invoice_id"], "split": "train"})
    kaggle_invoice.save(tables | {"split": split}, root / home / "processed")

    for name in detectors:
        on_step(name)
        STEPS[name].run(run_id, config, root)
    on_step("combined")
    combine.run(run_id, config, root)
    if "boosting" in detectors:
        on_step("evaluate")
        run_evaluation(run_id, config, root, "val")

    record = {"run_id": run_id, "started": started.isoformat(timespec="seconds"),
              "seconds": round((datetime.now() - started).total_seconds()), "budget": budget,
              "invoices": len(tables["invoice"]), "vendors": len(tables["vendor"]), "detectors": detectors}
    (root / home / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return run_id


def tuned_settings(config, root):
    """Boosting settings pinned to the best trial of an earlier full search."""
    source = config["app"]["settings_from"]
    path = Path(root) / config["paths"]["results"] / f"boosting_{source}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    settings = config["boosting"]
    search = {name: [record["best_trial"][name]] * 2 for name in settings["search"]}
    return settings | {"trials": 1, "search": search, "feature_set": record["feature_set"],
                       "explain_share": config["app"]["explain_share"]}
