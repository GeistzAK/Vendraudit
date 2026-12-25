"""Leakage check (experiment E2): can simple rules reproduce the labels?

If they can, a model that scores well may only have relearned the rules, so results
on this dataset test the pipeline and not detection ability.
"""

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

# What the tree may use: only the columns the label rules are built on.
TREE_COLUMNS = [
    "split_invoice_flag", "duplicate_invoice_flag", "blacklisted_flag",
    "invoice_amount_zscore", "supplier_risk_score", "submission_hour",
]


def join_records(tables):
    """One row per labelled invoice, with every column the rules need."""
    return (
        tables["invoice"]
        .merge(tables["source_invoice"], on="invoice_id", validate="one_to_one")
        .merge(tables["source_vendor"], on="vendor_id", validate="many_to_one")
        .merge(tables["label"].query("entity_type == 'invoice'"), left_on="invoice_id",
               right_on="record_id", validate="one_to_one")
    )


def rebuild_rules(df, cutoffs):
    """The five label rules, rebuilt from the data's own columns."""
    return pd.DataFrame({
        "SPLIT": (df["supplier_invoice_count_30d"] > cutoffs["split_invoices_30d_above"])
        & (df["amount"] < cutoffs["split_share_of_90d_average_below"] * df["supplier_avg_amount_90d"]),
        "GHOST_SUPPLIER": df["blacklisted_flag"] == 1,
        "INFLATED": df["invoice_amount_zscore"] > cutoffs["amount_zscore_above"],
        "DOC_TAMPER": (df["supplier_risk_score"] > cutoffs["risk_score_above"])
        & (df["submission_hour"] < cutoffs["hour_before"]),
        "DUPLICATE": df.duplicated(["vendor_id", "amount"], keep=False),
    })


def score(name, predicted, truth, differs=None):
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0)
    return {"check": name, "flagged": int(predicted.sum()), "precision": precision, "recall": recall,
            "f1": f1, "differs_from_rationale": differs}


def leakage_check(tables, config):
    """Return (results table, whether the labels leak)."""
    settings = config["leakage"]
    threshold = settings["agreement_threshold"]
    if threshold is None:
        raise ValueError("Set leakage.agreement_threshold in config.yaml before running E2.")
    df = join_records(tables)
    truth = df["is_fraud"]
    rules = rebuild_rules(df, settings["rebuilt_rules"])
    tagged = pd.DataFrame({r: df["source_rationale"].str.contains(f'"{r}"', regex=False) for r in rules})

    rows = [score(f"rule: {r}", rules[r], truth, int((rules[r] != tagged[r]).sum())) for r in rules]
    any_rule, any_tag = rules.any(axis=1), tagged.any(axis=1)
    rows.append(score("any rebuilt rule", any_rule, truth, int((any_rule != any_tag).sum())))

    seed = config["run"]["seed"]
    tree = DecisionTreeClassifier(max_depth=settings["tree_max_depth"], random_state=seed)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows.append(score(f"decision tree, depth {settings['tree_max_depth']}, 5-fold",
                      pd.Series(cross_val_predict(tree, df[TREE_COLUMNS], truth, cv=folds)), truth))
    result = pd.DataFrame(rows)
    result["threshold"] = threshold
    result["reaches_threshold"] = result["f1"] >= threshold
    # The dataset's own tags, for reference: noise in the labels limits what any rule can reach.
    ceiling = score("reference: the dataset's own rule tags", any_tag, truth, 0)
    leaks = bool(result["reaches_threshold"].any())
    result = pd.concat([result, pd.DataFrame([ceiling])], ignore_index=True)
    result["differs_from_rationale"] = result["differs_from_rationale"].astype("Int64")
    return result, leaks
