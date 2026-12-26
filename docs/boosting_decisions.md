# Record features and gradient boosting: decisions

Labels leak (E2); these results test the pipeline, not detection ability.

Choices the project brief doesn't settle, or that a reviewer may question. Newest stage last.

## Stage 1: config and record features (2026-12-25)

### Agreed with Himanshu

- **`avg_invoice_amount` is in neither feature set.** It is one average per supplier, attached to every invoice. Its correlation with the supplier's average over all of 2023 is 0.996, so it appears to include later invoices. It is not in `LABEL_RULE_COLUMNS`, so `no_rule_columns` would have kept it.
- **`AI_USE.md` stays local,** because `.gitignore` excludes it.

### The leakage remains in both sets

`no_rule_columns` removes the columns, not the leakage. SPLIT, INFLATED and DUPLICATE can be rebuilt from supplier, date and amount (`results/leakage_check.md`). Our own `invoices_previous_30d` and `amount_ratio_history` are close to the two inputs of the SPLIT rule, the most common one.

### What each set contains

- `no_rule_columns` (15 features since 2026-12-25, below) has our own features plus the supplier's age and country. The supplier's risk score, the blacklist mark and submission hour are label rule columns, so they are out.
- `all` (26 features) adds those three and Kaggle's ready-made columns.
- The two image columns are Kaggle-provided, so they are only in `all`. They are empty for 85% of invoices.
- Left out of both: Kaggle's own `split`, which is not a property of the invoice, and `currency`, which is always ZAR.

### Some Kaggle columns in `all` use later invoices

The rule about earlier invoices holds for the features we compute, but not for all of Kaggle's:

- `invoice_amount_zscore` uses the average and spread of all 300,000 invoices.
- `duplicate_invoice_flag` marks both invoices of a pair, including the first one, before its repeat arrives.
- `supplier_invoice_count_30d` and `supplier_avg_amount_90d` match a window that includes the invoice itself for about 82% of invoices. The rest were not explained.

They are kept because `all` is defined as including them. None of them are in `no_rule_columns`.

### How history is counted

- **Earlier means an earlier date.** Invoices from the same day are left out, because dates have no time. The previous 7 days are the 7 days before the invoice's date.
- **History crosses our train, validation and test sets.** The split is random, so an invoice's history can include amounts and dates from any set. Labels are never used.
- **Too little history gives an empty value,** which XGBoost accepts. The z-score and ratio against the supplier's history need 5 earlier invoices (`min_earlier_invoices`, agreed with Himanshu on 2026-12-25). With only 2, the z-score reached 1,855.
- **History starts on 2023-01-01,** so counts are low for early invoices.

### Encodings and settings

- **Country** is the share of suppliers from the same country. There are 126 countries, and numbering them would give a meaningless order. Countries with equal shares look the same to the model.
- **Supplier age** is used as given. The data doesn't say what date it was measured on.
- **Payment terms** are the number of days (NET30 is 30). Invoice type is 1 for services, 0 for goods. An unknown value stops the build.
- **Round amount** is one flag for multiples of 100, which also covers 1,000. Only 32 of 300,000 invoices are round, so expect it to add nothing here.
- **Windows and the round multiple** are in `config.yaml` under `boosting.features`.
- **The unused `lightgbm` line** was removed from `requirements.txt`, since the library is now chosen.

## Stage 2: gradient boosting (2026-12-25)

### Training

- **`scale_pos_weight` raises the scores.** It makes fraud count more in training, so a score of 0.9 doesn't mean a 90% chance of a fraud label. Use the scores to rank invoices.
- **The same validation set does four jobs:** early stopping, choosing the trial, setting the cut-off and reporting. Validation results are therefore slightly optimistic.
- **The best trial's own model is kept.** It is not retrained on train plus validation.
- **`min_child_weight` is drawn as a decimal,** evenly between 1 and 10. Depth is a whole number.
- **The thread count is fixed** (`boosting.threads`), because it can change the last digits of a score.
- **Test invoices get a score,** because the app needs one for every invoice. Their labels are never read, and a test checks this.

### Flags and reasons

- **The cut-off** is the score of the last invoice inside the top 5% of validation. Ties at the cut-off are all flagged.
- **Only details that raised the score become reasons.** An invoice that isn't flagged may have fewer than 3, or none.
- **The amount and its log count as one reason,** because they say the same thing.
- **A "no" or a missing value can be a reason,** such as "Source data does not mark this invoice as split". It means the model scored the invoice higher because of it.
- **If a flagged invoice had no detail that raised its score,** it would get a general sentence instead, because the score format needs one reason.

### Results files

- `results/boosting_<run_id>.json` holds the settings, all trials and the cut-off, with the leakage line.
- The files from `scripts/evaluate_run.py` don't have the leakage line, and adding it would mean changing shared code. They stay out of Git; the same numbers are in `results/boosting_validation.md`, which has it.
- **`run_c1-norule_val.json` from `scripts/evaluate_run.py` shows `feature_set: all`,** because that script copies `config.yaml` as it stands. `boosting_c1-norule.json` has the right one.

### Weak second and third reasons

For flagged invoices, the median share of the total upward push is:

| Reason | `c1-all` | `c1-norule` |
| --- | --- | --- |
| First | 96% | 91% |
| Second | 2% | 5% |
| Third | 0.5% | 2% |

The later reasons were often details that barely mattered, such as the supplier's country. Agreed with Himanshu on 2026-12-25: show only reasons with at least 5% of what raised the score (`reasons.min_share`), up to 3. A flagged invoice always keeps its strongest one.

## Stage 3: teammates' parts and pipeline (2026-12-25)

The teammates' defaults are in `docs/placeholder_defaults.md`. These choices are about the pipeline and boosting.

- **Every reason now has a fact to check.** Amounts are in rand, and a reason without an amount, invoice ID or number of days gets the invoice amount in brackets.
- **"Fit on train only" covers the new parts:** the rules' medians, and the Isolation Forest and combined ranges and cut-offs. Two approved earlier choices stay as they were: record features use a supplier's earlier invoices from any set, and the boosting cut-off comes from validation.
- **The feature set comes from the run ID** (`boosting.runs`).
- **The evaluation module's own files go to `outputs/evaluation/`,** which Git ignores, because they don't carry the leakage line. The same metrics, with the line, are in `results/validation_<run_id>.md`. The run file there now has the right feature set, which replaces the Stage 2 note above.
- **Rules and Isolation Forest are the same in both runs,** because they don't use the boosting feature set.
- **The pipeline can't evaluate the test set.** It always uses validation.

## After the brief check (2026-12-25)

Checked against the team brief's notes on gradient boosting.

- **New feature: `share_of_approval_limit`,** the invoice amount divided by the approval limit (R 10,000, `boosting.features.approval_limit`). The brief lists "distance below the approval limit" as an example feature. A value just under 1 means "just under the limit", which is what splitting to avoid approval looks like. It is in both feature sets, because it uses only the amount and a fixed setting, not a label rule column. A test checks that it uses the same limit as the rules (`placeholders.rules.approval_limit`).
- **`no_rule_columns` is now the default and the main result.** The brief says to use rule outputs as features only if the leakage check allows it, and E2 found leakage. So `c1-norule` is the main run. `c1-all` stays, to show how much the label-rule columns raise the scores.
- **Both runs were redone** with the new feature, so every file in `results/` matches this code.

