# Gradient boosting: validation results

**Labels leak (E2); these results test the pipeline, not detection ability.**

Run on 2026-12-27 on dataset v1: 180,000 training and 60,000 validation invoices, 22.14% labelled as fraud. The test set has not been evaluated.

| Measure | `c1-norule`, main result (15 features) | `c1-all`, leakage demonstration (26 features) | Random ranking | Perfect ranking |
| --- | --- | --- | --- | --- |
| PR-AUC | 0.913 | 0.942 | 0.221 | 1.000 |
| Precision in the top 1% (600 invoices) | 0.982 | 0.980 | 0.221 | 1.000 |
| Recall in the top 1% (600 invoices) | 0.044 | 0.044 | 0.010 | 0.045 |
| Precision in the top 2% (1,200 invoices) | 0.983 | 0.983 | 0.221 | 1.000 |
| Recall in the top 2% (1,200 invoices) | 0.089 | 0.089 | 0.020 | 0.090 |
| Precision in the top 5% (3,000 invoices) | 0.980 | 0.982 | 0.221 | 1.000 |
| Recall in the top 5% (3,000 invoices) | 0.221 | 0.222 | 0.050 | 0.226 |

Recall in the top 5% can't pass 0.226, because 22.14% of invoices are labelled as fraud.

## Chosen models

| | `c1-norule` (main) | `c1-all` |
| --- | --- | --- |
| Trees | 1,000 | 104 |
| Depth | 6 | 6 |
| Learning rate | 0.095 | 0.209 |
| Cut-off (top 5% of validation) | 0.9955 | 0.9958 |
| PR-AUC across the 50 trials | 0.824 to 0.913 | 0.940 to 0.942 |

Every setting and trial is in `boosting_c1-all.json` and `boosting_c1-norule.json`.

## How to read this

- **`c1-norule` is the main result.** The brief allows rule outputs as features only if the leakage check passes, and it didn't. `c1-all` shows how much the label-rule columns add.
- **Both runs include `share_of_approval_limit`** (amount ÷ the R 10,000 approval limit), added on 2026-12-25 after a check against the brief.
- **High scores are expected.** The labels come from five rules over these columns, and the model relearns them. `c1-norule` still scores high because the rules can be rebuilt from supplier, date and amount.
- **Precision near 0.98 fits the label noise.** About 2% of labels were changed after the rules ran, so relearning the rules would give about 0.98.
- **The numbers are slightly optimistic,** because the same validation set chose the model.
- **`c1-norule` had not finished improving.** The chosen model used all 1,000 trees allowed, and every trial used at least 706.
