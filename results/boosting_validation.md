# Gradient boosting: validation results

**Labels leak (E2); these results test the pipeline, not detection ability.**

Run on 2026-12-25 on dataset v1: 180,000 training and 60,000 validation invoices, 22.14% labelled as fraud. The test set has not been evaluated.

| Measure | `c1-all` (25 features) | `c1-norule` (14 features) | Random ranking | Perfect ranking |
| --- | --- | --- | --- | --- |
| PR-AUC | 0.942 | 0.913 | 0.221 | 1.000 |
| Precision in the top 1% (600 invoices) | 0.982 | 0.982 | 0.221 | 1.000 |
| Recall in the top 1% (600 invoices) | 0.044 | 0.044 | 0.010 | 0.045 |
| Precision in the top 2% (1,200 invoices) | 0.983 | 0.983 | 0.221 | 1.000 |
| Recall in the top 2% (1,200 invoices) | 0.089 | 0.089 | 0.020 | 0.090 |
| Precision in the top 5% (3,000 invoices) | 0.984 | 0.981 | 0.221 | 1.000 |
| Recall in the top 5% (3,000 invoices) | 0.222 | 0.222 | 0.050 | 0.226 |

Recall in the top 5% can't pass 0.226, because 22.14% of invoices are labelled as fraud.

## Chosen models

| | `c1-all` | `c1-norule` |
| --- | --- | --- |
| Trees | 103 | 999 |
| Depth | 2 | 6 |
| Learning rate | 0.170 | 0.095 |
| Cut-off (top 5% of validation) | 0.9933 | 0.9955 |
| PR-AUC across the 50 trials | 0.939 to 0.942 | 0.824 to 0.913 |

Every setting and trial is in `boosting_c1-all.json` and `boosting_c1-norule.json`.

## How to read this

- **High scores are expected.** The labels come from five rules over these columns, and the model relearns them. `c1-norule` still scores high because the rules can be rebuilt from supplier, date and amount.
- **Precision near 0.98 fits the label noise.** About 2% of labels were changed after the rules ran, so relearning the rules would give about 0.98.
- **The numbers are slightly optimistic,** because the same validation set chose the model.
- **`c1-norule` had not finished improving.** All 50 trials used at least 963 of the 1,000 trees allowed.
