# Leakage check (E2): result

Run on 2026-12-25 on dataset v1, all 300,000 invoices. Numbers: `leakage_check.csv`.

**Result: the labels leak.** Five simple rules reproduce the labels with F1 0.954, above the agreed threshold of 0.91. A decision tree limited to depth 3 reaches 0.939. Capstone 1 results on this dataset are therefore a test of the pipeline, not of detection ability.

## The rules behind the labels

Each rebuilt rule matches the dataset's own rationale on every invoice.

| Rule | How the dataset assigns it |
| --- | --- |
| SPLIT | More than 3 invoices from the supplier in 30 days, and the amount is below 45% of its 90-day average |
| GHOST_SUPPLIER | The supplier is marked as blacklisted |
| INFLATED | The amount is more than 3 standard deviations above the average of all invoices |
| DOC_TAMPER | Supplier risk score above 0.6 and submitted before 06:00. The invoice image plays no part |
| DUPLICATE | Same supplier and same amount as another invoice |

After the rules ran, the fraud label was changed on exactly 6,000 invoices (2%), which looks like added noise. That is why even the dataset's own rule tags reach only 0.954.

## What this means

- High scores from any detector here are expected and say little about real fraud.
- Removing the ready-made flag columns does not fix it. SPLIT, INFLATED and DUPLICATE can be worked out again from supplier, date and amount.
- Labels set by origin, as planned for the Capstone 2 generator, avoid this problem.

## Limits

- The threshold was agreed before this check ran, but after the label counts had been seen. It is 95% of the 0.954 that the dataset's own tags reach.
- The rule cut-offs were worked out from the same data they are scored on. The tree was scored with 5-fold cross-validation.
