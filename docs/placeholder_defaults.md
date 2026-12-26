# Settings for Reeva's and Aditya's Capstone 1 parts

These are the settings used in the Capstone 1 prototype for the rules and Isolation Forest (Reeva) and the combined score, reasons and review log (Aditya). Reeva and Aditya own and present these parts; Himanshu wrote the code with Claude Code. The reason for each setting is below, for briefing and for questions in the viva. The settings are under `placeholders:` in `config.yaml`; the older `rules:` and `scoring:` keys are unused.

None of these come from the cut-offs that made the Kaggle labels (`leakage.rebuilt_rules`). "Choice" marks a detail the proposal didn't cover, decided while building.

## Rules (Reeva): `detectors/rules.py`

| Setting | Default | Reason |
| --- | --- | --- |
| `duplicate_window_days` | 30 | Covers an invoice sent again in the next monthly cycle |
| `near_duplicate_window_days` | 7 | Close amounts often happen by chance, so the window is shorter |
| `near_duplicate_tolerance` | 0.01 | Allows small edits or rounding: 1% of the earlier amount |
| `approval_limit` | 10000 | A round working figure in rand. The data has no approval limit |
| `split_window_days` | 7 | Split invoices tend to arrive close together |
| `split_min_invoices` | 2 | The fewest that can be a split |
| `split_lower_share` | 0.8 | "Just under" the limit means R8,000 up to R10,000 |
| `high_amount_modified_zscore` | 3.5 | The usual cut-off for this measure (Iglewicz and Hoaglin, 1993) |
| `high_amount_min_earlier` | 5 | Same minimum as the record features |

Choices:

- **Four rules, equal weight.** Near-duplicates are part of the duplicate rule. The approval limit is a setting for the split rule, not a rule of its own. Any rule that fires flags the invoice.
- **Only the later invoice is flagged** for a duplicate or split, because the earlier one looked normal when it arrived. Invoices on the same day are all flagged, because dates have no time.
- **Exactly R10,000 is not a split,** so "just under the limit" is always true.
- **The usual amount** is the median of the supplier's earlier invoices from the training set only. If those invoices have no spread, the rule stays quiet.
- **The blacklist** is the Kaggle `blacklisted_flag`, which is also one of the label rules. The rule therefore leaks in both runs, `c1-norule` included.

Not supported by this data, so left out:

- **Bank account match:** there are no bank accounts and no employees.
- **Purchase order mismatch:** there are no purchase orders.

## Isolation Forest (Reeva): `detectors/isolation_forest.py`

| Setting | Default | Reason |
| --- | --- | --- |
| `feature_set` | no_rule_columns | Keeps the ready-made label rule columns out |
| `n_estimators` | 200 | Same as the existing `isolation_forest.n_estimators` |
| `max_samples` | 256 | The size used in the original method (Liu et al., 2008) |
| `flag_share` | 0.05 | The largest review budget |
| `reasons_per_invoice` | 2 | Short enough to read at a glance |

Choices:

- **The score range, cut-off and values that fill gaps** come from train. Gaps are filled with the training median.
- **Reasons show what is unusual, not what the forest used.** They are the features furthest from the training average, measured in standard deviations.
- **A missing value is never a reason.**

## Combined score (Aditya): `scoring/combine.py`

| Setting | Default | Reason |
| --- | --- | --- |
| `detectors` | rules, iforest, boosting | Everything built so far, with equal weight |
| `vendor_top_invoices` | 3 | One odd invoice alone doesn't put a supplier at the top |
| `flag_share` | 0.05 | The largest review budget |

Choices:

- **Rank-normalised** means the share of training invoices that score lower, with ties counted as half.
- **The invoice cut-off** is the top 5% of train.
- **The 5% minimum for reasons** (`reasons.min_share`) is applied to how far each detector ranks the invoice above the middle. Detectors at or below the middle did not raise the score, so they give no reason.
- **One reason per detector,** its strongest. If two differ only in their numbers, the second is replaced by that detector's next reason.
- **Supplier flags** are the top 5% of all suppliers by score. This one cut-off is not from train, because every supplier appears in all three sets. No labels are involved.
- **Supplier reasons** name its highest-scoring invoices.

## Reason wording (Aditya): `scoring/reasons.py`

- Your templates are used word for word. "Amount is X times this supplier's usual invoice" had nothing to check, so the amounts follow in brackets. The blacklist reason names the supplier instead ("Supplier <ID> is on the blacklist"), since the supplier ID is what a reviewer checks against the blacklist.
- Any other reason without an invoice ID, an amount or a number of days gets the invoice amount in brackets.
- "Usual invoice" is the median in the rules and the mean in gradient boosting, so the two can differ slightly.

## Review log (Aditya): `scoring/review_log.py`

- `save_decision()` only adds rows. The last row for a record is its current decision.
- A dismiss reason is refused when the decision is "investigate".
- The file is a CSV at `paths.review_log`, which Git ignores.
