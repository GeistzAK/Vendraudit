# Validation results: c1-norule

**Labels leak (E2); these results test the pipeline, not detection ability.**

Gradient boosting used the `no_rule_columns` features. Rules and Isolation Forest don't depend on that choice. Rules, Isolation Forest and Combined are the Capstone 1 versions of Reeva's and Aditya's parts.

| Measure | Rules | Isolation Forest | Gradient boosting | Combined | Random | Perfect |
| --- | --- | --- | --- | --- | --- | --- |
| PR-AUC | 0.287 | 0.304 | 0.913 | 0.654 | 0.221 | 1.000 |
| Precision, top 1% | 0.579 | 0.758 | 0.982 | 0.972 | 0.221 | 1.000 |
| Recall, top 1% | 0.026 | 0.034 | 0.044 | 0.044 | 0.010 | 0.045 |
| Precision, top 2% | 0.506 | 0.613 | 0.983 | 0.910 | 0.221 | 1.000 |
| Recall, top 2% | 0.046 | 0.055 | 0.089 | 0.082 | 0.020 | 0.090 |
| Precision, top 5% | 0.463 | 0.421 | 0.980 | 0.791 | 0.221 | 1.000 |
| Recall, top 5% | 0.104 | 0.095 | 0.221 | 0.179 | 0.050 | 0.226 |
