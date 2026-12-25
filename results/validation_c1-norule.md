# Validation results: c1-norule

**Labels leak (E2); these results test the pipeline, not detection ability.**

Gradient boosting used the `no_rule_columns` features. Rules and Isolation Forest don't depend on that choice. Rules, Isolation Forest and Combined are the Capstone 1 versions of Reeva's and Aditya's parts.

| Measure | Rules | Isolation Forest | Gradient boosting | Combined | Random | Perfect |
| --- | --- | --- | --- | --- | --- | --- |
| PR-AUC | 0.287 | 0.296 | 0.913 | 0.659 | 0.221 | 1.000 |
| Precision, top 1% | 0.579 | 0.642 | 0.982 | 0.970 | 0.221 | 1.000 |
| Recall, top 1% | 0.026 | 0.029 | 0.044 | 0.044 | 0.010 | 0.045 |
| Precision, top 2% | 0.506 | 0.522 | 0.983 | 0.916 | 0.221 | 1.000 |
| Recall, top 2% | 0.046 | 0.047 | 0.089 | 0.083 | 0.020 | 0.090 |
| Precision, top 5% | 0.463 | 0.390 | 0.981 | 0.788 | 0.221 | 1.000 |
| Recall, top 5% | 0.104 | 0.088 | 0.222 | 0.178 | 0.050 | 0.226 |
