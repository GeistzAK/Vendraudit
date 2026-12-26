# Validation results: c1-all

**Labels leak (E2); these results test the pipeline, not detection ability.**

Gradient boosting used the `all` features. Rules and Isolation Forest don't depend on that choice. Rules, Isolation Forest and Combined are the Capstone 1 versions of Reeva's and Aditya's parts.

| Measure | Rules | Isolation Forest | Gradient boosting | Combined | Random | Perfect |
| --- | --- | --- | --- | --- | --- | --- |
| PR-AUC | 0.287 | 0.304 | 0.943 | 0.657 | 0.221 | 1.000 |
| Precision, top 1% | 0.579 | 0.758 | 0.985 | 0.982 | 0.221 | 1.000 |
| Recall, top 1% | 0.026 | 0.034 | 0.044 | 0.044 | 0.010 | 0.045 |
| Precision, top 2% | 0.506 | 0.613 | 0.987 | 0.901 | 0.221 | 1.000 |
| Recall, top 2% | 0.046 | 0.055 | 0.089 | 0.081 | 0.020 | 0.090 |
| Precision, top 5% | 0.463 | 0.421 | 0.984 | 0.785 | 0.221 | 1.000 |
| Recall, top 5% | 0.104 | 0.095 | 0.222 | 0.177 | 0.050 | 0.226 |
