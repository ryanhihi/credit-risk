# Fairness audit (test set, LightGBM)

Decision: approve if calibrated P(default) < 0.16. Sex, age, marital status and education are not model inputs.

| Attribute | Group | n | Default rate | Approval rate | Good-customer approval | AUC | Adverse impact ratio | Flag |
|---|---|---:|---:|---:|---:|---:|---:|---|
| sex | male | 2402 | 23.4% | 52.5% | 61.3% | 0.774 | 0.955 |  |
| sex | female | 3598 | 21.3% | 55.0% | 62.7% | 0.782 | 1.000 |  |
| age | <30 | 1912 | 22.3% | 50.2% | 58.0% | 0.781 | 0.870 |  |
| age | 30-39 | 2198 | 20.6% | 57.7% | 65.6% | 0.788 | 1.000 |  |
| age | 40-49 | 1341 | 23.3% | 54.7% | 63.5% | 0.769 | 0.949 |  |
| age | 50+ | 549 | 24.6% | 50.5% | 58.9% | 0.771 | 0.875 |  |
| marital status | married | 2767 | 24.1% | 55.4% | 64.8% | 0.784 | 1.000 |  |
| marital status | single | 3158 | 20.5% | 52.9% | 60.3% | 0.779 | 0.954 |  |
| marital status | other | 75 | 16.0% | 45.3% | 49.2% | 0.681 | 0.818 | n < 100, too small to judge |
| education | graduate school | 2130 | 19.0% | 60.7% | 68.6% | 0.798 | 1.000 |  |
| education | university | 2774 | 23.6% | 50.8% | 59.2% | 0.778 | 0.837 |  |
| education | high school | 1014 | 25.7% | 47.0% | 54.6% | 0.735 | 0.775 | below 0.80 |
| education | other/unknown | 82 | 6.1% | 72.0% | 74.0% | 0.645 | 1.185 | n < 100, too small to judge |

## Logistic baseline, same audit

| Attribute | Group | n | Default rate | Approval rate | Good-customer approval | AUC | Adverse impact ratio | Flag |
|---|---|---:|---:|---:|---:|---:|---:|---|
| sex | male | 2402 | 23.4% | 54.0% | 62.3% | 0.747 | 0.970 |  |
| sex | female | 3598 | 21.3% | 55.7% | 62.9% | 0.744 | 1.000 |  |
| age | <30 | 1912 | 22.3% | 49.9% | 57.2% | 0.754 | 0.836 |  |
| age | 30-39 | 2198 | 20.6% | 59.8% | 67.2% | 0.751 | 1.000 |  |
| age | 40-49 | 1341 | 23.3% | 56.5% | 64.4% | 0.732 | 0.946 |  |
| age | 50+ | 549 | 24.6% | 50.3% | 58.5% | 0.739 | 0.841 |  |
| marital status | married | 2767 | 24.1% | 56.3% | 65.3% | 0.757 | 1.000 |  |
| marital status | single | 3158 | 20.5% | 54.1% | 60.6% | 0.739 | 0.961 |  |
| marital status | other | 75 | 16.0% | 52.0% | 55.6% | 0.610 | 0.924 | n < 100, too small to judge |
| education | graduate school | 2130 | 19.0% | 61.6% | 68.8% | 0.751 | 1.000 |  |
| education | university | 2774 | 23.6% | 51.3% | 59.3% | 0.750 | 0.833 |  |
| education | high school | 1014 | 25.7% | 49.8% | 56.7% | 0.702 | 0.808 |  |
| education | other/unknown | 82 | 6.1% | 74.4% | 75.3% | 0.634 | 1.207 | n < 100, too small to judge |
