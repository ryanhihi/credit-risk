# Drift checks (PSI against the training distribution)

## Held-out test set (n=6,000): expected stable

| Feature | PSI | Status |
|---|---:|---|
| util_avg | 0.003 | stable |
| BILL_AMT1 | 0.002 | stable |
| BILL_AMT4 | 0.002 | stable |
| util_1 | 0.002 | stable |
| PAY_AMT1 | 0.002 | stable |
| PAY_AMT5 | 0.002 | stable |
| pay_ratio_avg | 0.002 | stable |
| paid_total_ratio | 0.002 | stable |

## Simulated shift: applicants under 30 only (n=1,912)

| Feature | PSI | Status |
|---|---:|---|
| LIMIT_BAL | 0.120 | moderate shift |
| util_1 | 0.039 | stable |
| util_avg | 0.036 | stable |
| util_max | 0.035 | stable |
| BILL_AMT2 | 0.035 | stable |
| pay_ratio_1 | 0.034 | stable |
| PAY_2 | 0.033 | stable |
| paid_total_ratio | 0.032 | stable |
