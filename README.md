# Credit default risk: from model to monitored API

Predicts whether a credit-card customer will miss next month's payment, then
turns that probability into an **approve / decline decision** priced by what
each mistake costs. Every decision comes with **reason codes**; outcomes are
**audited across sex, age, marital status and education**; the model ships as
a **FastAPI service in Docker** with a **drift check** for incoming applicants.
Training runs are tracked in **MLflow**.

## Results

Held-out test set: 6,000 clients the model never saw during search,
calibration or threshold setting. Default rate 22.1%.

| | Logistic regression | LightGBM |
|---|---:|---:|
| ROC AUC | 0.746 | **0.779** |
| PR AUC | 0.504 | **0.542** |
| KS statistic | 0.391 | **0.427** |
| Brier score (lower is better) | 0.142 | **0.135** |
| Threshold (set on validation) | 0.14 | 0.16 |
| Approval rate | 55.1% | 54.0% |
| Default rate among approved | 11.4% | **10.3%** |
| Defaulters declined | 71.7% | **74.8%** |
| Good customers declined | 37.3% | 37.9% |
| Expected cost per applicant | 0.603 | **0.574** |

Approving everyone costs 1.106 per applicant (a missed default costs 5, a
declined good customer costs 1).

- **LightGBM wins, by a modest margin.** At about the same approval rate it
  declines 3 points more of the people who go on to default. That cuts expected
  cost 4.8% against the baseline and 48% against approving everyone. Most of the
  signal is recent repayment status, which a linear model already captures well.
- **The threshold matches the theory.** With 5:1 costs, a calibrated model should
  decline at P(default) ≥ 1/6 ≈ 0.17. The search on validation picked 0.16.
- **Calibration was cheap insurance here.** Raw LightGBM scores were already close
  to the diagonal. Isotonic calibration keeps the probabilities honest across
  retrains, at a cost of 0.002 AUC (0.781 → 0.779) because it maps scores onto steps.
- **The price of caution is visible.** At this cost ratio and AUC, 38% of good
  customers are declined. A lower cost ratio moves the threshold up and approves
  more of them; the model itself doesn't change.

<p>
<img src="artifacts/plots/roc.png" width="49%" alt="ROC curves: LightGBM AUC 0.779, logistic regression AUC 0.746">
<img src="artifacts/plots/calibration.png" width="49%" alt="Calibration curves for calibrated and uncalibrated LightGBM and logistic regression, all close to the diagonal">
<img src="artifacts/plots/cost_curve.png" width="49%" alt="Expected cost against threshold on validation, minimum at 0.16">
<img src="artifacts/plots/shap_summary.png" width="49%" alt="TreeSHAP summary: latest repayment status and months late dominate">
</p>

**What drives risk** (mean |TreeSHAP|): latest repayment status, then months
late out of six, months late in the last three, the longest delay, the latest
bill and the credit limit. The search settled on a small, heavily regularised
model: 22 leaves, at least 220 clients per leaf, 108 trees (5-fold CV AUC 0.787).

### Fairness audit

Approval rates on the test set, LightGBM, approve if P(default) < 0.16
(full tables for both models in [artifacts/fairness.md](artifacts/fairness.md)):

| Group | Approval rate | vs most-approved group | Good customers approved |
|---|---:|---:|---:|
| Men / women | 52.5% / 55.0% | 0.955 / 1.000 | 61.3% / 62.7% |
| Age under 30 / 30–39 / 50+ | 50.2% / 57.7% / 50.5% | 0.870 / 1.000 / 0.875 | 58.0% / 65.6% / 58.9% |
| Education: graduate school / university / high school | 60.7% / 50.8% / 47.0% | 1.000 / 0.837 / **0.775** | 68.6% / 59.2% / 54.6% |

- **Education is the one flag.** High-school-educated applicants are approved at
  0.775 times the rate of graduate-school applicants, below the four-fifths screen.
  Part of that is a real difference in default rate (25.7% vs 19.0%). But among
  people who *did* repay, 54.6% vs 68.6% were approved: equally creditworthy
  people are declined more often. The logistic baseline sits at 0.808, so the more
  accurate model widened the gap slightly. Before any real use, this needs a
  look at which features carry the gap.
- **Age gaps follow the data.** In the full data, under-30s were more often late (36%
  had at least one late month vs 32% of 30–39s) and have half the credit limit (median
  90,000 vs 180,000), and the model picks that up without seeing age.
- Groups under 100 people (marital status "other", education "other/unknown")
  are reported but too small to judge.

### Drift check

PSI against the training distribution ([artifacts/drift.md](artifacts/drift.md)):
the held-out test set is stable (max PSI 0.003). A simulated new channel that
brings only under-30 applicants shows a moderate shift in credit limit (PSI 0.12)
and little else (all other features < 0.04). That is a useful warning, and also a
reminder that per-feature PSI can understate a change in who is applying.

## How it works

| Step | What | Why |
|---|---|---|
| Data | [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H): 30,000 Taiwanese cardholders, six months of statements (Apr–Sep 2005), 22.1% default | Public, real repayment behaviour, well studied |
| Inputs | Credit limit, repayment status, bills and payments for six months, plus 10 engineered ratios (utilisation, share of each statement paid, months late) | Sex, age, marital status and education are **never model inputs**; the API rejects them with a 422 |
| Split | Stratified 60 / 20 / 20 by client, asserted disjoint | Search on train, calibrate and set the threshold on validation, report on untouched test |
| Baseline | Standardised logistic regression on the same features | The bar the boosted model has to clear |
| Model | LightGBM, 30-trial random search, 5-fold CV with early stopping; each trial a nested MLflow run | Tabular credit data is where gradient boosting earns its keep |
| Calibration | Isotonic regression fit on validation | A decision rule on probabilities needs probabilities that mean what they say |
| Decision | Threshold minimising expected cost on validation, with a missed default costing 5× a wrongly declined good customer | 0.5 is the right cut-off only when both mistakes cost the same |
| Reason codes | Top features pushing each applicant's risk up, from LightGBM's exact TreeSHAP contributions | Adverse-action style explanations, per decision |
| Fairness | Approval rate, good-customer approval rate, AUC and adverse impact ratio per group | Leaving protected attributes out does not stop other features standing in for them |
| Drift | Population stability index per feature against the training distribution, stored with the model | Catch a changed applicant population before performance quietly drops |
| Serving | FastAPI (single + batch up to 10,000), Docker, CI that builds the image and scores a request | The model is only useful once something can call it |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[train,dev]"

python -m creditrisk.data                # downloads the UCI file into data/raw
python -m creditrisk.train --trials 30   # about 2 min on a laptop; writes artifacts/
mlflow ui --backend-store-uri sqlite:///mlflow.db
pytest -q
```

On Windows, if MLflow fails with "filename or extension is too long", the
project sits in a deep folder: point `MLFLOW_TRACKING_URI` at a short path
(for example `sqlite:///C:/mlflow/mlflow.db`) and run training from a short
folder, passing `--data` and `--out` as full paths.

Serve it:

```bash
uvicorn creditrisk.api:app --port 8000          # docs at http://localhost:8000/docs
curl -X POST localhost:8000/score -H "content-type: application/json" -d @examples/request.json

docker build -t creditrisk . && docker run -p 8000:8000 creditrisk
```

Response for `examples/request.json` (a client who was never late, but carried
a balance of up to 99% of a 50,000 limit):

```json
{
  "probability_of_default": 0.1461,
  "decision": "approve",
  "reasons": [
    {
      "feature": "util_max",
      "description": "Highest balance as a share of limit",
      "value": 0.9858,
      "contribution": 0.1135
    },
    {
      "feature": "LIMIT_BAL",
      "description": "Credit limit",
      "value": 50000.0,
      "contribution": 0.0998
    },
    {
      "feature": "util_avg",
      "description": "Average balance as a share of limit",
      "value": 0.7711,
      "contribution": 0.0927
    }
  ],
  "model_version": "6887b28606e1",
  "threshold": 0.16
}
```

Score a file offline, or check a new batch for drift:

```bash
python -m creditrisk.batch --input examples/sample_applicants.csv --output scored.csv
python -m creditrisk.drift --current examples/sample_applicants.csv
```

## Design decisions

- **Probabilities first, decisions second.** The model outputs a calibrated
  probability of default; the decision is a separate, explicit rule
  (`approve if p < threshold`) whose threshold comes from stated costs. Change the
  cost ratio and the threshold moves; the model does not need retraining.
- **Excluding protected attributes is the start, not the end.** Repayment
  history differs by age group in this data, so decisions can still differ by
  age. The audit measures that instead of assuming it away.
- **No pickle.** The bundle is LightGBM's text format, calibration breakpoints
  as JSON and a metadata file, versioned by a hash of their contents. It can
  be read, diffed and loaded without executing anything.
- **Reason codes come from the model itself.** TreeSHAP contributions are
  exact for tree ensembles and cheap enough to compute on every request.
  They are in log-odds of the uncalibrated score; calibration is monotone,
  so the ranking of reasons is unchanged.
- **Tests and CI never touch the real data.** A synthetic generator shaped
  like the UCI file trains a small model in seconds; CI runs the tests, a
  batch and drift smoke test on the committed model, and builds and calls
  the Docker image.

## Limitations

- 2005 Taiwanese card data. Useful for method, not for lending decisions anywhere today.
- The file has no application dates, so there is no out-of-time test; a real
  credit model would be validated on a later period.
- The 5:1 cost ratio is an assumption. In practice it comes from loss given
  default and the margin on a good account.
- The four-fifths rule is a screening heuristic from US employment practice,
  used here as a flag for investigation, not a legal test.
- PSI looks at one feature at a time and needs no labels, so it catches
  population shift but not a change in how features relate to default.
  That needs outcome monitoring once labels arrive.

## Layout

```
src/creditrisk/
  data.py       download, clean, leakage-safe split
  features.py   engineered features; protected attributes kept out
  modeling.py   search, calibration, cost-based threshold, metrics
  model.py      the deployable bundle: load / save / score / explain
  fairness.py   group audit
  drift.py      PSI reference + report (CLI)
  train.py      end-to-end training with MLflow (CLI)
  api.py        FastAPI service
  batch.py      CSV scoring (CLI)
  plots.py      report charts
artifacts/      committed model bundle, metrics, fairness and drift reports, charts
tests/          37 tests on synthetic data
```

## Data

Yeh, I-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C55S3H. Licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
`examples/sample_applicants.csv` holds 200 rows of it (held-out test clients,
protected attributes and outcome removed); `examples/request.json` is client 4.
