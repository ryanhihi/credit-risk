# Walkthrough: how to explain this project in an interview

Read this, then re-run the project yourself and change one thing (ideas at the end).
An interviewer will push past the README, and you want to have touched every part.

## The 30-second version

> "I built a credit default model end to end. LightGBM beats a logistic baseline
> (AUC 0.779 vs 0.746 on a held-out test set). I calibrate the probabilities and
> pick the approve/decline cut-off from the cost of each mistake, not 0.5. Every
> decision comes with reason codes from TreeSHAP. I audit approval rates across
> sex, age, marital status and education even though the model never sees them,
> and found one real gap: high-school-educated applicants are approved at 0.775
> times the rate of graduate-school applicants. It's served with FastAPI in
> Docker, tracked in MLflow, with a PSI drift check and CI."

## The pipeline, step by step

| Step | File | What it does | Why, in one line |
|---|---|---|---|
| Load and clean | `data.py` | Reads the UCI file, folds undocumented EDUCATION/MARRIAGE codes into "other", checks client IDs are unique | Garbage codes would become fake categories |
| Split | `data.py` | Stratified 60/20/20 by client; asserts no client is in two sets | Train to fit, validation to calibrate and set the threshold, test touched once |
| Features | `features.py` | 19 raw behaviour columns + 10 ratios (utilisation, share of each bill paid, months late, longest delay, balance trend) | Ratios compare people with different limits; protected attributes are kept out |
| Baseline | `modeling.py` | Standardised logistic regression | You can't claim a model is good without something simple to beat |
| Search | `modeling.py` | 30 random LightGBM configs, each scored by 5-fold CV with early stopping | Random search covers the space well for few trials; CV avoids tuning on one lucky split |
| Tracking | `train.py` | One MLflow parent run, one nested run per trial, metrics + charts + model logged | Every result can be traced back to its settings |
| Calibration | `modeling.py`, `model.py` | Isotonic regression on validation scores, saved as breakpoints | Decisions use probabilities, so 0.2 must mean "20% of these default" |
| Threshold | `modeling.py` | Tries 0.01…0.99 on validation, keeps the one with lowest expected cost (missed default = 5, declined good customer = 1) | The right cut-off depends on what mistakes cost |
| Reason codes | `model.py` | LightGBM `pred_contrib=True` (exact TreeSHAP), top 3 features pushing risk up | Each decision needs a reason a person can read |
| Fairness | `fairness.py` | Per group: approval rate, good-customer approval, AUC, adverse impact ratio | Leaving age out doesn't stop features that correlate with age |
| Drift | `drift.py` | Stores training bins per feature; PSI on any new batch | Tells you when incoming applicants no longer look like training data |
| Bundle | `model.py` | model.txt + calibration.json + metadata.json, version = hash | Loading a pickle can run arbitrary code; text files can't |
| Serving | `api.py`, `batch.py` | FastAPI `/score`, `/score/batch`, `/health`, `/model`; CSV batch CLI | The model is useless until something can call it |
| Packaging | `Dockerfile`, `.github/workflows/ci.yml` | Slim image, non-root user, health check; CI tests, builds, calls the API | "Works on my machine" isn't a deployment |

## Numbers to know cold

- 30,000 clients, 22.1% default. Train 18,000 / validation 6,000 / test 6,000.
- Test AUC: LightGBM **0.779**, logistic **0.746**. PR AUC 0.542 vs 0.504. KS 0.427 vs 0.391.
- Threshold **0.16**; theory for 5:1 costs says 1/6 ≈ 0.17.
- At that threshold: 54% approved, 10.3% of approved default, 74.8% of defaulters declined, 37.9% of good customers declined.
- Expected cost per applicant: 0.574 (LightGBM), 0.603 (logistic), 1.106 (approve everyone).
- Best model: 22 leaves, ≥ 220 clients per leaf, learning rate 0.028, 108 trees.
- Top drivers: latest repayment status, months late, longest delay, latest bill, credit limit.
- Fairness: education/high school 0.775 (flag); age under-30 0.870; sex 0.955.
- Drift: test vs train max PSI 0.003; under-30-only batch: credit limit PSI 0.12.

## Questions you'll likely get

**Why LightGBM and not just logistic regression?**
Tabular data with thresholds and interactions (being late *and* near your limit).
Trees find those without hand-made interaction terms. But the gain here is modest,
+0.033 AUC, because most of the signal is recent repayment status. If explainability
rules required a scorecard, logistic regression would be a defensible choice.

**How did you avoid leakage?**
Split by client before anything else, asserted no overlap. Tuning used CV inside the
training set only. Calibration and threshold used validation only. Test was scored
once at the end. Features use only the six months *before* the target month.

**Why calibrate if AUC barely changes?**
AUC only measures ranking. The decision rule compares a probability to a threshold
derived from costs, so the probability's *scale* matters. Here raw LightGBM was
already close to calibrated; isotonic guarantees it after any retrain, at 0.002 AUC.

**Why not threshold at 0.5?**
0.5 assumes both mistakes cost the same. A missed default loses the balance; a
declined good customer loses some margin. With a 5:1 ratio the optimum is
1/(1+5) ≈ 0.17, and the search found 0.16, which also checks the calibration.

**Where does 5:1 come from?**
It's an assumption, and I say so. In a real lender it comes from loss given default
and the margin on a good account. The point of the design is that changing it moves
the threshold without retraining.

**How do the reason codes work?**
TreeSHAP gives each feature's exact additive contribution to the log-odds for that
applicant. I return the three largest positive ones (the features pushing risk up).
They're computed on the uncalibrated score, but calibration is monotone, so the order holds.

**You removed sex and age. Isn't the model fair now?**
No. "Fairness through unawareness" doesn't work when other features correlate with
the protected ones. That's why the audit exists. It found education is flagged:
0.775 ratio, and even among people who repaid, 54.6% vs 68.6% approved.

**So what would you do about the education gap?**
First find what carries it: look at which features differ most between the groups
(credit limit is a likely candidate). Then options: drop or constrain that
feature and measure the accuracy cost, or report it for a policy decision. I would
*not* set different thresholds by group, which is itself disparate treatment.

**What's the four-fifths rule, and is it the right test?**
A screen from US employment practice: flag if a group's selection rate is under 80%
of the top group's. It's a prompt to investigate, not a legal finding in Canada.
I also report good-customer approval (equal opportunity), which is more telling.

**What does PSI miss?**
It looks at one feature at a time and needs no labels. It misses changes in how
features combine and changes in the relationship between features and default
(concept drift). The under-30 test showed it: only credit limit moved noticeably.
You also need score-distribution monitoring and, once labels arrive, actual default rates.

**Why no pickle?**
Unpickling can execute code, so a model file from the wrong place is a security
hole. LightGBM's text format and JSON are inert, diffable and hashed into a version.

**What would you do next?**
Out-of-time validation (this dataset has no dates, a real one would). Monotonic
constraints so "more months late" can never lower risk. Score-level drift and
outcome monitoring. A champion/challenger setup for new models.

**How did you build it?**
Answer truthfully. If you used an AI coding assistant, say so and say what you
checked yourself: the leakage assertions, the threshold against the theory,
the fairness numbers, the charts. Interviewers care that you understand and own it.

## Make it yours: re-run and change one thing

```bash
pip install -e ".[train,dev]"
python -m creditrisk.data
python -m creditrisk.train --trials 30
pytest -q
uvicorn creditrisk.api:app --port 8000     # then open http://localhost:8000/docs
```

Pick one, run it, and be ready to talk about what changed:

1. **Change the cost ratio**: `--cost-fn 3`. Where does the threshold go? How do
   approval rate and the fairness ratios move?
2. **Add monotonic constraints** in `modeling.py` (LightGBM's `monotone_constraints`)
   for months late and max delay. What does it cost in AUC?
3. **Swap isotonic for Platt scaling** (logistic on the score). Compare the calibration chart.
4. **Find what carries the education gap**: compare feature means for high school vs
   graduate school among good customers in the test set.
5. **Add score drift**: PSI on the predicted probabilities, not only the inputs.
