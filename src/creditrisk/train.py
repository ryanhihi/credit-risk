"""Train, evaluate and package the model.

    python -m creditrisk.train --data data/raw --trials 30

Steps
  1. Clean data, stratified 60/20/20 split by client.
  2. Logistic-regression baseline.
  3. LightGBM random search (5-fold CV on train), each trial a nested MLflow run.
  4. Isotonic calibration and a cost-based threshold, both fit on validation.
  5. Test-set metrics for both models, fairness audit, drift checks, charts.
  6. Save the bundle to artifacts/model and log everything to MLflow.

MLflow tracks to sqlite:///mlflow.db unless MLFLOW_TRACKING_URI is set.
View with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import plots
from .data import TARGET, load_raw, split
from .drift import drift_report
from .drift import to_markdown as drift_markdown
from .fairness import audit, to_markdown
from .features import MODEL_FEATURES, REASON_LABELS, model_matrix
from .modeling import THRESHOLD_GRID, choose_threshold, evaluate, fit_baseline, train_model

SEARCHED = ["num_leaves", "learning_rate", "min_child_samples", "feature_fraction", "bagging_fraction", "lambda_l2"]


def _round(d: dict, n: int = 4) -> dict:
    return {k: round(v, n) if isinstance(v, float) else v for k, v in d.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the credit default model.")
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cost-fn", type=float, default=5.0, help="cost of approving someone who defaults")
    parser.add_argument("--cost-fp", type=float, default=1.0, help="cost of declining someone who would repay")
    args = parser.parse_args()

    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("credit-risk")

    out, plot_dir = args.out, args.out / "plots"
    df = load_raw(args.data)
    train_df, val_df, test_df = split(df, seed=args.seed)
    X_tr, y_tr = model_matrix(train_df), train_df[TARGET].to_numpy()
    X_va, y_va = model_matrix(val_df), val_df[TARGET].to_numpy()
    X_te, y_te = model_matrix(test_df), test_df[TARGET].to_numpy()
    costs = dict(cost_fn=args.cost_fn, cost_fp=args.cost_fp)
    print(f"train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,} | default rate {df[TARGET].mean():.3f}")

    with mlflow.start_run(run_name=time.strftime("train-%Y%m%d-%H%M%S")):
        mlflow.log_params({"seed": args.seed, "trials": args.trials, **costs,
                           "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
                           "n_features": len(MODEL_FEATURES)})

        # ---- baseline: threshold also chosen on validation, so the comparison is like for like
        baseline = fit_baseline(X_tr, y_tr)
        t_base, _ = choose_threshold(y_va, baseline.predict_proba(X_va)[:, 1], **costs)
        p_base = baseline.predict_proba(X_te)[:, 1]
        m_base = evaluate(y_te, p_base, t_base, **costs)
        mlflow.log_metrics({f"test_baseline_{k}": v for k, v in m_base.items()})
        print(f"baseline  test AUC {m_base['roc_auc']:.4f}")

        # ---- LightGBM search, one nested run per trial
        def on_trial(i: int, params: dict, auc: float, rounds: int) -> None:
            with mlflow.start_run(run_name=f"trial-{i:02d}", nested=True):
                mlflow.log_params({k: params[k] for k in SEARCHED})
                mlflow.log_metrics({"cv_auc": auc, "rounds": rounds})
            print(f"  trial {i:02d}  cv AUC {auc:.4f}  rounds {rounds}")

        result = train_model(train_df, val_df, n_trials=args.trials, seed=args.seed, on_trial=on_trial, **costs)
        model = result.model
        best_cv = max(t["cv_auc"] for t in result.trials)
        mlflow.log_params({f"best_{k}": result.best_params[k] for k in SEARCHED} | {"best_rounds": result.best_rounds})
        mlflow.log_metric("cv_auc_best", best_cv)

        p_raw = model.predict_raw(test_df)
        p_lgb = model.calibrator(p_raw)
        m_lgb = evaluate(y_te, p_lgb, model.threshold, **costs)
        auc_uncal = float(roc_auc_score(y_te, p_raw))
        mlflow.log_metrics({f"test_lgbm_{k}": v for k, v in m_lgb.items()} | {"test_lgbm_roc_auc_uncalibrated": auc_uncal})
        print(f"lightgbm  test AUC {m_lgb['roc_auc']:.4f} (uncalibrated {auc_uncal:.4f}), threshold {model.threshold}")

        # ---- explanations: global importance from TreeSHAP contributions
        sample = X_te.sample(n=min(2000, len(X_te)), random_state=args.seed)
        contrib = result.booster.predict(sample, pred_contrib=True)[:, :-1]
        importance = np.abs(contrib).mean(axis=0)
        top = [{"feature": MODEL_FEATURES[i], "description": REASON_LABELS[MODEL_FEATURES[i]],
                "mean_abs_shap": round(float(importance[i]), 4)} for i in np.argsort(-importance)[:10]]

        # ---- fairness audit on test decisions
        fair = audit(test_df, y_te, p_lgb, model.threshold)
        fair_base = audit(test_df, y_te, p_base, t_base)
        (out / "fairness.md").parent.mkdir(parents=True, exist_ok=True)
        (out / "fairness.md").write_text(
            "# Fairness audit (test set, LightGBM)\n\n"
            f"Decision: approve if calibrated P(default) < {model.threshold:.2f}. "
            "Sex, age, marital status and education are not model inputs.\n\n"
            + to_markdown(fair)
            + "\n\n## Logistic baseline, same audit\n\n" + to_markdown(fair_base) + "\n",
            encoding="utf-8",
        )

        # ---- drift: test vs train should be stable; a younger applicant mix should not be
        ref = model.metadata["drift_reference"]
        drift_test = drift_report(ref, X_te)
        young = test_df[test_df["AGE"] < 30]
        drift_young = drift_report(ref, model_matrix(young))
        (out / "drift.md").write_text(
            "# Drift checks (PSI against the training distribution)\n\n"
            f"## Held-out test set (n={len(test_df):,}): expected stable\n\n"
            + drift_markdown(drift_test.head(8))
            + f"\n\n## Simulated shift: applicants under 30 only (n={len(young):,})\n\n"
            + drift_markdown(drift_young.head(8)) + "\n",
            encoding="utf-8",
        )

        # ---- charts
        plots.roc(y_te, {"LightGBM": (p_lgb, m_lgb["roc_auc"], plots.BLUE),
                         "Logistic regression": (p_base, m_base["roc_auc"], plots.ORANGE)}, plot_dir / "roc.png")
        plots.calibration(y_te, {"LightGBM, isotonic-calibrated": (p_lgb, plots.BLUE, "-"),
                                 "LightGBM, uncalibrated": (p_raw, plots.AQUA, "--"),
                                 "Logistic regression": (p_base, plots.ORANGE, "-")}, plot_dir / "calibration.png")
        approve_all = float(args.cost_fn * y_va.mean())
        plots.cost_curve(THRESHOLD_GRID, result.val_costs, approve_all, model.threshold,
                         args.cost_fp / (args.cost_fp + args.cost_fn), plot_dir / "cost_curve.png")
        try:
            plots.shap_summary(contrib, sample, plot_dir / "shap_summary.png")
        except ImportError:
            plots.shap_importance(MODEL_FEATURES, importance, plot_dir / "shap_summary.png")

        # ---- metrics + bundle
        metrics = {
            "data": {"n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
                     "default_rate": round(float(df[TARGET].mean()), 4)},
            "costs": costs,
            "baseline_test": _round(m_base),
            "lightgbm_test": _round(m_lgb) | {"roc_auc_uncalibrated": round(auc_uncal, 4)},
            "lightgbm_search": {"trials": args.trials, "cv_auc_best": round(best_cv, 4),
                                "best_rounds": result.best_rounds,
                                "best_params": _round({k: result.best_params[k] for k in SEARCHED})},
            "top_features": top,
            "fairness_flags": fair.loc[fair["flag"] == "below 0.80", ["attribute", "group", "adverse_impact_ratio"]].round(3).to_dict("records"),
            "drift": {"test_max_psi": float(drift_test["psi"].max()),
                      "under_30_max_psi": float(drift_young["psi"].max()),
                      "under_30_worst_feature": str(drift_young.iloc[0]["feature"])},
        }
        model.metadata["metrics"] = metrics["lightgbm_test"]
        model.metadata["baseline_metrics"] = metrics["baseline_test"]
        model.save(out / "model")
        metrics["model_version"] = model.version
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        mlflow.set_tag("model_version", model.version)
        mlflow.log_artifacts(str(out), artifact_path="report")
        mlflow.log_dict(fair.to_dict("records"), "fairness.json")

    print(json.dumps({k: metrics[k] for k in ("baseline_test", "lightgbm_test")}, indent=2))
    print(f"saved model {model.version} to {out / 'model'}")


if __name__ == "__main__":
    main()
