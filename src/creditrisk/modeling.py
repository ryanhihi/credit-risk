"""Training building blocks: hyperparameter search, calibration, cost-based threshold, metrics.

Kept free of MLflow and plotting so tests and CI can train a small model fast;
train.py adds tracking and reports on top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import TARGET
from .drift import build_reference
from .features import MODEL_FEATURES, model_matrix
from .model import Calibrator, CreditModel

THRESHOLD_GRID = np.round(np.linspace(0.01, 0.99, 99), 2)


# ---------------------------------------------------------------- search
def sample_params(rng: np.random.Generator, seed: int) -> dict:
    """One random draw from the LightGBM search space."""
    return {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_leaves": int(rng.integers(8, 64)),
        "learning_rate": float(10 ** rng.uniform(-2, -1)),
        "min_child_samples": int(rng.integers(20, 300)),
        "feature_fraction": float(rng.uniform(0.5, 1.0)),
        "bagging_fraction": float(rng.uniform(0.6, 1.0)),
        "bagging_freq": 1,
        "lambda_l2": float(10 ** rng.uniform(-3, 1)),
    }


def cv_auc(params: dict, X: pd.DataFrame, y: np.ndarray, nfold: int, seed: int, max_rounds: int) -> tuple[float, int]:
    """Stratified k-fold CV with early stopping; returns (best mean AUC, rounds at that point)."""
    res = lgb.cv(
        params,
        lgb.Dataset(X, y, free_raw_data=False),
        num_boost_round=max_rounds,
        nfold=nfold,
        stratified=True,
        seed=seed,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    key = next(k for k in res if k.endswith("auc-mean"))
    aucs = np.asarray(res[key])
    best = int(np.argmax(aucs))
    return float(aucs[best]), best + 1


def random_search(
    X: pd.DataFrame,
    y: np.ndarray,
    n_trials: int,
    seed: int = 42,
    nfold: int = 5,
    max_rounds: int = 2000,
    on_trial: Callable[[int, dict, float, int], None] | None = None,
) -> tuple[dict, int, list[dict]]:
    rng = np.random.default_rng(seed)
    trials = []
    for i in range(n_trials):
        params = sample_params(rng, seed)
        auc, rounds = cv_auc(params, X, y, nfold, seed, max_rounds)
        trials.append({"trial": i, "params": params, "cv_auc": auc, "rounds": rounds})
        if on_trial:
            on_trial(i, params, auc, rounds)
    best = max(trials, key=lambda t: t["cv_auc"])
    return best["params"], best["rounds"], trials


# ---------------------------------------------------------------- decisions
def expected_cost(y: np.ndarray, p: np.ndarray, threshold: float, cost_fn: float, cost_fp: float) -> float:
    """Average cost per applicant when everyone with p < threshold is approved.

    cost_fn: approving someone who then defaults (credit loss).
    cost_fp: declining someone who would have repaid (lost margin).
    """
    y = np.asarray(y)
    approve = np.asarray(p) < threshold
    approved_defaulters = np.sum(approve & (y == 1))
    declined_good = np.sum(~approve & (y == 0))
    return float((cost_fn * approved_defaulters + cost_fp * declined_good) / len(y))


def choose_threshold(y: np.ndarray, p: np.ndarray, cost_fn: float, cost_fp: float) -> tuple[float, list[float]]:
    costs = [expected_cost(y, p, t, cost_fn, cost_fp) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmin(costs))]), costs


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    approve = p < threshold
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "threshold": float(threshold),
        "approval_rate": float(approve.mean()),
        "default_rate_approved": float(y[approve].mean()) if approve.any() else float("nan"),
        "defaulters_declined": float((~approve & (y == 1)).sum() / max((y == 1).sum(), 1)),
        "good_declined": float((~approve & (y == 0)).sum() / max((y == 0).sum(), 1)),
        "expected_cost": expected_cost(y, p, threshold, cost_fn, cost_fp),
        "expected_cost_approve_all": float(cost_fn * y.mean()),
    }


# ---------------------------------------------------------------- models
def fit_baseline(X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    """Scaled logistic regression on the same features: the bar LightGBM has to clear."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X, y)


@dataclass
class TrainResult:
    model: CreditModel
    booster: lgb.Booster
    best_params: dict
    best_rounds: int
    trials: list[dict]
    val_raw: np.ndarray
    val_calibrated: np.ndarray
    val_costs: list[float]
    extras: dict = field(default_factory=dict)


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_trials: int = 30,
    seed: int = 42,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
    nfold: int = 5,
    max_rounds: int = 2000,
    on_trial: Callable[[int, dict, float, int], None] | None = None,
) -> TrainResult:
    """Search on train (CV), fit on train, calibrate and pick the threshold on validation."""
    X_tr, y_tr = model_matrix(train_df), train_df[TARGET].to_numpy()
    X_va, y_va = model_matrix(val_df), val_df[TARGET].to_numpy()

    params, rounds, trials = random_search(X_tr, y_tr, n_trials, seed, nfold, max_rounds, on_trial)
    booster = lgb.train(params, lgb.Dataset(X_tr, y_tr), num_boost_round=rounds)

    val_raw = booster.predict(X_va)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(val_raw, y_va)
    calibrator = Calibrator(x=iso.X_thresholds_.tolist(), y=iso.y_thresholds_.tolist())
    val_cal = calibrator(val_raw)
    threshold, costs = choose_threshold(y_va, val_cal, cost_fn, cost_fp)

    metadata = {
        "features": MODEL_FEATURES,
        "threshold": threshold,
        "cost_fn": cost_fn,
        "cost_fp": cost_fp,
        "best_params": params,
        "best_rounds": rounds,
        "drift_reference": build_reference(X_tr),
    }
    model = CreditModel(booster=booster, calibrator=calibrator, metadata=metadata)
    return TrainResult(model, booster, params, rounds, trials, val_raw, val_cal, costs)
