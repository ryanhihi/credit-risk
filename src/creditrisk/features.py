"""Feature engineering.

The model sees credit behaviour only: limit, repayment status, bills and
payments. Sex, age, marital status and education are kept out of the model
and used only by the fairness audit (fairness.py). Sex, age and marital status
are protected grounds under Canadian human-rights law, so the model never sees
them; the audit then checks whether behaviour features act as proxies.

Month index k: 1 = September 2005 (most recent) ... 6 = April 2005.
PAY_k: -2 no balance, -1 paid in full, 0 revolving credit, 1..9 months late.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS = range(1, 7)
PAY_COLS = [f"PAY_{k}" for k in MONTHS]
BILL_COLS = [f"BILL_AMT{k}" for k in MONTHS]
PAYAMT_COLS = [f"PAY_AMT{k}" for k in MONTHS]
RAW_FEATURES = ["LIMIT_BAL", *PAY_COLS, *BILL_COLS, *PAYAMT_COLS]
PROTECTED = ["SEX", "AGE", "MARRIAGE", "EDUCATION"]
ENGINEERED = [
    "util_1",
    "util_avg",
    "util_max",
    "pay_ratio_1",
    "pay_ratio_avg",
    "paid_total_ratio",
    "months_late",
    "late_recent_3",
    "max_delay",
    "bill_trend",
]
MODEL_FEATURES = RAW_FEATURES + ENGINEERED

REASON_LABELS = {
    "LIMIT_BAL": "Credit limit",
    **{f"PAY_{k}": f"Repayment status, {k} month(s) ago" if k > 1 else "Repayment status, latest month" for k in MONTHS},
    **{f"BILL_AMT{k}": f"Bill amount, {k} month(s) ago" if k > 1 else "Bill amount, latest month" for k in MONTHS},
    **{f"PAY_AMT{k}": f"Amount paid, {k} month(s) ago" if k > 1 else "Amount paid, latest month" for k in MONTHS},
    "util_1": "Balance as a share of limit, latest month",
    "util_avg": "Average balance as a share of limit",
    "util_max": "Highest balance as a share of limit",
    "pay_ratio_1": "Share of last statement paid",
    "pay_ratio_avg": "Average share of each statement paid",
    "paid_total_ratio": "Share of five months of statements paid",
    "months_late": "Months with a late payment (of 6)",
    "late_recent_3": "Months with a late payment (last 3)",
    "max_delay": "Longest payment delay (months)",
    "bill_trend": "Change in balance over 6 months, relative to limit",
}

_CLIP = 5.0  # bounds ratio features; a handful of tiny limits/bills otherwise produce extreme values


def _safe_ratio(num: np.ndarray, den: np.ndarray, fill: float) -> np.ndarray:
    """num / den where den > 0, else `fill` (nothing owed counts as paid in full)."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(num.shape, fill, dtype=float)
    mask = den > 0
    out[mask] = num[mask] / den[mask]
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with the engineered columns added."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"missing input columns: {missing}")
    out = df.copy()
    limit = out["LIMIT_BAL"].astype(float).clip(lower=1.0)
    util = out[BILL_COLS].astype(float).div(limit, axis=0).clip(-_CLIP, _CLIP)
    out["util_1"] = util["BILL_AMT1"]
    out["util_avg"] = util.mean(axis=1)
    out["util_max"] = util.max(axis=1)

    # A payment made in month k settles the statement issued in month k+1.
    ratios = np.column_stack(
        [_safe_ratio(out[f"PAY_AMT{k}"], out[f"BILL_AMT{k + 1}"], fill=1.0) for k in range(1, 6)]
    ).clip(0, _CLIP)
    out["pay_ratio_1"] = ratios[:, 0]
    out["pay_ratio_avg"] = ratios.mean(axis=1)
    out["paid_total_ratio"] = _safe_ratio(
        out[PAYAMT_COLS[:5]].sum(axis=1), out[BILL_COLS[1:]].sum(axis=1), fill=1.0
    ).clip(0, _CLIP)

    delays = out[PAY_COLS].astype(int).clip(lower=0)
    out["months_late"] = (delays > 0).sum(axis=1)
    out["late_recent_3"] = (delays[["PAY_1", "PAY_2", "PAY_3"]] > 0).sum(axis=1)
    out["max_delay"] = delays.max(axis=1)
    out["bill_trend"] = ((out["BILL_AMT1"] - out["BILL_AMT6"]) / limit).clip(-_CLIP, _CLIP)
    return out


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Raw applicant columns in, model features out, in a fixed column order."""
    return add_features(df)[MODEL_FEATURES].astype(float)
