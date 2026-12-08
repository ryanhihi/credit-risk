"""Fairness audit on the held-out test set.

The model never sees sex, age, marital status or education. This audit checks
whether its decisions still differ across those groups, through features that
correlate with them.

Per group:
  approval rate           share approved
  adverse impact ratio    group approval rate / approval rate of the most-approved
                          group with at least 100 people (the "four-fifths" screen
                          flags < 0.80); smaller groups are reported but too noisy
                          to serve as the reference or to be judged
  good-customer approval  approval rate among people who did repay; a gap here
                          means equally creditworthy people are treated differently
  AUC                     does the model rank risk equally well within the group?

A flag is a prompt to investigate, not a legal finding.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FOUR_FIFTHS = 0.8
MIN_GROUP_N = 100

SEX = {1: "male", 2: "female"}
MARRIAGE = {1: "married", 2: "single", 3: "other"}
EDUCATION = {1: "graduate school", 2: "university", 3: "high school", 4: "other/unknown"}


AGE_BANDS = ["<30", "30-39", "40-49", "50+"]


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 29, 39, 49, 200], labels=AGE_BANDS).astype(str)


def group_columns(raw: pd.DataFrame) -> dict[str, tuple[pd.Series, list[str]]]:
    """attribute -> (group label per row, groups in display order)."""
    return {
        "sex": (raw["SEX"].map(SEX), list(SEX.values())),
        "age": (age_band(raw["AGE"]), AGE_BANDS),
        "marital status": (raw["MARRIAGE"].map(MARRIAGE), list(MARRIAGE.values())),
        "education": (raw["EDUCATION"].map(EDUCATION), list(EDUCATION.values())),
    }


def audit(raw: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    approve = p < threshold
    rows = []
    for attribute, (groups, order) in group_columns(raw).items():
        groups = groups.to_numpy()
        for g in order:
            m = groups == g
            if not m.any():
                continue
            good = m & (y == 0)
            rows.append(
                {
                    "attribute": attribute,
                    "group": g,
                    "n": int(m.sum()),
                    "default_rate": float(y[m].mean()),
                    "approval_rate": float(approve[m].mean()),
                    "good_customer_approval": float(approve[good].mean()) if good.any() else np.nan,
                    "auc": float(roc_auc_score(y[m], p[m])) if len(np.unique(y[m])) == 2 else np.nan,
                }
            )
    table = pd.DataFrame(rows)
    large = table["n"] >= MIN_GROUP_N
    best = table["approval_rate"].where(large).groupby(table["attribute"]).transform("max")
    table["adverse_impact_ratio"] = table["approval_rate"] / best
    table["flag"] = np.select(
        [~large, table["adverse_impact_ratio"] < FOUR_FIFTHS],
        [f"n < {MIN_GROUP_N}, too small to judge", "below 0.80"],
        "",
    )
    return table


def to_markdown(table: pd.DataFrame) -> str:
    cols = ["attribute", "group", "n", "default_rate", "approval_rate", "good_customer_approval", "auc", "adverse_impact_ratio", "flag"]
    head = ["Attribute", "Group", "n", "Default rate", "Approval rate", "Good-customer approval", "AUC", "Adverse impact ratio", "Flag"]

    def fmt(col: str, v) -> str:
        if isinstance(v, float):
            if np.isnan(v):
                return "–"
            return f"{v:.3f}" if col in ("auc", "adverse_impact_ratio") else f"{v:.1%}"
        return str(v)

    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * 2 + ["---:"] * 6 + ["---"]) + "|"]
    for _, r in table[cols].iterrows():
        lines.append("| " + " | ".join(fmt(c, r[c]) for c in cols) + " |")
    return "\n".join(lines)
