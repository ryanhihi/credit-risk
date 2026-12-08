"""Population stability index (PSI): has the incoming population moved away from training?

The reference is built from the training features and stored with the model.
Run on each new batch of applicants:

    python -m creditrisk.drift --current new_applicants.csv

Rule of thumb: PSI < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant shift.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STABLE, MODERATE = 0.10, 0.25
_EPS = 1e-4


def _inner_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(qs)  # discrete features (e.g. PAY_k) collapse to fewer bins


def _proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, values, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / counts.sum()


def build_reference(X: pd.DataFrame, n_bins: int = 10) -> dict[str, dict[str, list[float]]]:
    """Quantile bin edges and bin proportions for every column of X."""
    ref = {}
    for col in X.columns:
        values = X[col].to_numpy(dtype=float)
        edges = _inner_edges(values, n_bins)
        ref[col] = {"edges": edges.tolist(), "props": _proportions(values, edges).tolist()}
    return ref


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float) -> str:
    if value < STABLE:
        return "stable"
    return "moderate shift" if value < MODERATE else "significant shift"


def drift_report(reference: dict, X_current: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature against the reference, worst first."""
    rows = []
    for col, ref in reference.items():
        edges = np.asarray(ref["edges"], dtype=float)
        current = _proportions(X_current[col].to_numpy(dtype=float), edges)
        value = psi(ref["props"], current)
        rows.append({"feature": col, "psi": round(value, 4), "status": status(value)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def to_markdown(report: pd.DataFrame) -> str:
    lines = ["| Feature | PSI | Status |", "|---|---:|---|"]
    lines += [f"| {r.feature} | {r.psi:.3f} | {r.status} |" for r in report.itertuples()]
    return "\n".join(lines)


def main() -> None:
    from .features import model_matrix
    from .model import CreditModel

    parser = argparse.ArgumentParser(description="PSI drift report for a batch of applicants.")
    parser.add_argument("--current", type=Path, required=True, help="CSV with the raw applicant columns")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    model = CreditModel.load(args.model)
    report = drift_report(model.metadata["drift_reference"], model_matrix(pd.read_csv(args.current)))
    print(report.head(args.top).to_string(index=False))
    worst = report.iloc[0]
    print(f"\nworst feature: {worst.feature} (PSI {worst.psi:.3f}, {worst.status})")
    flagged = int((report["status"] != "stable").sum())
    print(f"{flagged} of {len(report)} features shifted (PSI >= {STABLE})")


if __name__ == "__main__":
    main()
