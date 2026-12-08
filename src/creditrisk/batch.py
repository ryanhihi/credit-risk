"""Offline batch scoring: CSV in, CSV out.

    python -m creditrisk.batch --input applicants.csv --output scored.csv

The input needs the raw credit-behaviour columns (LIMIT_BAL, PAY_1..6,
BILL_AMT1..6, PAY_AMT1..6); other columns are passed through untouched.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .model import CreditModel


def score_frame(model: CreditModel, raw: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    results = model.score(raw, top_k=top_k)
    out = raw.copy()
    out["probability_of_default"] = [r["probability_of_default"] for r in results]
    out["decision"] = [r["decision"] for r in results]
    for i in range(top_k):
        out[f"reason_{i + 1}"] = [r["reasons"][i]["description"] if len(r["reasons"]) > i else "" for r in results]
    out["model_version"] = model.version
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a CSV of applicants.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--reasons", type=int, default=3)
    args = parser.parse_args()

    model = CreditModel.load(args.model)
    scored = score_frame(model, pd.read_csv(args.input), top_k=args.reasons)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    n_decline = int((scored["decision"] == "decline").sum())
    print(f"scored {len(scored)} applicants with model {model.version}: "
          f"{len(scored) - n_decline} approve, {n_decline} decline -> {args.output}")


if __name__ == "__main__":
    main()
