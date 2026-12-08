"""The deployable bundle: LightGBM booster + isotonic calibrator + metadata.

Everything is saved as text or JSON (no pickle), so a bundle can be inspected,
diffed and loaded without trusting arbitrary code:

    model.txt          LightGBM booster (booster.save_model)
    calibration.json   isotonic breakpoints, applied with np.interp
    metadata.json      features, threshold, costs, metrics, drift reference, version
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import MODEL_FEATURES, REASON_LABELS, model_matrix

APPROVE, DECLINE = "approve", "decline"


@dataclass
class Calibrator:
    """Piecewise-linear map from raw model score to calibrated default probability."""

    x: list[float]
    y: list[float]

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(p, dtype=float), self.x, self.y)


class CreditModel:
    def __init__(self, booster: lgb.Booster, calibrator: Calibrator, metadata: dict):
        self.booster = booster
        self.calibrator = calibrator
        self.metadata = metadata
        self.features: list[str] = list(metadata.get("features", MODEL_FEATURES))

    # ------------------------------------------------------------ persistence
    @classmethod
    def load(cls, path: str | Path) -> "CreditModel":
        path = Path(path)
        booster = lgb.Booster(model_file=str(path / "model.txt"))
        calibrator = Calibrator(**json.loads((path / "calibration.json").read_text()))
        metadata = json.loads((path / "metadata.json").read_text())
        return cls(booster, calibrator, metadata)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model_txt = self.booster.model_to_string()
        cal_json = json.dumps({"x": list(map(float, self.calibrator.x)), "y": list(map(float, self.calibrator.y))})
        # bytes, not write_text: Windows newline translation breaks LightGBM's model parser
        (path / "model.txt").write_bytes(model_txt.encode())
        (path / "calibration.json").write_bytes(cal_json.encode())
        digest = hashlib.sha256((model_txt + cal_json + str(self.threshold)).encode()).hexdigest()
        self.metadata["version"] = digest[:12]
        self.metadata.setdefault("trained_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        (path / "metadata.json").write_bytes(json.dumps(self.metadata, indent=2).encode())
        return path

    # ------------------------------------------------------------ properties
    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])

    @property
    def version(self) -> str:
        return self.metadata.get("version", "unsaved")

    # ------------------------------------------------------------ scoring
    def matrix(self, raw: pd.DataFrame) -> pd.DataFrame:
        return model_matrix(raw)[self.features]

    def predict_raw(self, raw: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.matrix(raw))

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default next month."""
        return self.calibrator(self.predict_raw(raw))

    def decide(self, p: np.ndarray) -> np.ndarray:
        return np.where(np.asarray(p) < self.threshold, APPROVE, DECLINE)

    def explain(self, raw: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
        """Reason codes: the features pushing each applicant's risk up the most.

        Uses LightGBM's exact TreeSHAP contributions (pred_contrib), in log-odds
        of the uncalibrated score; calibration is monotone, so the ranking holds.
        """
        X = self.matrix(raw)
        contrib = self.booster.predict(X, pred_contrib=True)[:, :-1]  # last column is the bias term
        out = []
        for i in range(len(X)):
            order = np.argsort(-contrib[i])[:top_k]
            out.append(
                [
                    {
                        "feature": self.features[j],
                        "description": REASON_LABELS.get(self.features[j], self.features[j]),
                        "value": round(float(X.iat[i, j]), 4),
                        "contribution": round(float(contrib[i, j]), 4),
                    }
                    for j in order
                    if contrib[i, j] > 0
                ]
            )
        return out

    def score(self, raw: pd.DataFrame, top_k: int = 3) -> list[dict]:
        p = self.predict_proba(raw)
        decisions = self.decide(p)
        reasons = self.explain(raw, top_k) if top_k > 0 else [[] for _ in range(len(p))]
        return [
            {"probability_of_default": round(float(pi), 4), "decision": str(d), "reasons": r}
            for pi, d, r in zip(p, decisions, reasons)
        ]
