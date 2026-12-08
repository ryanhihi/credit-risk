"""HTTP scoring service.

    uvicorn creditrisk.api:app --port 8000        # MODEL_PATH defaults to artifacts/model

GET  /health        liveness + model version
GET  /model         threshold, costs, test metrics, features
POST /score         one applicant  -> probability, decision, reason codes
POST /score/batch   1-10,000 applicants

Requests carry credit-behaviour fields only. Sex, age, marital status and
education are not inputs; sending them (or any unknown field) is a 422.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .model import CreditModel

MAX_BATCH = 10_000

_PAY = "Repayment status: -2 no balance, -1 paid in full, 0 revolving, 1-9 months late"
_EXAMPLE = {
    "LIMIT_BAL": 50000, "PAY_1": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 46990, "BILL_AMT2": 48233, "BILL_AMT3": 49291, "BILL_AMT4": 28314, "BILL_AMT5": 28959, "BILL_AMT6": 29547,
    "PAY_AMT1": 2000, "PAY_AMT2": 2019, "PAY_AMT3": 1200, "PAY_AMT4": 1100, "PAY_AMT5": 1069, "PAY_AMT6": 1000,
}


class Applicant(BaseModel):
    """Six months of statement history. Month 1 is the most recent."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": _EXAMPLE})

    LIMIT_BAL: float = Field(gt=0, description="Credit limit")
    PAY_1: int = Field(ge=-2, le=9, description=_PAY)
    PAY_2: int = Field(ge=-2, le=9)
    PAY_3: int = Field(ge=-2, le=9)
    PAY_4: int = Field(ge=-2, le=9)
    PAY_5: int = Field(ge=-2, le=9)
    PAY_6: int = Field(ge=-2, le=9)
    BILL_AMT1: float = Field(description="Statement balance (negative = credit balance)")
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(ge=0, description="Amount paid")
    PAY_AMT2: float = Field(ge=0)
    PAY_AMT3: float = Field(ge=0)
    PAY_AMT4: float = Field(ge=0)
    PAY_AMT5: float = Field(ge=0)
    PAY_AMT6: float = Field(ge=0)


class Reason(BaseModel):
    feature: str
    description: str
    value: float
    contribution: float = Field(description="Push towards default, in log-odds (TreeSHAP)")


class Score(BaseModel):
    probability_of_default: float
    decision: Literal["approve", "decline"]
    reasons: list[Reason]


class ScoreResponse(Score):
    model_version: str
    threshold: float


class BatchRequest(BaseModel):
    applicants: list[Applicant] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    model_version: str
    threshold: float
    results: list[Score]


def _frame(applicants: list[Applicant]) -> pd.DataFrame:
    return pd.DataFrame([a.model_dump() for a in applicants])


def create_app(model: CreditModel | None = None) -> FastAPI:
    """App factory. Tests pass a model in; the server loads MODEL_PATH at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = model or CreditModel.load(os.environ.get("MODEL_PATH", "artifacts/model"))
        yield

    app = FastAPI(title="Credit risk scoring", version=__version__, lifespan=lifespan)

    def current(request: Request) -> CreditModel:
        return request.app.state.model

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "model_version": current(request).version}

    @app.get("/model")
    def model_info(request: Request) -> dict:
        m = current(request)
        keys = ("version", "trained_at", "threshold", "cost_fn", "cost_fp", "features", "metrics")
        return {k: m.metadata.get(k) for k in keys}

    @app.post("/score", response_model=ScoreResponse)
    def score(applicant: Applicant, request: Request, reasons: int = Query(3, ge=0, le=10)) -> dict:
        m = current(request)
        result = m.score(_frame([applicant]), top_k=reasons)[0]
        return {"model_version": m.version, "threshold": m.threshold, **result}

    @app.post("/score/batch", response_model=BatchResponse)
    def score_batch(body: BatchRequest, request: Request, reasons: int = Query(3, ge=0, le=10)) -> dict:
        m = current(request)
        return {"model_version": m.version, "threshold": m.threshold, "results": m.score(_frame(body.applicants), top_k=reasons)}

    return app


app = create_app()
