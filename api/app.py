"""Minimal production-style scoring service.

    uvicorn api.app:app --host 0.0.0.0 --port 8000
    curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @sample_request.json
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from creditrisk.predict import Scorer  # noqa: E402

app = FastAPI(title="Credit Default Risk API", version="1.0.0")
_scorer: Optional[Scorer] = None


def scorer() -> Scorer:
    global _scorer
    if _scorer is None:
        _scorer = Scorer()
    return _scorer


class Application(BaseModel):
    annual_income: Optional[float] = Field(None, ge=0)
    employment_years: Optional[float] = Field(None, ge=0)
    loan_amount: float = Field(..., gt=0)
    term_months: int = Field(..., ge=1, le=120)
    interest_rate: float = Field(..., ge=0, le=100)
    installment: float = Field(..., ge=0)
    credit_score: float = Field(..., ge=300, le=850)
    num_credit_lines: int = Field(..., ge=0)
    credit_utilization: Optional[float] = Field(None, ge=0, le=1.5)
    delinquencies_2y: int = Field(..., ge=0)
    months_since_last_delinquency: Optional[float] = Field(None, ge=0)
    inquiries_6m: int = Field(..., ge=0)
    existing_monthly_debt: float = Field(..., ge=0)
    education: str
    home_ownership: str
    loan_purpose: str


@app.get("/health")
def health():
    s = scorer()
    return {"status": "ok", "model_family": s.meta["model_family"], "model_version": s.meta["model_version"]}


@app.post("/predict")
def predict(app_in: Application):
    s = scorer()
    out = s.score(pd.DataFrame([app_in.model_dump()])).iloc[0]
    return {
        "probability_of_default": float(out["probability_of_default"]),
        "decision": out["decision"],
        "risk_band": out["risk_band"],
        "threshold": s.threshold,
        "model_version": s.meta["model_version"],
    }
