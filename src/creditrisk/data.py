"""Synthetic loan-application generator.

No public credit dataset can be downloaded in every environment, so the project ships a
reproducible generator with realistic structure: skewed incomes, correlated risk factors,
structural + random missingness, non-linear effects, an interaction term, class imbalance
and a late-period macro-stress shift (so a chronological test set is genuinely harder than
a random one).  Everything is driven by a seed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema as S
from .config import load_config

REGIONS = ["North", "South", "East", "West", "Central"]
EDUCATION = ["high_school", "bachelors", "masters", "phd"]
HOME = ["rent", "mortgage", "own"]
PURPOSE = ["debt_consolidation", "home_improvement", "auto", "business", "education", "medical"]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _solve_intercept(z: np.ndarray, target_rate: float) -> float:
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(z + mid).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def generate_dataset(n_samples: int = 30000, seed: int = 42, target_rate: float = 0.12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_samples

    day_offset = rng.integers(0, 3 * 365, n)
    period = day_offset / (3 * 365)
    application_date = pd.Timestamp("2022-01-01") + pd.to_timedelta(day_offset, unit="D")

    age = np.clip(rng.normal(40, 11, n), 21, 75).round()
    region = rng.choice(REGIONS, n, p=[0.22, 0.25, 0.18, 0.20, 0.15])
    education = rng.choice(EDUCATION, n, p=[0.35, 0.42, 0.18, 0.05])
    edu_boost = pd.Series(education).map(
        {"high_school": 0.0, "bachelors": 0.15, "masters": 0.30, "phd": 0.40}
    ).to_numpy()

    employment_years = np.minimum(rng.gamma(2.0, 4.0, n), age - 18).round(1)
    income = np.exp(rng.normal(np.log(42000) + 0.025 * employment_years + edu_boost, 0.45)).round(-2)
    home = rng.choice(HOME, n, p=[0.42, 0.40, 0.18])
    purpose = rng.choice(PURPOSE, n, p=[0.32, 0.16, 0.18, 0.10, 0.12, 0.12])

    credit_score = np.clip(
        rng.normal(660 + 25 * np.log(income / 42000) + 0.8 * employment_years, 65), 300, 850
    ).round()
    loan_amount = np.clip(income * rng.uniform(0.04, 0.55, n), 1000, 75000).round(-1)
    term = rng.choice([12, 24, 36, 48, 60], n, p=[0.10, 0.20, 0.35, 0.15, 0.20])
    rate = np.clip(4.5 + (800 - credit_score) / 32 + 0.015 * term + rng.normal(0, 0.8, n), 3, 32).round(2)
    r = rate / 1200
    installment = (loan_amount * r / (1 - (1 + r) ** (-term))).round(2)

    n_lines = rng.poisson(7, n) + 1
    util = np.clip(rng.beta(2, 3, n) + (700 - credit_score) / 1500, 0.0, 1.0).round(3)
    delinq = rng.poisson(0.35 * np.exp(-(credit_score - 660) / 90))
    months_since = np.where(delinq > 0, rng.integers(1, 60, n), np.nan)
    inquiries = rng.poisson(1.0 + 1.5 * (credit_score < 600))
    existing_debt = (income / 12 * rng.beta(2, 7, n)).round(2)
    dti = (existing_debt + installment) / (income / 12)

    z = (
        -0.011 * (credit_score - 660)
        + 3.0 * (dti - 0.30)
        + 4.0 * np.clip(dti - 0.50, 0, None)          # non-linear: stress above 50% DTI
        + 1.3 * (util - 0.4)
        + 2.5 * (util - 0.4) * (dti - 0.3)             # interaction
        + 0.40 * delinq
        + 0.10 * inquiries
        - 0.02 * employment_years
        + 0.50 * (purpose == "business")
        + 0.30 * (purpose == "medical")
        - 0.35 * (home == "own")
        + 0.15 * (home == "rent")
        + 0.25 * (term >= 48)
        + 0.30 * (period > 0.70)                       # late-period macro stress (drift)
        + rng.normal(0, 0.6, n)                        # irreducible noise
    )
    p = _sigmoid(z + _solve_intercept(z, target_rate))
    default = (rng.random(n) < p).astype(int)

    df = pd.DataFrame(
        {
            S.ID_COL: [f"A{i:07d}" for i in range(1, n + 1)],
            S.DATE_COL: application_date,
            "age": age,
            "region": region,
            "annual_income": income,
            "employment_years": employment_years,
            "education": education,
            "home_ownership": home,
            "loan_amount": loan_amount,
            "term_months": term,
            "loan_purpose": purpose,
            "interest_rate": rate,
            "installment": installment,
            "credit_score": credit_score,
            "num_credit_lines": n_lines,
            "credit_utilization": util,
            "delinquencies_2y": delinq,
            "months_since_last_delinquency": months_since,
            "inquiries_6m": inquiries,
            "existing_monthly_debt": existing_debt,
            S.TARGET: default,
        }
    )

    # Random missingness injected AFTER the label is generated (as in real data capture).
    for col, frac in [("annual_income", 0.03), ("employment_years", 0.05), ("credit_utilization", 0.02)]:
        df.loc[rng.random(n) < frac, col] = np.nan

    return df.sort_values(S.DATE_COL).reset_index(drop=True)[S.ALL_COLUMNS]


def validate(df: pd.DataFrame) -> None:
    """Fail fast on schema/range problems before any modelling happens."""
    missing = set(S.ALL_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[S.ID_COL].duplicated().any():
        raise ValueError("Duplicate applicant_id values found")
    if not set(df[S.TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary")
    if (df["credit_score"].dropna().between(300, 850) == False).any():  # noqa: E712
        raise ValueError("credit_score out of range")
    if (df["loan_amount"] <= 0).any():
        raise ValueError("loan_amount must be positive")


def load_or_create(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["_root"]) / cfg["data"]["path"]
    if cfg["_quick"] or not path.exists():
        df = generate_dataset(cfg["data"]["n_samples"], cfg["seed"], cfg["data"]["target_rate"])
        if not cfg["_quick"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path, parse_dates=[S.DATE_COL])
    validate(df)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic loan dataset")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = load_config(quick=a.quick)
    df = generate_dataset(cfg["data"]["n_samples"], cfg["seed"], cfg["data"]["target_rate"])
    validate(df)
    out = Path(a.out) if a.out else Path(cfg["_root"]) / cfg["data"]["path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}  (default rate {df[S.TARGET].mean():.2%})")


if __name__ == "__main__":
    main()
