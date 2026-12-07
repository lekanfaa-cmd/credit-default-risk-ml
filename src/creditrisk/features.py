"""Feature engineering as a scikit-learn transformer (so it is fitted/applied inside the
pipeline and can never leak information from validation or test data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import schema as S

NO_DELINQUENCY_SENTINEL = 120  # "no delinquency on file" == very long time since last one


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, deterministic domain features. Safe against zero/NaN denominators."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        monthly_income = X["annual_income"].astype(float) / 12.0
        monthly_income = monthly_income.where(monthly_income > 0)

        X["debt_to_income"] = (X["existing_monthly_debt"] + X["installment"]) / monthly_income
        X["loan_to_income"] = X["loan_amount"] / (monthly_income * 12.0)
        X["payment_to_income"] = X["installment"] / monthly_income
        X["log_income"] = np.log1p(X["annual_income"].astype(float))
        X["log_loan_amount"] = np.log1p(X["loan_amount"].astype(float))
        X["has_delinquency"] = (X["delinquencies_2y"] > 0).astype(int)
        X["utilization_x_dti"] = X["credit_utilization"] * X["debt_to_income"]

        # Structural missingness: NaN here means "never delinquent", not "unknown".
        X["months_since_last_delinquency"] = X["months_since_last_delinquency"].fillna(NO_DELINQUENCY_SENTINEL)
        return X.replace([np.inf, -np.inf], np.nan)


def build_preprocessor(engineered: bool = True) -> Pipeline:
    numeric = S.NUMERIC_RAW + (S.ENGINEERED if engineered else [])
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    cat_pipe = OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)
    ct = ColumnTransformer(
        [("num", num_pipe, numeric), ("cat", cat_pipe, S.CATEGORICAL)],
        remainder="drop",  # drops audit-only columns (age, region), IDs, dates
    )
    return Pipeline([("engineer", FeatureEngineer()), ("columns", ct)])
