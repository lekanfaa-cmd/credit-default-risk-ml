"""Candidate model definitions and hyper-parameter search spaces."""
from __future__ import annotations

from scipy.stats import loguniform, randint
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import build_preprocessor


def make_estimator(name: str, seed: int):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic_regression":
        return LogisticRegression(max_iter=3000, solver="lbfgs")
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed
        )
    raise ValueError(f"Unknown model '{name}'")


def search_space(name: str) -> dict:
    if name == "logistic_regression":
        return {"clf__C": loguniform(1e-3, 1e2)}
    if name == "random_forest":
        return {
            "clf__n_estimators": randint(150, 300),
            "clf__max_depth": [6, 8, 12, None],
            "clf__min_samples_leaf": randint(10, 60),
            "clf__max_features": ["sqrt", 0.5],
        }
    if name == "hist_gradient_boosting":
        return {
            "clf__learning_rate": loguniform(0.02, 0.2),
            "clf__max_iter": randint(150, 500),
            "clf__max_leaf_nodes": randint(8, 40),
            "clf__min_samples_leaf": randint(20, 150),
            "clf__l2_regularization": loguniform(1e-3, 10),
            "clf__max_depth": [None, 4, 6, 8],
        }
    return {}


def build_pipeline(name: str, seed: int = 42, engineered: bool = True) -> Pipeline:
    return Pipeline(
        [("prep", build_preprocessor(engineered)), ("clf", make_estimator(name, seed))]
    )
