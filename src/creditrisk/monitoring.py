"""Data-drift and fairness monitoring utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index. <0.10 stable, 0.10-0.25 moderate shift, >0.25 major shift."""
    expected = pd.Series(expected).dropna().to_numpy()
    actual = pd.Series(actual).dropna().to_numpy()
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(train: pd.DataFrame, other: pd.DataFrame, columns: list[str], alert: float = 0.20) -> pd.DataFrame:
    rows = [{"feature": c, "psi": psi(train[c], other[c])} for c in columns]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    out["alert"] = out["psi"] > alert
    return out


def subgroup_report(
    df: pd.DataFrame, y_true_col: str, prob: np.ndarray, threshold: float, group_col: str, floor: float = 0.80
) -> pd.DataFrame:
    """Per-group discrimination, calibration and approval rate, plus adverse-impact ratio
    (group approval rate / highest group approval rate). Screening heuristic, not legal advice."""
    d = df[[group_col, y_true_col]].copy()
    d["p"] = prob
    d["approved"] = d["p"] < threshold
    rows = []
    for g, sub in d.groupby(group_col, observed=True):
        auc = roc_auc_score(sub[y_true_col], sub["p"]) if sub[y_true_col].nunique() > 1 else np.nan
        rows.append(
            {
                "group": str(g),
                "n": len(sub),
                "actual_default_rate": sub[y_true_col].mean(),
                "mean_predicted": sub["p"].mean(),
                "auc": auc,
                "approval_rate": sub["approved"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["adverse_impact_ratio"] = out["approval_rate"] / out["approval_rate"].max()
    out["flag"] = out["adverse_impact_ratio"] < floor
    out.insert(0, "attribute", group_col)
    return out
