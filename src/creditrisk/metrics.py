"""Evaluation metrics, business-cost threshold selection and bootstrap intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov separation between defaulters and non-defaulters (credit-risk standard)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def ranking_and_calibration(y_true, y_prob) -> dict:
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "gini": float(2 * roc_auc_score(y_true, y_prob) - 1),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "ks": ks_statistic(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "base_rate": float(np.mean(y_true)),
        "mean_predicted": float(np.mean(y_prob)),
    }


def decision_cost(y_true, reject: np.ndarray, loan_amount, lgd: float, margin: float) -> float:
    """Total money lost: approved defaulters lose LGD*amount; rejected good loans forgo margin*amount."""
    y_true, reject, loan_amount = map(np.asarray, (y_true, reject, loan_amount))
    missed_default = (y_true == 1) & (~reject)
    lost_business = (y_true == 0) & reject
    return float((lgd * loan_amount[missed_default]).sum() + (margin * loan_amount[lost_business]).sum())


def threshold_curve(y_true, y_prob, loan_amount, lgd, margin, grid=None) -> pd.DataFrame:
    grid = np.linspace(0.02, 0.60, 117) if grid is None else grid
    rows = []
    for t in grid:
        reject = np.asarray(y_prob) >= t
        rows.append(
            {
                "threshold": float(t),
                "cost": decision_cost(y_true, reject, loan_amount, lgd, margin),
                "reject_rate": float(reject.mean()),
            }
        )
    return pd.DataFrame(rows)


def best_threshold(curve: pd.DataFrame) -> float:
    return float(curve.loc[curve["cost"].idxmin(), "threshold"])


def operating_point(y_true, y_prob, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    reject = np.asarray(y_prob) >= threshold
    approved = ~reject
    tp = int(((y_true == 1) & reject).sum())
    fp = int(((y_true == 0) & reject).sum())
    fn = int(((y_true == 1) & approved).sum())
    tn = int(((y_true == 0) & approved).sum())
    return {
        "threshold": float(threshold),
        "approval_rate": float(approved.mean()),
        "bad_rate_among_approved": float(fn / max(approved.sum(), 1)),
        "default_recall": float(tp / max(tp + fn, 1)),
        "reject_precision": float(tp / max(tp + fp, 1)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def bootstrap_ci(y_true, y_prob, n_boot: int = 500, seed: int = 0, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    n = len(y_true)
    out = {"roc_auc": [], "pr_auc": [], "ks": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        out["roc_auc"].append(roc_auc_score(y_true[idx], y_prob[idx]))
        out["pr_auc"].append(average_precision_score(y_true[idx], y_prob[idx]))
        out["ks"].append(ks_statistic(y_true[idx], y_prob[idx]))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] for k, v in out.items()}


def gains_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Decile table: how much default is captured by the riskiest x% of applicants."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), n_bins, labels=range(1, n_bins + 1))
    g = df.groupby("decile", observed=True).agg(n=("y", "size"), defaults=("y", "sum"), avg_pred=("p", "mean"))
    g["default_rate"] = g["defaults"] / g["n"]
    g["cum_capture"] = g["defaults"].cumsum() / g["defaults"].sum()
    g["lift"] = g["default_rate"] / df["y"].mean()
    return g.reset_index()
