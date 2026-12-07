"""All figures used in the README / model card. Matplotlib only (Agg backend, headless-safe)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
C = {"main": "#1f6feb", "alt": "#d1242f", "grey": "#6e7781", "good": "#2da44e"}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def eda(df: pd.DataFrame, target: str, date_col: str, out: Path):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    monthly = df.set_index(date_col)[target].resample("QE").mean()
    ax[0, 0].plot(monthly.index, monthly.values * 100, marker="o", color=C["alt"])
    ax[0, 0].set(title="Default rate by quarter (macro-stress drift late in period)", ylabel="%")
    bands = df.groupby(pd.cut(df["credit_score"], [299, 580, 640, 700, 760, 851]), observed=True)[target].mean() * 100
    ax[0, 1].bar([str(i) for i in bands.index], bands.values, color=C["main"])
    ax[0, 1].set(title="Default rate by credit-score band", ylabel="%")
    ax[0, 1].tick_params(axis="x", rotation=25)
    ax[1, 0].hist(np.log10(df["annual_income"].dropna()), bins=40, color=C["grey"])
    ax[1, 0].set(title="log10 annual income (right-skewed raw)", xlabel="log10(income)")
    miss = df.isna().mean().sort_values(ascending=False).head(6) * 100
    ax[1, 1].barh(miss.index[::-1], miss.values[::-1], color=C["alt"])
    ax[1, 1].set(title="Missing values (%)")
    _save(fig, out)


def model_comparison(table: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    t = table.sort_values("cv_pr_auc")
    ax.barh(t["model"], t["cv_pr_auc"], xerr=t["cv_pr_auc_std"], color=C["main"], capsize=3)
    ax.set(title="Model selection: 3-fold CV PR-AUC on training window", xlabel="PR-AUC")
    _save(fig, out)


def roc_pr(y, p, ci: dict, out: Path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, color=C["main"], label=f"AUC CI {ci['roc_auc'][0]:.3f}-{ci['roc_auc'][1]:.3f}")
    ax[0].plot([0, 1], [0, 1], "--", color=C["grey"])
    ax[0].set(title="ROC (held-out future period)", xlabel="False positive rate", ylabel="True positive rate")
    ax[0].legend(loc="lower right")
    pr, rc, _ = precision_recall_curve(y, p)
    ax[1].plot(rc, pr, color=C["alt"], label=f"PR-AUC CI {ci['pr_auc'][0]:.3f}-{ci['pr_auc'][1]:.3f}")
    ax[1].axhline(np.mean(y), ls="--", color=C["grey"], label="base rate")
    ax[1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
    ax[1].legend()
    _save(fig, out)


def calibration(y, p_raw, p_cal, out: Path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for p, lab, col in [(p_raw, "uncalibrated", C["grey"]), (p_cal, "deployed model", C["main"])]:
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=lab, color=col)
    ax.plot([0, 0.5], [0, 0.5], "--", color="k", alpha=0.4)
    ax.set(title="Reliability diagram (test)", xlabel="Mean predicted PD", ylabel="Observed default rate")
    ax.legend()
    _save(fig, out)


def cost_threshold(curve: pd.DataFrame, chosen: float, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve["threshold"], curve["cost"] / 1e6, color=C["main"])
    ax.axvline(chosen, color=C["alt"], ls="--", label=f"chosen threshold = {chosen:.3f}")
    ax.set(title="Expected loss vs. reject threshold (test)", xlabel="Reject if PD >=", ylabel="Total cost ($M)")
    ax.legend()
    _save(fig, out)


def cumulative_gain(gains: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    x = np.r_[0, gains["decile"].astype(int) * 10]
    ax.plot(x, np.r_[0, gains["cum_capture"] * 100], marker="o", color=C["main"], label="model")
    ax.plot([0, 100], [0, 100], "--", color=C["grey"], label="random")
    ax.set(title="Cumulative gains (test)", xlabel="% of applicants (riskiest first)", ylabel="% of defaults captured")
    ax.legend()
    _save(fig, out)


def importance(imp: pd.DataFrame, out: Path, top: int = 15):
    t = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(t["feature"], t["importance_mean"], xerr=t["importance_std"], color=C["main"], capsize=2)
    ax.set(title="Permutation importance (drop in PR-AUC, test)", xlabel="Mean decrease in PR-AUC")
    _save(fig, out)


def psi_chart(drift: pd.DataFrame, alert: float, out: Path, top: int = 12):
    t = drift.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(t["feature"], t["psi"], color=np.where(t["psi"] > alert, C["alt"], C["good"]))
    ax.axvline(alert, ls="--", color="k", alpha=0.5)
    ax.set(title="Feature drift: train vs test (PSI)", xlabel="PSI")
    _save(fig, out)


def subgroup_chart(sub: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = sub["attribute"] + ": " + sub["group"]
    ax.barh(labels[::-1], sub["adverse_impact_ratio"][::-1],
            color=np.where(sub["flag"][::-1], C["alt"], C["good"]))
    ax.axvline(0.8, ls="--", color="k", alpha=0.5)
    ax.set(title="Approval-rate parity (ratio to best group; 0.80 = screening floor)", xlim=(0, 1.05))
    _save(fig, out)
