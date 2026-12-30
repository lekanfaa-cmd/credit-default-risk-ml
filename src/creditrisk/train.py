"""End-to-end training, selection, calibration, evaluation and reporting.

    python -m creditrisk.train            # full run
    python -m creditrisk.train --quick    # small/fast run used by CI

Design choices (see README for rationale):
  * chronological train / valid / test split -> evaluates on a *future* period
  * expanding-window time-series CV for model selection (never touches valid/test)
  * isotonic calibration fitted on the first half of the validation window
  * cost-optimal approval threshold chosen on the second half of the validation window
  * every reported number comes from the untouched test window
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score

from . import __version__, plots
from . import schema as S
from .config import load_config
from .data import load_or_create
from .metrics import (
    best_threshold,
    bootstrap_ci,
    decision_cost,
    gains_table,
    operating_point,
    ranking_and_calibration,
    threshold_curve,
)
from .models import build_pipeline, search_space
from .monitoring import drift_report, psi, subgroup_report

log = logging.getLogger("creditrisk")


def chronological_split(df: pd.DataFrame, train_frac: float, valid_frac: float):
    df = df.sort_values(S.DATE_COL).reset_index(drop=True)
    n = len(df)
    i1, i2 = int(n * train_frac), int(n * (train_frac + valid_frac))
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _fingerprint(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()[:16]


def select_model(train: pd.DataFrame, cfg: dict):
    """Randomised search per candidate using expanding-window CV. Returns table + fitted searches."""
    X, y = train[S.MODEL_INPUTS], train[S.TARGET]
    cv = TimeSeriesSplit(n_splits=cfg["cv"]["folds"])
    seed, scoring = cfg["seed"], cfg["cv"]["scoring"]

    rows, fitted = [], {}
    base = build_pipeline("dummy", seed)
    sc = cross_val_score(base, X, y, cv=cv, scoring=scoring)
    rows.append({"model": "dummy_prior", "cv_pr_auc": sc.mean(), "cv_pr_auc_std": sc.std(), "best_params": "{}"})

    for name in cfg["cv"]["models"]:
        t0 = time.time()
        n_iter = min(cfg["cv"]["n_iter"], 8) if name == "logistic_regression" else cfg["cv"]["n_iter"]
        search = RandomizedSearchCV(
            build_pipeline(name, seed), search_space(name), n_iter=n_iter, cv=cv,
            scoring=scoring, random_state=seed, n_jobs=1, refit=True,
        )
        search.fit(X, y)
        i = search.best_index_
        rows.append(
            {
                "model": name,
                "cv_pr_auc": float(search.cv_results_["mean_test_score"][i]),
                "cv_pr_auc_std": float(search.cv_results_["std_test_score"][i]),
                "best_params": json.dumps({k.replace("clf__", ""): v for k, v in search.best_params_.items()},
                                          default=_jsonable),
            }
        )
        fitted[name] = search
        log.info("%-24s CV PR-AUC %.4f (+/- %.4f)  [%.0fs]", name, rows[-1]["cv_pr_auc"],
                 rows[-1]["cv_pr_auc_std"], time.time() - t0)
    table = pd.DataFrame(rows)
    best = table[table["model"].isin(fitted)].sort_values("cv_pr_auc", ascending=False).iloc[0]["model"]
    return table, fitted, best


def run(cfg: dict) -> dict:
    t_start = time.time()
    root = Path(cfg["_root"])
    suffix = "_quick" if cfg["_quick"] else ""
    rep_dir = root / cfg["paths"]["reports"] / suffix.strip("_") if suffix else root / cfg["paths"]["reports"]
    mod_dir = root / cfg["paths"]["models"] / suffix.strip("_") if suffix else root / cfg["paths"]["models"]
    fig_dir = rep_dir / "figures"
    for d in (rep_dir, mod_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    seed = cfg["seed"]
    biz, ev = cfg["business"], cfg["evaluation"]

    # ------------------------------------------------------------------ data
    df = load_or_create(cfg)
    log.info("Loaded %s rows | default rate %.2f%%", f"{len(df):,}", 100 * df[S.TARGET].mean())
    plots.eda(df, S.TARGET, S.DATE_COL, fig_dir / "01_eda.png")

    train, valid, test = chronological_split(df, cfg["split"]["train"], cfg["split"]["valid"])
    half = len(valid) // 2
    calib, thr = valid.iloc[:half], valid.iloc[half:]
    for nm, part in [("train", train), ("calibration", calib), ("threshold", thr), ("test", test)]:
        log.info("%-12s %6d rows  %s -> %s  default %.2f%%", nm, len(part),
                 part[S.DATE_COL].min().date(), part[S.DATE_COL].max().date(), 100 * part[S.TARGET].mean())

    # ------------------------------------------------------------ selection
    comparison, fitted, best_name = select_model(train, cfg)
    best_search = fitted[best_name]
    best_pipe = best_search.best_estimator_
    log.info("Selected model: %s", best_name)

    # test-set score for every candidate, for transparency only (never used to select)
    test_scores = {"dummy_prior": float(test[S.TARGET].mean())}
    for nm, srch in fitted.items():
        test_scores[nm] = float(average_precision_score(test[S.TARGET], srch.predict_proba(test[S.MODEL_INPUTS])[:, 1]))
    comparison["test_pr_auc"] = comparison["model"].map(test_scores)
    comparison["selected"] = comparison["model"] == best_name
    comparison.to_csv(rep_dir / "model_comparison.csv", index=False)
    plots.model_comparison(comparison, fig_dir / "02_model_comparison.png")

    # ----------------------------------------------------------- calibration
    # Calibration is a *choice*, not a given: compare no-op / Platt / isotonic on held-out
    # data (threshold window) and keep whichever gives the lowest Brier score.
    cand = {"none": best_pipe}
    for method in ("sigmoid", "isotonic"):
        cand[method] = CalibratedClassifierCV(FrozenEstimator(best_pipe), method=method).fit(
            calib[S.MODEL_INPUTS], calib[S.TARGET]
        )
    cal_brier = {k: float(brier_score_loss(thr[S.TARGET], m.predict_proba(thr[S.MODEL_INPUTS])[:, 1]))
                 for k, m in cand.items()}
    cal_choice = min(cal_brier, key=cal_brier.get)
    calibrated = cand[cal_choice]
    log.info("Calibration candidates (Brier on threshold window): %s -> %s", cal_brier, cal_choice)

    p_raw = best_pipe.predict_proba(test[S.MODEL_INPUTS])[:, 1]
    p_cal = calibrated.predict_proba(test[S.MODEL_INPUTS])[:, 1]
    p_thr = calibrated.predict_proba(thr[S.MODEL_INPUTS])[:, 1]
    y_test = test[S.TARGET].to_numpy()

    # ------------------------------------------------- cost-optimal threshold
    curve_thr = threshold_curve(thr[S.TARGET], p_thr, thr["loan_amount"], biz["lgd"], biz["margin"])
    threshold = best_threshold(curve_thr)
    curve_test = threshold_curve(y_test, p_cal, test["loan_amount"].to_numpy(), biz["lgd"], biz["margin"])
    curve_test.to_csv(rep_dir / "threshold_curve_test.csv", index=False)
    plots.cost_threshold(curve_test, threshold, fig_dir / "05_cost_vs_threshold.png")

    # --------------------------------------------------------------- metrics
    m_cal = ranking_and_calibration(y_test, p_cal)
    m_raw = ranking_and_calibration(y_test, p_raw)
    ci = bootstrap_ci(y_test, p_cal, ev["n_bootstrap"], seed)
    op = operating_point(y_test, p_cal, threshold)

    loan = test["loan_amount"].to_numpy()
    cost_model = decision_cost(y_test, p_cal >= threshold, loan, biz["lgd"], biz["margin"])
    cost_all = decision_cost(y_test, np.zeros(len(test), bool), loan, biz["lgd"], biz["margin"])
    cost_none = decision_cost(y_test, np.ones(len(test), bool), loan, biz["lgd"], biz["margin"])
    business = {
        "cost_model": cost_model, "cost_approve_everyone": cost_all, "cost_reject_everyone": cost_none,
        "saving_vs_approve_all": cost_all - cost_model,
        "saving_vs_approve_all_pct": 100 * (cost_all - cost_model) / cost_all,
    }

    gains = gains_table(y_test, p_cal)
    gains.to_csv(rep_dir / "gains_table.csv", index=False)
    plots.roc_pr(y_test, p_cal, ci, fig_dir / "03_roc_pr.png")
    plots.calibration(y_test, p_raw, p_cal, fig_dir / "04_calibration.png")
    plots.cumulative_gain(gains, fig_dir / "06_cumulative_gain.png")

    # -------------------------------------------------------- ablation study
    best_params = dict(best_search.best_params_)
    abl = {}
    for label, eng in [("with_engineered_features", True), ("raw_features_only", False)]:
        pipe = build_pipeline(best_name, seed, engineered=eng).set_params(**best_params)
        pipe.fit(train[S.MODEL_INPUTS], train[S.TARGET])
        pp = pipe.predict_proba(test[S.MODEL_INPUTS])[:, 1]
        abl[label] = {"pr_auc": float(average_precision_score(y_test, pp)),
                      "roc_auc": ranking_and_calibration(y_test, pp)["roc_auc"]}
    log.info("Ablation: %s", abl)

    # -------------------------------------------------------- explainability
    rs = np.random.RandomState(seed)
    samp = test.iloc[rs.choice(len(test), min(ev["perm_sample"], len(test)), replace=False)]
    pi = permutation_importance(
        calibrated, samp[S.MODEL_INPUTS], samp[S.TARGET], scoring="average_precision",
        n_repeats=ev["perm_repeats"], random_state=seed, n_jobs=1,
    )
    imp = pd.DataFrame({"feature": S.MODEL_INPUTS, "importance_mean": pi.importances_mean,
                        "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False)
    imp.to_csv(rep_dir / "permutation_importance.csv", index=False)
    plots.importance(imp, fig_dir / "07_permutation_importance.png")

    top_num = [f for f in imp["feature"] if f in S.NUMERIC_RAW][:4]
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, len(top_num), figsize=(3.6 * len(top_num), 3.4), sharey=True)
        PartialDependenceDisplay.from_estimator(
            calibrated, samp[S.MODEL_INPUTS], top_num, kind="average", grid_resolution=20, ax=ax
        )
        fig.suptitle("Partial dependence of predicted default probability (top numeric drivers)")
        fig.tight_layout()
        fig.savefig(fig_dir / "08_partial_dependence.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001 - plotting must never break a training run
        log.warning("Partial dependence skipped: %s", exc)

    # ----------------------------------------------------------- monitoring
    drift = drift_report(train, test, S.NUMERIC_RAW, ev["psi_alert"])
    p_train = calibrated.predict_proba(train[S.MODEL_INPUTS])[:, 1]
    score_psi = psi(p_train, p_cal)
    drift.to_csv(rep_dir / "drift_psi.csv", index=False)
    plots.psi_chart(drift, ev["psi_alert"], fig_dir / "09_feature_drift.png")

    # ------------------------------------------------------------- fairness
    audit = test.copy()
    audit["age_band"] = pd.cut(audit["age"], [20, 30, 40, 50, 60, 80]).astype(str)
    subs = pd.concat(
        [subgroup_report(audit, S.TARGET, p_cal, threshold, g, ev["adverse_impact_floor"])
         for g in ["age_band", "region", "home_ownership"]],
        ignore_index=True,
    )
    subs.to_csv(rep_dir / "subgroup_fairness.csv", index=False)
    plots.subgroup_chart(subs, fig_dir / "10_subgroup_parity.png")

    # ----------------------------------------------------------- persistence
    meta = {
        "model_version": __version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_family": best_name,
        "best_params": {k.replace("clf__", ""): v for k, v in best_params.items()},
        "calibration": cal_choice,
        "calibration_brier_candidates": cal_brier,
        "decision_threshold": threshold,
        "business_assumptions": biz,
        "feature_inputs": S.MODEL_INPUTS,
        "excluded_from_model_audit_only": S.AUDIT_ONLY,
        "train_window": [str(train[S.DATE_COL].min().date()), str(train[S.DATE_COL].max().date())],
        "test_window": [str(test[S.DATE_COL].min().date()), str(test[S.DATE_COL].max().date())],
        "data_fingerprint_train": _fingerprint(train),
        "seed": seed,
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    joblib.dump(calibrated, mod_dir / "credit_model.joblib", compress=3)
    (mod_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2, default=_jsonable))

    results = {
        "n_rows": len(df), "default_rate": float(df[S.TARGET].mean()),
        "split_sizes": {"train": len(train), "calibration": len(calib), "threshold": len(thr), "test": len(test)},
        "selected_model": best_name,
        "test_metrics_calibrated": m_cal, "test_metrics_uncalibrated": m_raw,
        "test_bootstrap_95ci": ci, "operating_point": op, "business": business,
        "ablation": abl, "calibration_choice": cal_choice, "calibration_brier_candidates": cal_brier,
        "score_psi_train_vs_test": score_psi,
        "n_features_drift_alert": int(drift["alert"].sum()),
        "n_subgroup_flags": int(subs["flag"].sum()),
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (rep_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=_jsonable))
    _write_summary(rep_dir / "RESULTS.md", results, comparison, gains, subs, drift)
    log.info("Done in %.0fs | test ROC-AUC %.3f PR-AUC %.3f KS %.3f | saving vs approve-all %.1f%%",
             results["runtime_seconds"], m_cal["roc_auc"], m_cal["pr_auc"], m_cal["ks"],
             business["saving_vs_approve_all_pct"])
    return results


def _write_summary(path: Path, r: dict, comp: pd.DataFrame, gains: pd.DataFrame, subs: pd.DataFrame, drift: pd.DataFrame):
    m, ci, op, b = r["test_metrics_calibrated"], r["test_bootstrap_95ci"], r["operating_point"], r["business"]
    lines = [
        "# Results summary (auto-generated by `creditrisk.train`)", "",
        f"- Rows: {r['n_rows']:,} | base default rate: {r['default_rate']:.2%} | selected model: **{r['selected_model']}**",
        (f"- Test ROC-AUC **{m['roc_auc']:.3f}** (95% CI {ci['roc_auc'][0]:.3f}-{ci['roc_auc'][1]:.3f}), "
         f"Gini {m['gini']:.3f}, PR-AUC **{m['pr_auc']:.3f}** (CI {ci['pr_auc'][0]:.3f}-{ci['pr_auc'][1]:.3f}), "
         f"KS {m['ks']:.3f}"),
        (f"- Calibration choice: **{r['calibration_choice']}** | Brier {m['brier']:.4f} (no calibration {r['test_metrics_uncalibrated']['brier']:.4f}) | "
         f"mean predicted PD {m['mean_predicted']:.2%} vs observed {m['base_rate']:.2%}"),
        (f"- Operating point @ PD >= {op['threshold']:.3f}: approval {op['approval_rate']:.1%}, "
         f"bad rate among approved {op['bad_rate_among_approved']:.2%}, default recall {op['default_recall']:.1%}"),
        (f"- Business: cost ${b['cost_model']:,.0f} vs approve-all ${b['cost_approve_everyone']:,.0f} "
         f"({b['saving_vs_approve_all_pct']:.1f}% lower)"), "",
        "## Model comparison", "", comp.to_markdown(index=False, floatfmt=".4f") if _has_tabulate() else comp.to_string(index=False),
        "", "## Decile gains", "", gains.to_markdown(index=False, floatfmt=".3f") if _has_tabulate() else gains.to_string(index=False),
    ]
    path.write_text("\n".join(lines))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the credit default model")
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true", help="small, fast run (CI smoke test)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    run(load_config(a.config, quick=a.quick))


if __name__ == "__main__":
    main()
