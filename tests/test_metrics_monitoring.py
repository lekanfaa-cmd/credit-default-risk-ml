import numpy as np
import pandas as pd

from creditrisk.metrics import (
    best_threshold,
    decision_cost,
    gains_table,
    ks_statistic,
    operating_point,
    threshold_curve,
)
from creditrisk.monitoring import psi, subgroup_report


def test_ks_perfect_and_random():
    y = np.array([0] * 50 + [1] * 50)
    assert ks_statistic(y, y.astype(float)) == 1.0
    rng = np.random.default_rng(0)
    assert ks_statistic(y, rng.random(100)) < 0.35


def test_decision_cost_hand_calculated():
    y = np.array([1, 0, 1, 0])
    reject = np.array([False, True, True, False])
    loan = np.array([1000, 2000, 3000, 4000])
    # approved defaulter #0: 0.6*1000 = 600 ; rejected good #1: 0.1*2000 = 200
    assert decision_cost(y, reject, loan, lgd=0.6, margin=0.1) == 800


def test_best_threshold_reduces_cost_vs_extremes():
    rng = np.random.default_rng(1)
    y = (rng.random(4000) < 0.12).astype(int)
    p = np.clip(0.1 + 0.5 * y + rng.normal(0, 0.12, 4000), 0.001, 0.999)
    loan = np.full(4000, 10000.0)
    curve = threshold_curve(y, p, loan, 0.6, 0.1)
    t = best_threshold(curve)
    cost_best = curve.loc[curve.threshold == t, "cost"].iloc[0]
    assert cost_best < decision_cost(y, np.zeros(4000, bool), loan, 0.6, 0.1)
    assert cost_best < decision_cost(y, np.ones(4000, bool), loan, 0.6, 0.1)


def test_operating_point_counts_add_up():
    y = np.array([1, 0, 0, 1, 0])
    p = np.array([0.9, 0.2, 0.7, 0.1, 0.05])
    op = operating_point(y, p, 0.5)
    assert op["tp"] + op["fp"] + op["fn"] + op["tn"] == 5
    assert op["tp"] == 1 and op["fp"] == 1 and op["fn"] == 1


def test_gains_monotone_and_ends_at_one():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 1000)
    g = gains_table(y, rng.random(1000))
    assert g["cum_capture"].is_monotonic_increasing
    assert abs(g["cum_capture"].iloc[-1] - 1.0) < 1e-9


def test_psi_zero_for_same_and_positive_for_shift():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) < 1e-6
    assert psi(a, rng.normal(1.0, 1, 5000)) > 0.25


def test_subgroup_report_flags_disparity():
    rng = np.random.default_rng(4)
    n = 4000
    g = rng.choice(["a", "b"], n)
    p = np.where(g == "a", 0.05, 0.30) + rng.normal(0, 0.01, n)
    df = pd.DataFrame({"grp": g, "y": (rng.random(n) < p).astype(int)})
    rep = subgroup_report(df, "y", p, threshold=0.2, group_col="grp")
    assert rep.loc[rep.group == "b", "flag"].iloc[0]
    assert not rep.loc[rep.group == "a", "flag"].iloc[0]
