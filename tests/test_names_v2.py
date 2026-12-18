"""Factor-names study: power, multiple-testing, benchmark and recall-control statistics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import names  # noqa: E402


def test_mde_shift_matches_normal_theory():
    null = np.random.default_rng(0).normal(0.0, 0.1, 400_000)
    assert names.mde_shift(null) == pytest.approx((1.6449 + 0.8416) * 0.1, rel=0.01)


def test_permutation_test_reports_power_threshold_above_critical_value():
    rng = np.random.default_rng(4)
    idx = [f"f{i}" for i in range(60)]
    real = pd.Series(rng.normal(size=60), index=idx)
    groups = pd.Series(["post"] * 20 + ["old"] * 40, index=idx)
    res = names.permutation_test([(pd.Series(rng.normal(size=60), index=idx), real)], groups, "post", "old",
                                 n_perm=400)
    assert res["mde80"] > res["null_q95"] > 0


def test_holm_adjusts_in_input_order_and_caps_at_one():
    assert names.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert names.holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])


def test_partial_spearman_removes_shared_label_information():
    rng = np.random.default_rng(5)
    z = pd.Series(rng.normal(size=4000))
    real = z + pd.Series(rng.normal(size=4000))
    knows_label_only = z + pd.Series(rng.normal(size=4000))
    knows_outcome = real + 0.1 * pd.Series(rng.normal(size=4000))
    assert names.spearman(knows_label_only, real) > 0.3
    assert abs(names.partial_spearman(knows_label_only, real, z)) < 0.05
    assert names.partial_spearman(knows_outcome, real, z) > 0.8


def test_split_half_ceiling_tracks_correlation_of_truth_with_realised_sharpe():
    rng = np.random.default_rng(6)
    n_factors, n_months = 150, 180
    true_sr = rng.normal(0.1, 0.08, n_factors)
    returns = pd.DataFrame(true_sr + rng.normal(size=(n_months, n_factors)),
                           columns=[f"f{i:03d}" for i in range(n_factors)])
    realised = pd.Series({c: names.sharpe(returns[c]) for c in returns.columns})
    truth_rho = names.spearman(pd.Series(true_sr, index=returns.columns), realised)
    assert names.split_half_ceiling(returns, n_splits=50)["ceiling"] == pytest.approx(truth_rho, abs=0.1)


def test_split_half_ceiling_is_low_when_factors_do_not_differ():
    rng = np.random.default_rng(7)
    noise = pd.DataFrame(rng.normal(size=(180, 200)), columns=[f"f{i:03d}" for i in range(200)])
    assert names.split_half_ceiling(noise, n_splits=50)["ceiling"] < 0.5


def test_top_k_sharpe_orders_portfolios_and_breaks_ties_by_name():
    rng = np.random.default_rng(8)
    means = np.linspace(-0.01, 0.02, 40)
    cols = [f"f{i:02d}" for i in range(40)]
    returns = pd.DataFrame(means + 0.03 * rng.normal(size=(240, 40)), columns=cols)
    prior = pd.Series(means, index=cols)
    everything = names.annualised(names.sharpe(returns.mean(axis=1)))
    assert names.top_k_sharpe(prior, returns, 10) > everything > names.top_k_sharpe(prior, returns, 10, top=False)
    flat = pd.Series(1.0, index=cols[::-1])
    expected = names.annualised(names.sharpe(returns[cols[:5]].mean(axis=1)))
    assert names.top_k_sharpe(flat, returns, 5) == pytest.approx(expected)


def years(values):
    return pd.Series(values, index=range(1995, 1995 + len(values)), dtype=float)


def test_difference_correlation_sees_market_specific_recall_only():
    rng = np.random.default_rng(9)
    real_a, real_b = years(rng.normal(size=15)), years(rng.normal(size=15))
    recalls_each = names.difference_correlation(real_a + 0.1 * years(rng.normal(size=15)),
                                                real_b + 0.1 * years(rng.normal(size=15)), real_a, real_b)
    assert recalls_each > 0.9
    common = (real_a + real_b) / 2
    assert names.difference_correlation(common, common, real_a, real_b) == 0.0
    assert np.isnan(names.difference_correlation(real_a[:4], real_b[:4], real_a, real_b))


def test_excess_cross_fit_is_zero_for_own_market_recall_and_positive_for_a_common_path():
    rng = np.random.default_rng(10)
    n = 20_000
    common = rng.normal(size=n)
    own = pd.Series(common + rng.normal(size=n))
    other = pd.Series(common + rng.normal(size=n))
    own_recall = own + pd.Series(rng.normal(size=n))
    assert names.excess_cross_fit(own_recall, own, other) == pytest.approx(0.0, abs=0.02)
    common_recall = pd.Series(common + rng.normal(size=n))
    assert names.excess_cross_fit(common_recall, own, other) > 0.2
