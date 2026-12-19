"""DSR variance variants, clustering, Wilson intervals and planted worlds."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import metrics  # noqa: E402
from aba.evaluate import admission, dsr_variants, screen_admission, screen_series  # noqa: E402
from aba.worlds import plant, sign_flip  # noqa: E402


def trials_frame(n=180, k=8, seed=0, mean=0.004):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({j: rng.normal(mean, 0.02, n) for j in range(1, k + 1)}, index=range(1, n + 1))


def design_frame(n=180, k=30, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.03, (n, k)), columns=[f"c{i}" for i in range(k)])


def near_copies(base: pd.Series, n: int, seed: int) -> list[pd.Series]:
    rng = np.random.default_rng(seed)
    return [base + rng.normal(0, 1e-4, len(base)) for _ in range(n)]


def test_clusters_pick_one_trial_per_group_of_near_duplicates():
    rng = np.random.default_rng(3)
    a, b, c = (pd.Series(rng.normal(0, 0.02, 180)) for _ in range(3))
    groups = {"a": near_copies(a, 3, 1), "b": near_copies(b, 2, 2), "c": [c]}
    cols = {f"{g}{i}": s for g, members in groups.items() for i, s in enumerate(members)}
    reps = metrics.cluster_representatives(pd.DataFrame(cols))
    assert sorted(r[0] for r in reps) == ["a", "b", "c"]


def test_clusters_keep_independent_trials_apart():
    reps = metrics.cluster_representatives(trials_frame(k=6))
    assert len(reps) == 6


def test_wilson_interval_known_values():
    lo, hi = metrics.wilson_interval(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    lo, hi = metrics.wilson_interval(0, 48)
    assert lo == 0.0 and hi == pytest.approx(0.0741, abs=1e-4)


def test_v0_reproduces_the_published_rules():
    trials, design = trials_frame(), design_frame()
    out = dsr_variants(trials, 2, screen=screen_series(design))
    base, scr = admission(trials, 2), screen_admission(trials, 2, design)
    assert out["proposed"]["v0_nominal"]["dsr"] == base["dsr_nominal"]
    assert out["proposed"]["v0_effective"]["dsr"] == base["dsr_effective"]
    assert out["with_screen"]["v0_nominal"]["dsr"] == scr["dsr_screen_nominal"]
    assert out["with_screen"]["v0_effective"]["dsr"] == scr["dsr_screen_effective"]


def test_screen_counts_each_factor_in_excess_of_the_equal_weighted_benchmark():
    trials, design = trials_frame(), design_frame()
    excess = design.sub(design.mean(axis=1), axis=0)
    excess.index = trials.index
    both = pd.concat([trials, excess], axis=1)
    srs = both.apply(metrics.sharpe)
    expected = metrics.deflated_sharpe(trials[2], len(srs), float(srs.var()))
    out = dsr_variants(trials, 2, screen=screen_series(design))
    assert out["with_screen"]["v0_nominal"]["n"] == trials.shape[1] + design.shape[1]
    assert out["with_screen"]["v0_nominal"]["dsr"] == round(expected, 4)


def test_a_single_trial_counts_as_one_effective_trial():
    trials = trials_frame(k=1)
    out = dsr_variants(trials, 1)["proposed"]
    assert out["v0_effective"]["n"] == 1.0
    assert out["v0_effective"]["dsr"] == round(metrics.deflated_sharpe(trials[1], 1, 0.0), 4)


def test_variance_floor_only_binds_above_the_trials_variance():
    trials = trials_frame()
    own = float(trials.apply(metrics.sharpe).var())
    low = dsr_variants(trials, 1, floor_var=own / 10)["proposed"]
    high = dsr_variants(trials, 1, floor_var=own * 10)["proposed"]
    assert low["v1_nominal"]["dsr"] == low["v0_nominal"]["dsr"]
    assert high["v1_nominal"]["var_sr"] == pytest.approx(own * 10)
    assert high["v1_nominal"]["dsr"] < high["v0_nominal"]["dsr"]


def test_without_a_floor_v1_gives_no_decision():
    out = dsr_variants(trials_frame(), 1)["proposed"]
    assert out["v1_nominal"]["admit"] is None and out["v1_effective"]["admit"] is None


def test_duplicated_trials_count_once_under_clusters():
    base = trials_frame(k=1)[1]
    trials = pd.DataFrame({j: s for j, s in enumerate(near_copies(base, 40, 5), start=1)})
    v2 = dsr_variants(trials, 1)["proposed"]["v2_clusters"]
    assert v2["n"] == 1
    assert v2["dsr"] == round(metrics.deflated_sharpe(trials[1], 1, 0.0), 4)


def test_null_floor_is_one_over_months():
    base = trials_frame(k=1)[1]
    trials = pd.DataFrame({j: s for j, s in enumerate(near_copies(base, 10, 6), start=1)})
    v3 = dsr_variants(trials, 1)["proposed"]["v3_nominal"]
    assert v3["var_sr"] == pytest.approx(1 / 180)


def panel_with_means(n=180, k=6, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.01, 0.03, (n, k)), columns=[f"f{i}" for i in range(k)])


def annual_sr(x: pd.Series) -> float:
    return metrics.annualised(metrics.sharpe(x))


def test_plant_leaves_other_factors_unchanged():
    world = sign_flip(panel_with_means(), 11)
    planted = plant(world, 11, 1.0)
    others = [c for c in world.columns if c != planted.factor]
    pd.testing.assert_frame_equal(planted.panel[others], world[others])
    assert planted.factor in world.columns


def test_plant_adds_exactly_the_target_sharpe_ratio():
    world = sign_flip(panel_with_means(), 12)
    planted = plant(world, 12, 0.5)
    gain = annual_sr(planted.panel[planted.factor]) - annual_sr(world[planted.factor])
    assert gain == pytest.approx(0.5, abs=1e-9)


def test_planted_sharpe_ratio_equals_target_in_expectation():
    base = panel_with_means()
    srs = []
    for seed in range(400):
        planted = plant(sign_flip(base, seed), seed, 1.0)
        srs.append(annual_sr(planted.panel[planted.factor]))
    assert np.mean(srs) == pytest.approx(1.0, abs=0.05)


def test_plant_skips_factors_with_missing_months():
    base = panel_with_means()
    base.loc[:30, ["f0", "f1", "f2", "f3", "f4"]] = np.nan
    assert {plant(sign_flip(base, s), s, 1.0).factor for s in range(50)} == {"f5"}


def test_sign_flip_of_a_truncated_panel_matches_the_truncated_flip():
    p = panel_with_means(n=432)
    for seed in (1, 10_001, 5_111_001):
        pd.testing.assert_frame_equal(sign_flip(p, seed).iloc[:240], sign_flip(p.iloc[:240], seed))
