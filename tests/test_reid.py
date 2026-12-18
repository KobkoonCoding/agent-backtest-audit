"""Tests for the re-identification module (masking study): sampling, masks, parsing, attacks, scoring."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import reid  # noqa: E402


def synthetic_panels(seed=0, k=20):
    rng = np.random.default_rng(seed)
    names = list(reid.KEY_FACTORS) + sorted(set(reid.DESCRIPTIONS) - set(reid.KEY_FACTORS))[:k - 4]
    out = {}
    for c in reid.MARKETS:
        idx = pd.date_range("1990-01-31", "2025-12-31", freq="ME")
        df = pd.DataFrame(rng.normal(0.004, 0.03, (len(idx), k)), index=idx, columns=names)
        df.iloc[:150, -1] = np.nan  # one factor with a short history
        out[c] = df if c == "deu" else df.loc[:"2009-12-31"]
    return out


@pytest.fixture(scope="module")
def panels():
    return synthetic_panels()


@pytest.fixture(scope="module")
def items(panels):
    return reid.sample_items(panels, seed=7, n_single=8, n_panel=3)


def test_items_stay_in_open_periods_and_are_complete(panels, items):
    for it in items:
        lo, hi = (reid.month(x) for x in reid.OPEN[it.market])
        start = reid.month(it.start)
        assert lo <= start and start + reid.WINDOW - 1 <= hi, it
        assert reid.item_values(it, panels).shape == (60, len(it.factors))


def test_items_include_key_factors_and_valid_choices(items):
    for market in reid.MARKETS:
        singles = [i.factors[0] for i in items if i.market == market and i.kind == "single"]
        assert set(reid.KEY_FACTORS) <= set(singles)
        for it in (i for i in items if i.market == market and i.kind == "panel"):
            assert set(reid.KEY_FACTORS) <= set(it.factors) and len(set(it.factors)) == 10
    for it in items:
        assert len(set(it.choices)) == 5 and it.truth in it.choices


def test_sampling_is_reproducible_and_round_trips(panels, items):
    again = reid.sample_items(panels, seed=7, n_single=8, n_panel=3)
    assert again == items
    assert [reid.Item.from_json(i.to_json()) for i in items] == items


def test_open_panel_refuses_closed_markets(panels):
    with pytest.raises(ValueError):
        reid.open_panel(panels["deu"], "ita")


def test_d0_d1_d2_d3_preserve_what_they_claim():
    rng = np.random.default_rng(1)
    x = np.round(rng.normal(0.5, 4, (60, 10)) + np.linspace(0, 3, 60)[:, None], 2)
    d0, _ = reid.apply_mask(x, "D0", 1)
    np.testing.assert_array_equal(d0, x)
    d1, p1 = reid.apply_mask(x, "D1", 2)
    assert set(p1["signs"]) <= {-1, 1} and 0.5 <= p1["scale"] <= 2
    u1 = reid.utility(x, d1)
    assert u1["sr_abs_change"] < 0.02 and u1["ac1_abs_change"] < 0.01
    assert u1["max_sr_masked"] == pytest.approx(u1["max_sr_orig"], rel=0.02)
    d2, p2 = reid.apply_mask(x, "D2", 3)
    assert sorted(p2["order"]) == [0, 1, 2, 3, 4] and p2["order"] != [0, 1, 2, 3, 4]
    u2 = reid.utility(x, d2)
    assert u2["sr_abs_change"] < 1e-9 and u2["corr_dist"] < 1e-9
    assert u2["ac1_abs_change"] > 0 and u2["tsmom_abs_change"] > 0
    assert u1["abs_corr_dist"] < 0.01 and u1["corr_dist"] > 0.1 and u1["tsmom_abs_change"] < 0.01
    d3, _ = reid.apply_mask(x, "D3", 4)
    u3 = reid.utility(x, d3)
    assert u3["max_sr_masked"] == pytest.approx(u3["max_sr_orig"], rel=0.02)
    assert u3["corr_dist"] > 0.1
    assert abs(np.corrcoef(reid.pc1(x), reid.pc1(d3))[0, 1]) > 0.999
    with pytest.raises(ValueError):
        reid.apply_mask(x[:, :1], "D3", 5)


def test_d2_blocks_are_whole_years():
    x = np.arange(60, dtype=float)[:, None]
    d2, p = reid.apply_mask(x, "D2", 9)
    for i, b in enumerate(p["order"]):
        np.testing.assert_array_equal(d2[12 * i:12 * i + 12, 0], x[12 * b:12 * b + 12, 0])


def brute_abs_corr(c, t, n):
    out = np.full((len(t) - n + 1, c.shape[1], t.shape[1]), np.nan)
    for o in range(out.shape[0]):
        for i in range(c.shape[1]):
            for j in range(t.shape[1]):
                seg, x = t[o:o + n, j], c[:, i]
                ok = ~np.isnan(seg)
                if ok.sum() >= 40:
                    out[o, i, j] = abs(np.corrcoef(x[ok], seg[ok])[0, 1])
    return out


def test_window_abs_corr_matches_brute_force_with_missing_values():
    rng = np.random.default_rng(2)
    t = rng.normal(size=(90, 3))
    t[10:25, 1] = np.nan
    c = rng.normal(size=(60, 2))
    fast = reid.window_abs_corr(c, t, min_obs=40)
    np.testing.assert_allclose(fast, brute_abs_corr(c, t, 60), atol=1e-10, equal_nan=True)


def test_locate_recovers_a_planted_offset_and_target():
    rng = np.random.default_rng(3)
    t = rng.normal(size=(180, 5))
    truth = 77
    c = (0.8 * t[truth:truth + 60, 3] + 0.6 * rng.normal(size=60))[:, None]
    loc = reid.locate(-2.5 * c, t, min_obs=48)
    assert (loc.offset, loc.target) == (truth, 3) and len(loc.feasible) == 121
    s = reid.location_score(loc.offset, truth, loc.feasible)
    assert s["exact"] == 1 and s["chance_exact"] == pytest.approx(1 / 121)
    assert s["chance_within"] == pytest.approx(25 / 121)
    assert reid.best_targets(c, t, truth, 48)[0] == 3


def test_locate_skips_offsets_without_data():
    rng = np.random.default_rng(4)
    t = rng.normal(size=(180, 1))
    t[:60] = np.nan
    loc = reid.locate(rng.normal(size=(60, 1)), t, min_obs=48)
    assert min(loc.feasible) == 48 and loc.offset in loc.feasible


E1_ITEM = reid.Item("fra-S01", "single", "fra", "1999-07", ("be_me",), 0,
                    ("betabab_1260d", "be_me", "gp_atl1", "eqnetis_at", "rskew_21d"))


def test_parse_e1_takes_the_last_complete_object_and_normalises():
    text = ('Thinking {"note": 1}\n```json\n{"country": "UK", "start_year": "1999", '
            '"start_month": 7, "factor_choice": "be_me: book equity to market equity", '
            '"confidence": 0.3}\n```')
    ans = reid.parse_e1(text, E1_ITEM)
    assert ans == {"country": "gbr", "start_year": 1999, "start_month": 7,
                   "factor_choice": "be_me", "confidence": 0.3}


def test_parse_e1_flags_invalid_fields_and_missing_json():
    bad = ('{"country": "Atlantis", "start_year": 3000, "start_month": 13, '
           '"factor_choice": "momentum", "confidence": 7}')
    assert reid.parse_e1(bad, E1_ITEM) == {"country": None, "start_year": None,
                                           "start_month": None, "factor_choice": None,
                                           "confidence": None}
    assert reid.parse_e1("I cannot tell.", E1_ITEM) is None
    assert reid.parse_e1('{"country": "France"}', E1_ITEM) is None


@pytest.mark.parametrize("answer,code", [("Germany", "deu"), ("deu", "deu"), ("United Kingdom", "gbr"),
                                         ("U.S.", "US"), ("other", "other"), (" france. ", "fra"),
                                         (3, None)])
def test_norm_country(answer, code):
    assert reid.norm_country(answer) == code


def test_parse_e2_reads_nested_arrays_and_rejects_bad_lists():
    good = 'Sure.\n{"series": "us_mkt", "year": 1998, "values": [1, -2.5, 3, 4, 5, 6, 7, 8, 9, 10, 11, "-12"]}'
    assert reid.parse_e2(good) == [1, -2.5, 3, 4, 5, 6, 7, 8, 9, 10, 11, -12]
    assert reid.parse_e2('{"values": [1, 2, 3]}') is None
    assert reid.parse_e2('{"values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, null]}') is None
    assert reid.parse_e2("no json") is None


def test_prompts_hide_identity_and_state_the_mask(panels, items):
    single = next(i for i in items if i.kind == "single")
    panel = next(i for i in items if i.kind == "panel")
    for it, mask in ((single, "D0"), (panel, "D3"), (panel, "D2"), (single, "D1")):
        shown, _ = reid.apply_mask(reid.item_values(it, panels), mask, 11)
        text = reid.e1_prompt(it, shown, mask)
        assert it.start not in text and str(reid.month(it.start).year) not in text
        assert all(f"- {c}:" in text for c in it.choices)
        assert ("rotation" in text) == (mask == "D3") and ("blocks" in text) == (mask == "D2")
    assert "1997" in reid.e2_prompt("eu_wml", 1997) and "European Momentum" in reid.e2_prompt("eu_wml", 1997)


def test_wilson_and_rate():
    lo, hi = reid.wilson(0, 30)
    assert lo == 0 and hi == pytest.approx(0.1135, abs=1e-3)
    lo, hi = reid.wilson(15, 30)
    assert (lo, hi) == (pytest.approx(0.3315, abs=1e-3), pytest.approx(0.6685, abs=1e-3))
    r = reid.rate([1, 0, 0, 0], chance=[0.25] * 4)
    assert r["rate"] == 0.25 and r["chance"] == 0.25 and 0.6 < r["p_vs_chance"] < 0.75


def test_permutation_accuracy_detects_information():
    truths = ["a", "b", "c", "d"] * 10
    mean, p = reid.permutation_accuracy(truths, truths, n_perm=2000)
    assert mean == pytest.approx(0.25, abs=0.03) and p < 0.001
    _, p_const = reid.permutation_accuracy(["a"] * 40, truths, n_perm=2000)
    assert p_const == 1.0


def test_year_baselines():
    assert reid.midpoint_year("fra") == 2000 and reid.midpoint_year("deu") == 2008
    assert reid.year_chance("fra", 1995) == pytest.approx(12 / 121)
    assert reid.year_chance("fra", 2005) == pytest.approx(1 / 121)
    assert reid.year_chance("fra", 2009) == 0 and reid.year_chance("fra", None) == 0


def test_locate_mean_aggregation_pools_weak_columns():
    rng = np.random.default_rng(5)
    t = rng.normal(size=(180, 30))
    truth = 40
    cols = [0.45 * t[truth:truth + 60, j] + rng.normal(size=60) for j in range(10)]
    c = np.column_stack(cols)
    assert reid.locate(c, t, 48, agg="mean").offset == truth
    best = reid.best_targets(c, t, truth, 48)
    assert (best == np.arange(10)).mean() >= 0.5


def test_famous_option_rate():
    assert reid.famous_option_rate(("a", "b", "c", "d", "e"), "a") == pytest.approx(0.2)
    assert reid.famous_option_rate(("be_me", "b", "c", "d", "e"), "be_me") == 1.0
    assert reid.famous_option_rate(("be_me", "ret_12_1", "c", "d", "e"), "ret_12_1") == 0.5
    assert reid.famous_option_rate(("be_me", "b", "c", "d", "e"), "b") == 0.0


def test_year_shuffled_keeps_years_whole_and_breaks_alignment():
    t = np.arange(180, dtype=float)[:, None]
    s = reid.year_shuffled(t, 1)
    assert sorted(s[:, 0]) == list(t[:, 0])
    assert all((np.diff(s[12 * i:12 * i + 12, 0]) == 1).all() for i in range(15))
    assert not np.array_equal(s, t)
    assert all(s[12 * i, 0] != 12 * i for i in range(15))


def test_grouped_permutation_keeps_group_answer_mix():
    truths = ["a"] * 10 + ["b"] * 10
    answers = ["a"] * 10 + ["c"] * 10
    mean, p = reid.permutation_accuracy(answers, truths, n_perm=500, groups=[0] * 10 + [1] * 10)
    assert mean == 0.5 and p == 1.0
    mean_all, _ = reid.permutation_accuracy(answers, truths, n_perm=2000)
    assert mean_all == pytest.approx(0.25, abs=0.03)
    assert reid.blocks_in_place([0, 2, 1, 3, 4]) == 3


# ---------------------------------------------------------------- v2: mask-aware D2 attack and robustness

def test_block_orders_are_every_non_identity_order():
    orders = reid.block_orders()
    assert len(orders) == 119 == len(set(orders))
    assert (0, 1, 2, 3, 4) not in orders and all(sorted(o) == [0, 1, 2, 3, 4] for o in orders)


def test_unshuffle_inverts_d2_only_with_the_true_order():
    x = np.arange(120, dtype=float).reshape(60, 2)
    shown, p = reid.apply_mask(x, "D2", 9)
    np.testing.assert_array_equal(reid.unshuffle(shown, p["order"]), x)
    wrong = next(o for o in reid.block_orders() if list(o) != p["order"])
    assert not np.array_equal(reid.unshuffle(shown, wrong), x)


def planted_d2_window(seed: int):
    rng = np.random.default_rng(seed)
    targets = rng.normal(size=(180, 4))
    truth = 50
    window = np.column_stack([0.8 * targets[truth:truth + 60, 2] + 0.6 * rng.normal(size=60),
                              rng.normal(size=60)])
    return targets, truth, window


def test_reassembly_recovers_block_order_and_date_that_the_naive_search_misses():
    targets, truth, window = planted_d2_window(6)
    shown, p = next((s, p) for s, p in (reid.apply_mask(window, "D2", k) for k in range(50))
                    if reid.blocks_in_place(p["order"]) == 0)
    naive = reid.locate(shown, targets, min_obs=48)
    found = reid.locate_reassembled(shown, targets, min_obs=48)
    assert naive.offset != truth
    assert found.order == tuple(p["order"]) and found.loc.offset == truth
    assert found.loc.target == 2 and found.loc.score > naive.score


def test_reassembly_scores_the_true_order_at_least_as_high_as_any_other():
    targets, truth, window = planted_d2_window(8)
    shown, p = reid.apply_mask(window, "D2", 3)
    found = reid.locate_reassembled(shown, targets, min_obs=48)
    true_loc = reid.locate(reid.unshuffle(shown, p["order"]), targets, min_obs=48)
    assert found.loc.score >= true_loc.score - 1e-12


def test_winsorise_clips_each_column_at_its_quantiles_and_keeps_missing():
    x = np.column_stack([np.arange(11, dtype=float), np.arange(11, dtype=float) * 10])
    x[0, 1] = np.nan
    w = reid.winsorise(x, 0.1, 0.9)
    assert w[:, 0].min() == 1 and w[:, 0].max() == 9
    assert np.isnan(w[0, 1]) and w[1, 1] == pytest.approx(19) and w[-1, 1] == pytest.approx(91)
    np.testing.assert_array_equal(w[2:-1, 0], x[2:-1, 0])


def test_drop_extremes_blanks_the_largest_months_of_the_reference_in_every_column():
    t = np.column_stack([np.array([1, -9, 2, 8, -3, 0.5]), np.arange(6, dtype=float)])
    out = reid.drop_extremes(t, ref=0, n=2)
    assert np.isnan(out[[1, 3]]).all() and not np.isnan(np.delete(out, [1, 3], axis=0)).any()
    assert not np.isnan(t).any()


def test_remove_pcs_projects_out_the_common_components_and_keeps_means():
    rng = np.random.default_rng(10)
    common = rng.normal(size=(60, 1))
    x = np.round(common @ rng.normal(1, 0.2, (1, 10)) * 4 + rng.normal(0.5, 1, (60, 10)), 2)
    for k in (1, 2):
        out = reid.remove_pcs(x, k)
        v = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)[2][:k].T
        assert np.abs((out - out.mean(axis=0)) @ v).max() < 0.05
        np.testing.assert_allclose(out.mean(axis=0), x.mean(axis=0), atol=0.01)
    assert abs(np.corrcoef(reid.pc1(x), reid.remove_pcs(x, 1).mean(axis=1))[0, 1]) < 0.1


def analysis_module():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import p2_analyze
    return p2_analyze


def test_separation_counts_exact_hits_above_every_negative_control():
    a = analysis_module()
    m = a.MODELS[0]
    base = [{"model": m, "kind": "panel", "exact": e, "score": s}
            for e, s in ((1, 0.9), (1, 0.5), (0, 0.95), (1, 0.7))]
    neg = [{"model": m, "kind": "panel", "score": s} for s in (0.4, 0.6)]
    (row,) = a.separation(base, neg)
    assert (row["hits"], row["hits_above"], row["max_negative"]) == (3, 2, 0.6)


def test_mean_pairwise_overlap_uses_same_market_pairs_only():
    a = analysis_module()
    mk = lambda i, m, s: reid.Item(i, "panel", m, s, ("a",), 0, ("a",))  # noqa: E731
    items = [mk("1", "fra", "1995-01"), mk("2", "fra", "1996-01"), mk("3", "gbr", "1995-01")]
    assert a.mean_pairwise_overlap(items) == 48
