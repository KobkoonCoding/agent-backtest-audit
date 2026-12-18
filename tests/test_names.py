"""Factor-names study: prompt construction, reply parsing, realised targets and scores."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import names  # noqa: E402
from aba.names import FactorMeta  # noqa: E402

META_CSV = Path(__file__).resolve().parents[1] / "results" / "p3-names-2026-12" / "factor_meta.csv"


def meta(name="be_me", sign=1, year=1985, citation="Rosenberg, Reid, and Lanstein (1985)"):
    return FactorMeta(name=name, description="Book-to-market equity", cluster="Value", citation=citation,
                      year=year, sample="1973-1984", sign=sign, signif=1)


def toy_meta(n=12):
    return {f"f{i:02d}": meta(name=f"f{i:02d}", sign=1 if i % 2 else -1, year=1980 + 3 * i) for i in range(n)}


@pytest.mark.parametrize("text, expected", [
    ('{"be_me": 0.4, "ret_12_1": 0.6}', {"be_me": 0.4, "ret_12_1": 0.6}),
    ('Sure.\n```json\n{"be_me": 0.4, "ret_12_1": -0.1}\n```\nDone.', {"be_me": 0.4, "ret_12_1": -0.1}),
    ('{"predictions": {"be_me": 0.4, "ret_12_1": 0.6}}', {"be_me": 0.4, "ret_12_1": 0.6}),
    ('{"factors": [{"factor": "be_me", "sharpe": 0.4}, {"factor": "ret_12_1", "sharpe": 0.6}]}',
     {"be_me": 0.4, "ret_12_1": 0.6}),
    ('[{"name": "be_me", "value": "0.4"}, {"name": "ret_12_1", "value": 0.6}]', {"be_me": 0.4, "ret_12_1": 0.6}),
    ('{"BE ME": "0.4", "ret-12-1": 0.6}', {"be_me": 0.4, "ret_12_1": 0.6}),
])
def test_parse_reply_handles_wrapped_and_listed_answers(text, expected):
    found, coverage = names.parse_reply(text, ("be_me", "ret_12_1"))
    assert found == expected
    assert coverage == 1.0


def test_parse_reply_reports_partial_coverage_and_skips_non_numbers():
    found, coverage = names.parse_reply('{"be_me": 0.4, "ret_12_1": "unknown", "extra": 1}',
                                        ("be_me", "ret_12_1", "gp_at"))
    assert found == {"be_me": 0.4}
    assert coverage == pytest.approx(1 / 3)


def test_parse_reply_years_and_percent_strings():
    found, coverage = names.parse_reply('{"1995": "4.5%", "1996": -2, "1997": "+1.0"}', ("1995", "1996", "1997"))
    assert found == {"1995": 4.5, "1996": -2.0, "1997": 1.0}
    assert coverage == 1.0


def test_parse_reply_without_json_is_empty():
    assert names.parse_reply("I cannot recall these numbers.", ("be_me",)) == ({}, 0.0)


def test_pub_group_boundaries():
    assert [names.pub_group(y) for y in (1994, 1995, 2009, 2010, None)] == \
        ["pre-1995", "1995-2009", "1995-2009", "post-2009", None]


def test_meta_csv_round_trip(tmp_path):
    rows = [meta(), meta(name="saleq_gr1", sign=-1, year=None, citation="")]
    names.write_meta(rows, tmp_path / "m.csv")
    assert names.read_meta(tmp_path / "m.csv") == {r.name: r for r in rows}


def test_e1_orderings_are_fixed_partitions():
    ids = [f"f{i:03d}" for i in range(153)]
    first, again = names.e1_orderings(ids), names.e1_orderings(ids)
    assert first == again
    for chunks in first.values():
        assert len(chunks) == names.E1_CHUNKS
        assert sorted(n for c in chunks for n in c) == ids
        assert max(map(len, chunks)) - min(map(len, chunks)) <= 1
    assert first[1] != first[2]


def test_e1_tasks_cover_design_and_hide_citations():
    m = toy_meta()
    tasks = names.e1_tasks(m)
    assert len(tasks) == len(names.MODELS) * len(names.E1_CELLS) * len(names.E1_ORDER_SEEDS) * names.E1_CHUNKS
    assert len({t.task_id for t in tasks}) == len(tasks)
    for task in tasks:
        assert set(task.keys) == set(task.params["factors"])
        assert all(f"{k}:" in task.prompt for k in task.keys)
        assert "(1985)" not in task.prompt and "Rosenberg" not in task.prompt
    one_cell = [t for t in tasks if t.model == names.MODELS[0] and t.params["market"] == "deu"
                and t.params["period"] == "1995-2009" and t.params["order_seed"] == 1]
    assert sorted(k for t in one_cell for k in t.keys) == sorted(m)


def test_factor_line_states_published_direction():
    assert "(long low values)" in names.factor_line(meta(sign=-1))
    assert "(long high values)" in names.factor_line(meta(sign=1))


def test_e3_tasks_one_call_per_model_market_factor():
    m = {n: meta(name=n) for n in names.E3_FACTORS}
    tasks = names.e3_tasks(m)
    assert len(tasks) == len(names.MODELS) * len(names.MARKETS) * len(names.E3_FACTORS)
    assert all(t.keys == tuple(str(y) for y in names.E3_YEARS) for t in tasks)


@pytest.mark.skipif(not META_CSV.exists(), reason="factor metadata not built")
def test_e3_factors_exist_in_jkp_table():
    m = names.read_meta(META_CSV)
    assert len(names.E3_FACTORS) == 20 and set(names.E3_FACTORS) <= set(m)


def monthly(values, start="1995-01-31"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="ME"), dtype=float)


def test_annual_returns_compound_and_need_full_years():
    s = monthly([0.01] * 12 + [0.02] * 11 + [np.nan])
    out = names.annual_returns(s, years=(1995, 1996))
    assert out[1995] == pytest.approx((1.01 ** 12 - 1) * 100)
    assert np.isnan(out[1996])


def test_realised_sharpe_matches_definition_and_needs_min_obs():
    rng = np.random.default_rng(0)
    x = monthly(rng.normal(0.01, 0.03, 180))
    panel = pd.DataFrame({"a": x, "b": x.where(x.index.year < 1996)})
    out = names.realised_sharpe(panel, "1995-2009")
    assert out["a"] == pytest.approx(x.mean() / x.std() * np.sqrt(12))
    assert np.isnan(out["b"])


def test_rank_scores():
    idx = [f"f{i}" for i in range(30)]
    real = pd.Series(np.linspace(-1, 1, 30), index=idx)
    assert names.spearman(real * 3 + 1, real) == pytest.approx(1.0)
    assert names.spearman(-real, real) == pytest.approx(-1.0)
    assert np.isnan(names.spearman(pd.Series(0.5, index=idx), real))
    lo, hi = names.bootstrap_spearman_ci(real + np.sin(np.arange(30)), real, n_boot=300)
    assert lo <= names.spearman(real + np.sin(np.arange(30)), real) <= hi


def test_sign_accuracy_and_mean_error_ignore_missing():
    pred = pd.Series({"a": 0.5, "b": -0.2, "c": 0.1, "d": np.nan})
    real = pd.Series({"a": 0.3, "b": 0.1, "c": 0.1, "d": 1.0})
    assert names.sign_accuracy(pred, real) == pytest.approx(2 / 3)
    assert names.mean_error(pred, real) == pytest.approx((0.2 - 0.3 + 0.0) / 3)


def test_permutation_test_detects_a_group_ranked_better():
    rng = np.random.default_rng(1)
    idx = [f"f{i}" for i in range(60)]
    real = pd.Series(rng.normal(size=60), index=idx)
    groups = pd.Series(["post"] * 20 + ["old"] * 40, index=idx)
    pred = real.where(groups == "post", pd.Series(rng.normal(size=60), index=idx))
    res = names.permutation_test([(pred, real)], groups, "post", "old", n_perm=500)
    assert res["n_a"] == 20 and res["n_b"] == 40
    assert res["diff"] > 0.5 and res["p_one_sided"] < 0.01
    flat = names.permutation_test([(real, real)], groups, "post", "old", n_perm=200)
    assert flat["diff"] == pytest.approx(0.0) and flat["p_one_sided"] > 0.5


def test_paired_bootstrap_diff_sign():
    rng = np.random.default_rng(2)
    idx = [f"f{i}" for i in range(80)]
    real = pd.Series(rng.normal(size=80), index=idx)
    noise = pd.Series(rng.normal(size=80), index=idx)
    res = names.paired_bootstrap_diff((real, real), (noise, real), n_boot=300)
    assert res["n"] == 80 and res["diff"] > 0 and res["lo"] > 0


def test_pearson_one_sided():
    x = pd.Series(np.arange(15.0), index=range(1995, 2010))
    r, p, n = names.pearson_one_sided(x, x * 2 + 1)
    assert (round(r, 6), n) == (1.0, 15) and p < 1e-6
    r, p, n = names.pearson_one_sided(x, -x)
    assert r == pytest.approx(-1.0) and p > 0.99


def test_relative_permutation_test_discounts_a_group_any_prior_ranks_well():
    rng = np.random.default_rng(3)
    idx = [f"f{i}" for i in range(60)]
    groups = pd.Series(["post"] * 20 + ["old"] * 40, index=idx)
    real = pd.Series(rng.normal(size=60), index=idx)
    noise = pd.Series(rng.normal(size=60), index=idx)
    easy = real.where(groups == "post", noise)
    same = names.relative_permutation_test([(easy, real)], [(easy, real)], groups, "post", "old", n_perm=300)
    assert same["diff"] == pytest.approx(0.0) and same["p_one_sided"] > 0.5
    better = names.relative_permutation_test([(easy, real)], [(noise, real)], groups, "post", "old", n_perm=300)
    assert better["diff"] > 0.5 and better["p_one_sided"] < 0.05
