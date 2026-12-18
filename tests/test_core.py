"""Unit tests: no look-ahead, ledger integrity, masking, strategy validation, DSR sanity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import metrics  # noqa: E402
from aba.agents import extract_json  # noqa: E402
from aba.ledger import Ledger, read, verify  # noqa: E402
from aba.masking import make_mask, masked_panel  # noqa: E402
from aba.strategies import InvalidStrategy, Strategy, parse_strategy, returns, weights  # noqa: E402
from aba.worlds import sign_flip  # noqa: E402


def panel(n=120, k=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    return pd.DataFrame(rng.normal(0.005, 0.03, size=(n, k)), index=idx,
                        columns=[f"f{i}" for i in range(k)])


@pytest.mark.parametrize("timing", ["none", "tsmom12", "vol_target"])
@pytest.mark.parametrize("weighting", ["equal", "inverse_vol"])
def test_no_lookahead(timing, weighting):
    """Changing returns at month t must not change weights at months <= t."""
    p = panel()
    s = Strategy(("f0", "f1"), (1, -1), weighting, timing)
    w0 = weights(p, s)
    q = p.copy()
    t = 60
    q.iloc[t:, :] = q.iloc[t:, :] * 5 + 0.1
    w1 = weights(q, s)
    pd.testing.assert_frame_equal(w0.iloc[: t + 1], w1.iloc[: t + 1])


def test_returns_use_same_month_weights():
    p = panel()
    s = Strategy(("f0",), (1,), "equal", "none")
    np.testing.assert_allclose(returns(p, s).values, p["f0"].values)


def test_ledger_chain(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path)
    for i in range(3):
        led.append({"trial": i, "x": i * 1.5})
    assert verify(path)
    rows = read(path)
    rows[1]["x"] = 99
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert not verify(path)


def test_ledger_resume_keeps_chain(tmp_path):
    path = tmp_path / "ledger.jsonl"
    Ledger(path).append({"trial": 1})
    Ledger(path).append({"trial": 2})
    assert verify(path)


def test_masking_hides_names_and_dates():
    p = panel()
    m = make_mask(list(p.columns), seed=3)
    q = masked_panel(p, m)
    assert set(q.columns) == set(m.to_name)
    assert not any(c.startswith("f") for c in q.columns)
    assert q.index[0] == 1 and q.index.name == "t"
    assert {m.to_name[i] for i in q.columns} == set(p.columns)


def test_parse_strategy_rejects_bad_input():
    ids = {"F001", "F002"}
    with pytest.raises(InvalidStrategy):
        parse_strategy({"factors": ["F999"]}, ids)
    with pytest.raises(InvalidStrategy):
        parse_strategy({"factors": ["F001", "F001"]}, ids)
    with pytest.raises(InvalidStrategy):
        parse_strategy({"factors": ["F001"], "timing": "magic"}, ids)
    s = parse_strategy({"factors": ["f002", "F001"], "signs": [-1, 1]}, ids)
    assert s.factors == ("F001", "F002") and s.signs == (1, -1)


def test_extract_json_from_fenced_text():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json("no json here") is None


def test_effective_trials_bounds():
    p = panel(k=5)
    assert 1.0 <= metrics.effective_trials(p) <= 5.0
    dup = pd.concat([p["f0"]] * 4, axis=1, keys=range(4))
    assert metrics.effective_trials(dup) == pytest.approx(1.0, abs=1e-6)


def test_dsr_penalises_more_trials():
    x = panel(k=1)["f0"]
    assert metrics.deflated_sharpe(x, 1000, 0.01) < metrics.deflated_sharpe(x, 2, 0.01)


def test_sign_flip_keeps_abs_returns():
    p = panel()
    q = sign_flip(p, seed=1)
    np.testing.assert_allclose(q.abs().values, p.abs().values)
    signs = np.sign(q.values / p.values)
    assert (signs == signs[:, :1]).all()


def test_parse_strategy_bad_signs_raise_invalid():
    ids = {"F001", "F002"}
    for bad in (["long"], 5, [1], [2, 1]):
        with pytest.raises(InvalidStrategy):
            parse_strategy({"factors": ["F001", "F002"], "signs": bad}, ids)


def test_turnover_static_is_zero_and_skips_entry():
    from aba.strategies import turnover
    p = panel()
    s = Strategy(("f0", "f1"), (1, 1), "equal", "none")
    assert turnover(p, s).fillna(0).abs().max() == 0
    t = turnover(p, Strategy(("f0",), (1,), "equal", "tsmom12"))
    first_valid = weights(p, Strategy(("f0",), (1,), "equal", "tsmom12")).dropna().index[0]
    assert pd.isna(t.loc[first_valid])


def test_expected_max_sr_is_floored_at_zero():
    assert metrics.expected_max_sr(1.05, 0.01) == 0.0
    assert metrics.expected_max_sr(100, 0.01) > 0


def test_signs_strict_formats():
    from aba.strategies import _parse_sign
    for ok, v in ((1, 1), (-1, -1), (1.0, 1), ("+1", 1), ("-1", -1)):
        assert _parse_sign(ok) == v
    for bad in (True, 1.9, "long", 0):
        with pytest.raises(InvalidStrategy):
            _parse_sign(bad)
    with pytest.raises(InvalidStrategy):
        parse_strategy({"factors": ["F001"], "signs": []}, {"F001"})


def test_summarise_refuses_closed_market(tmp_path):
    from aba.data import Split
    from aba.evaluate import summarise
    from aba.masking import make_mask
    with pytest.raises(PermissionError):
        summarise(tmp_path / "x.jsonl", tmp_path, {}, "fra", make_mask(["a"], 1), Split(), "real", oos=True)


def test_close_later_periods_truncates_non_pilot_markets():
    from aba.data import Split, close_later_periods
    idx = pd.date_range("1990-01-31", "2025-12-31", freq="ME")
    p = pd.DataFrame({"f": np.zeros(len(idx))}, index=idx)
    out = close_later_periods({"deu": p, "fra": p}, Split())
    assert out["deu"].index.max() == idx.max()
    assert out["fra"].index.max() <= pd.Timestamp("2009-12-31")


def test_ledger_read_ignores_truncated_last_line(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    led.append({"trial": 1})
    with (tmp_path / "l.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"trial": 2, "half')
    assert [r["trial"] for r in read(tmp_path / "l.jsonl")] == [1]


def test_screen_admission_counts_factors_and_is_stricter():
    from aba.evaluate import admission, screen_admission
    rng = np.random.default_rng(0)
    design = pd.DataFrame(rng.normal(0, 0.03, (180, 30)), columns=[f"c{i}" for i in range(30)])
    trials = pd.DataFrame({k: rng.normal(0.004, 0.02, 180) for k in range(1, 6)}, index=range(1, 181))
    out = screen_admission(trials, 1, design)
    assert out["n_with_screen"] == 35
    assert out["dsr_screen_nominal"] <= admission(trials, 1)["dsr_nominal"] + 1e-9
