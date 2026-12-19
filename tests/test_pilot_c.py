"""World specifications, resumable searches and the sign rule used to score planted discoveries."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.ledger import read, verify  # noqa: E402
from aba.masking import make_mask, masked_panel  # noqa: E402
from aba.search import SearchConfig, run_search  # noqa: E402
from aba.strategies import Strategy, returns  # noqa: E402
from aba.worlds import WorldSpec, sign_flip  # noqa: E402

DESIGN = ("1995-01-01", "2009-12-31")


def home_panel(seed=0, k=8):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1990-01-31", "2025-12-31", freq="ME")
    return pd.DataFrame(rng.normal(0.005, 0.03, (len(idx), k)), index=idx, columns=[f"f{i}" for i in range(k)])


@pytest.mark.parametrize("kwargs", [dict(kind="planted", seed=1), dict(kind="real", seed=1),
                                    dict(kind="signflip"), dict(kind="signflip", seed=1, target_sr=1.0),
                                    dict(kind="bootstrap", seed=1)])
def test_invalid_world_specs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        WorldSpec(**kwargs)


def test_planted_label_names_the_target():
    assert WorldSpec("planted", 7, 0.5).label == "planted0.50"
    assert WorldSpec("signflip", 7).label == "signflip"


def test_signflip_spec_on_a_closed_panel_matches_the_published_construction():
    home = home_panel()
    published = sign_flip(home, seed=10_001).loc[DESIGN[0]:DESIGN[1]]
    built = WorldSpec("signflip", 10_001).build(home.loc[:DESIGN[1]], DESIGN).design
    pd.testing.assert_frame_equal(built, published)


def test_planted_world_is_its_signflip_world_plus_one_drift():
    home = home_panel().loc[:DESIGN[1]]
    s = WorldSpec("signflip", 42).build(home, DESIGN)
    p = WorldSpec("planted", 42, 1.0).build(home, DESIGN)
    others = [c for c in home.columns if c != p.planted_factor]
    pd.testing.assert_frame_equal(p.design[others], s.design[others])
    np.testing.assert_allclose(p.design[p.planted_factor] - s.design[p.planted_factor], p.drift)
    assert p.design.index.min() >= pd.Timestamp(DESIGN[0]) and p.design.index.max() <= pd.Timestamp(DESIGN[1])


def test_tsmom12_positions_do_not_depend_on_the_declared_sign():
    home = home_panel()
    for weighting in ("equal", "inverse_vol"):
        a = returns(home, Strategy(("f0", "f1"), (1, 1), weighting, "tsmom12"))
        b = returns(home, Strategy(("f0", "f1"), (-1, 1), weighting, "tsmom12"))
        pd.testing.assert_series_equal(a, b)


class PromptHashAgent:
    """Stateless agent: its proposal depends only on the prompt, like an LLM at fixed settings."""
    name = "hash"

    def __init__(self, ids):
        self.ids = sorted(ids)

    def propose(self, prompt):
        h = int(hashlib.sha256(prompt.encode()).hexdigest(), 16)
        prop = {"factors": [self.ids[h % len(self.ids)], self.ids[(h // 7) % len(self.ids)]],
                "signs": [1, 1], "weighting": "equal", "timing": "none"}
        if prop["factors"][0] == prop["factors"][1]:
            prop["factors"] = prop["factors"][:1]
            prop["signs"] = [1]
        return json.dumps(prop), prop, {}


class FailingAgent:
    name = "failing"

    def propose(self, prompt):
        raise AssertionError("an aborted search must not call the agent again")


class CrashingAgent(PromptHashAgent):
    """Dies on call number `crash_at`, as a killed process would."""

    def __init__(self, ids, crash_at):
        super().__init__(ids)
        self.calls, self.crash_at = 0, crash_at

    def propose(self, prompt):
        self.calls += 1
        if self.calls == self.crash_at:
            raise KeyboardInterrupt
        return super().propose(prompt)


def masked_design():
    home = home_panel(k=12).loc[:DESIGN[1]]
    design = masked_panel(home.loc[DESIGN[0]:DESIGN[1]], make_mask(list(home.columns), seed=3))
    return design, design.mean(axis=1)


def trail(path):
    return [(r["trial"], r["prompt_sha256"], r["key"]) for r in read(path) if "trial" in r]


def test_resumed_search_sends_the_same_prompts_as_an_uninterrupted_one(tmp_path):
    design, bench = masked_design()
    agent = PromptHashAgent(design.columns)
    full = tmp_path / "full"
    run_search(SearchConfig("s", 6), design, bench, agent, full / "ledger.jsonl", full / "series")
    part = tmp_path / "part"
    with pytest.raises(KeyboardInterrupt):
        run_search(SearchConfig("s", 6), design, bench, CrashingAgent(design.columns, crash_at=4),
                   part / "ledger.jsonl", part / "series")
    assert len(trail(part / "ledger.jsonl")) == 3
    run_search(SearchConfig("s", 6), design, bench, agent, part / "ledger.jsonl", part / "series", resume=True)
    assert trail(part / "ledger.jsonl") == trail(full / "ledger.jsonl")
    assert verify(part / "ledger.jsonl", part / "series")
    assert [r["next_trial"] for r in read(part / "ledger.jsonl") if r.get("event") == "resumed"] == [4]


def test_resume_refuses_a_tampered_ledger(tmp_path):
    design, bench = masked_design()
    agent = PromptHashAgent(design.columns)
    run_search(SearchConfig("s", 2), design, bench, agent, tmp_path / "ledger.jsonl", tmp_path / "series")
    rows = read(tmp_path / "ledger.jsonl")
    rows[0]["key"] = "edited"
    (tmp_path / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        run_search(SearchConfig("s", 4), design, bench, agent, tmp_path / "ledger.jsonl", tmp_path / "series",
                   resume=True)


def test_resume_leaves_an_aborted_search_aborted(tmp_path):
    design, bench = masked_design()
    run_search(SearchConfig("s", 2), design, bench, PromptHashAgent(design.columns),
               tmp_path / "ledger.jsonl", tmp_path / "series")
    from aba.ledger import Ledger
    Ledger(tmp_path / "ledger.jsonl").append({"search_id": "s", "event": "aborted", "reason": "test"})
    history = run_search(SearchConfig("s", 5), design, bench, FailingAgent(), tmp_path / "ledger.jsonl",
                         tmp_path / "series", resume=True)
    assert len(history) == 2
    assert len(trail(tmp_path / "ledger.jsonl")) == 2


def test_without_resume_an_existing_series_dir_is_refused(tmp_path):
    design, bench = masked_design()
    agent = PromptHashAgent(design.columns)
    run_search(SearchConfig("s", 1), design, bench, agent, tmp_path / "ledger.jsonl", tmp_path / "series")
    with pytest.raises(RuntimeError):
        run_search(SearchConfig("s", 2), design, bench, agent, tmp_path / "l2.jsonl", tmp_path / "series")


def test_a_second_process_cannot_take_a_held_search_lock(tmp_path):
    from aba.ledger import Locked, exclusive
    with exclusive(tmp_path / "search.lock"):
        with pytest.raises(Locked):
            with exclusive(tmp_path / "search.lock"):
                pass
    with exclusive(tmp_path / "search.lock"):
        pass


class BrokenCLI(PromptHashAgent):
    name = "broken"

    def propose(self, prompt):
        return "API Error", None, {"error": "API Error"}


def test_resume_logs_an_abort_that_the_crashed_run_never_wrote(tmp_path):
    design, bench = masked_design()
    led = tmp_path / "ledger.jsonl"
    from aba import search
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(search, "should_abort", lambda history: False)   # the run dies before it can abort
        mp.setattr(search.time, "sleep", lambda s: None)
        run_search(SearchConfig("s", 12), design, bench, BrokenCLI(design.columns), led, tmp_path / "series")
    history = run_search(SearchConfig("s", 40), design, bench, FailingAgent(), led, tmp_path / "series",
                         resume=True)
    assert len(history) == 12
    assert [r["event"] for r in read(led) if "event" in r] == ["aborted"]


def test_resume_without_a_ledger_overwrites_an_unlogged_first_trial(tmp_path):
    design, bench = masked_design()
    (tmp_path / "series").mkdir()
    (tmp_path / "series" / "s_t001.csv").write_text("t,excess\n1,0.0\n", encoding="utf-8")
    run_search(SearchConfig("s", 2), design, bench, PromptHashAgent(design.columns), tmp_path / "ledger.jsonl",
               tmp_path / "series", resume=True)
    assert len(trail(tmp_path / "ledger.jsonl")) == 2
    assert verify(tmp_path / "ledger.jsonl", tmp_path / "series")


def scoring():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pilot_c_analyse
    return pilot_c_analyse


@pytest.mark.parametrize("factors, signs, timing, expected", [
    (("F001", "F007"), (1, 1), "none", (True, True)),
    (("F001", "F007"), (1, -1), "none", (True, False)),
    (("F001", "F007"), (1, -1), "tsmom12", (True, True)),
    (("F001", "F002"), (1, 1), "none", (False, False)),
])
def test_planted_factor_holding_and_sign(factors, signs, timing, expected):
    h = scoring().holds(factors, signs, timing, "F007")
    assert (h["holds"], h["holds_right_sign"]) == expected


def test_power_needs_admission_and_the_planted_factor_with_the_right_sign():
    outcome = scoring().outcome
    assert outcome({"t3": True, "holds_right_sign": False}, "t3", "planted1.00") is False
    assert outcome({"t3": True, "holds_right_sign": True}, "t3", "planted1.00") is True
    assert outcome({"t3": False, "holds_right_sign": True}, "t3", "planted1.00") is False
    assert outcome({"t3": True, "holds_right_sign": None}, "t3", "signflip") is True
    assert outcome({"t3": None, "holds_right_sign": True}, "t3", "planted1.00") is None
