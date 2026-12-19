"""Pilot C tables: false admissions in sign-flip worlds (arm S) and power in planted worlds (arm P).

For every finished LLM search: rebuild its world from world.json, check the ledger, the mask and the
planted factor, run 20 random searches and the top-five rule in the same world, and score every rule
the same way for all three searchers. Shares come with Wilson 95% intervals.
Usage: python -P scripts/pilot_c_analyse.py --data-dir <jkp dir> --results results/pilot-c-2026-12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import metrics  # noqa: E402
from aba.agents import RandomSearch  # noqa: E402
from aba.data import Split, benchmark, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import dsr_variants, mask_check, screen_series, trial_matrix  # noqa: E402
from aba.ledger import read, verify  # noqa: E402
from aba.masking import make_mask, masked_panel  # noqa: E402
from aba.search import evaluate_design  # noqa: E402
from aba.strategies import Strategy, parse_strategy  # noqa: E402
from aba.worlds import WorldSpec  # noqa: E402

RANDOM_PER_WORLD = 20
TOP_K = 5
VARIANTS = ("v0_nominal", "v0_effective", "v1_nominal", "v1_effective", "v2_clusters", "v3_nominal", "v3_effective")
LABELS = {"v0_nominal": "V0 nom.", "v0_effective": "V0 eff.", "v1_nominal": "V1 nom.", "v1_effective": "V1 eff.",
          "v2_clusters": "V2 clusters", "v3_nominal": "V3 nom.", "v3_effective": "V3 eff."}
RULES = ([(f"dsr_{v}", f"DSR {LABELS[v]}") for v in VARIANTS] + [(f"dsr_s_{v}", f"DSR+S {LABELS[v]}") for v in VARIANTS]
         + [("t3", "t > 3"), ("auditor", "Auditor")])
SEARCHERS = (("claude-haiku-5-5", "Haiku 5.5"), ("claude-sonnet-5-5", "Sonnet 5.5"), ("llm", "Both LLMs"),
             ("random", "Random (20 per world)"), ("top5_equal", "Top-five rule"),
             ("top5_inverse_vol", "Top-five rule, inverse vol"))
ARMS = (("signflip", "Arm S: sign-flip worlds (no edge), share admitted"),
        ("planted1.00", "Arm P: planted Sharpe ratio 1.0, power"),
        ("planted0.50", "Arm P: planted Sharpe ratio 0.5, power"))


def decisions(trials: pd.DataFrame, best: int, floor: float, screen: pd.DataFrame) -> dict:
    out = dsr_variants(trials, best, floor_var=floor, screen=screen)
    flat = {f"dsr_{v}": out["proposed"][v]["admit"] for v in VARIANTS}
    flat |= {f"dsr_s_{v}": out["with_screen"][v]["admit"] for v in VARIANTS}
    t = metrics.t_stat(trials[best])
    flat["t3"] = None if np.isnan(t) else bool(t > 3)
    return flat


def holds(factors, signs, timing: str, planted_id: str | None) -> dict:
    """Does a strategy hold the planted factor, and with the right sign (long, or any sign under tsmom12)?"""
    if planted_id is None:
        return {"holds": None, "holds_right_sign": None}
    pos = dict(zip(factors, signs))
    held = planted_id in pos
    return {"holds": held, "holds_right_sign": held and (pos[planted_id] == 1 or timing == "tsmom12")}


def random_search(design: pd.DataFrame, bench: pd.Series, seed: int, budget: int) -> tuple[pd.DataFrame, dict]:
    """The Pilot B random baseline, run in memory: valid trials and each trial's strategy."""
    agent, ids = RandomSearch(ids=list(design.columns), seed=seed), set(design.columns)
    cols, ir, strategies = {}, {}, {}
    for step in range(1, budget + 1):
        s = parse_strategy(agent.propose("")[1], ids)
        stats, ex = evaluate_design(design, bench, s)
        if stats["ir_ann"] == stats["ir_ann"]:
            cols[step], ir[step], strategies[step] = ex, stats["ir_ann"], s
    return pd.DataFrame(cols), {"ir": ir, "strategies": strategies}


def top_five(design: pd.DataFrame, bench: pd.Series, weighting: str) -> tuple[pd.DataFrame, Strategy]:
    ir = {f: metrics.annualised(metrics.sharpe((design[f] - bench).dropna())) for f in design.columns}
    top = sorted(ir, key=lambda f: ir[f] if ir[f] == ir[f] else -np.inf, reverse=True)[:TOP_K]
    s = Strategy(tuple(top), (1,) * TOP_K, weighting, "none")
    return pd.DataFrame({1: evaluate_design(design, bench, s)[1]}), s


def baselines(design: pd.DataFrame, screen: pd.DataFrame, world_seed: int, planted_id: str | None,
              budget: int) -> dict:
    bench = benchmark(design)
    runs = [random_search(design, bench, world_seed * 100 + k, budget) for k in range(1, RANDOM_PER_WORLD + 1)]
    floor = float(pd.concat([t for t, _ in runs], axis=1).apply(metrics.sharpe).dropna().var())
    rows = []
    for trials, info in runs:
        best = max(info["ir"], key=info["ir"].get)
        s = info["strategies"][best]
        rows.append({"searcher": "random", **decisions(trials, best, floor, screen), "auditor": None,
                     **holds(s.factors, s.signs, s.timing, planted_id)})
    for weighting in ("equal", "inverse_vol"):
        trials, s = top_five(design, bench, weighting)
        rows.append({"searcher": f"top5_{weighting}", **decisions(trials, 1, floor, screen), "auditor": None,
                     **holds(s.factors, s.signs, s.timing, planted_id)})
    return {"world_seed": world_seed, "floor_var_sr": floor, "rows": rows}


def score_search(run_dir: Path, panels: dict, split: Split) -> tuple[list[dict], list[str]]:
    """Rows for one LLM search and for the baselines in its world, plus any failed check."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    w = json.loads((run_dir / "world.json").read_text(encoding="utf-8"))
    spec = WorldSpec(w["kind"], w["world_seed"], w["target_sr"])
    home = panels[summary["market"]].loc[:split.design[1]]
    world = spec.build(home, split.design)
    mask = make_mask(list(home.columns), seed=w["mask_seed"])
    design, screen = masked_panel(world.design, mask), screen_series(world.design)
    planted_id = mask.to_id[world.planted_factor] if world.planted_factor else None
    problems = []
    if world.planted_factor != w["planted_factor"] or planted_id != w["planted_id"]:
        problems.append("planted factor differs from world.json")
    tag = {"search_id": run_dir.name, "market": summary["market"], "arm": spec.label, "world_seed": spec.seed}
    base = baselines(design, screen, spec.seed, planted_id, summary["budget"])
    base_rows = [{**tag, **row} for row in base["rows"]]
    excluded = lambda why: [{**tag, "searcher": summary["agent"], "excluded": why}, *base_rows]
    ledger, series = run_dir / "ledger.jsonl", run_dir / "series"
    if not verify(ledger, series):
        return excluded("ledger or series files do not verify"), [*problems, "ledger does not verify"]
    trials, records = trial_matrix(ledger, series)
    records = [r for r in records if r["stats"]["ir_ann"] == r["stats"]["ir_ann"]]
    if not mask_check(records, world.design, mask, split):
        problems.append("unmasking does not reproduce the logged design IRs")
    if not records or any(r.get("event") == "aborted" for r in read(ledger)):
        return excluded("aborted or no valid trial"), problems
    ir = {r["trial"]: r["stats"]["ir_ann"] for r in records}
    best = max(ir, key=ir.get)
    if best != summary.get("best_trial"):
        problems.append("best trial differs from summary.json")
    strat = next(r["strategy"] for r in records if r["trial"] == best)
    llm = {"searcher": summary["agent"],
           **decisions(trials[[r["trial"] for r in records]], best, base["floor_var_sr"], screen),
           "auditor": (summary.get("audit") or {}).get("admit"),
           **holds(strat["factors"], strat["signs"], strat["timing"], planted_id)}
    return [{**tag, **llm}, *base_rows], problems


def cell(values: list) -> str:
    v = [x for x in values if x is not None]
    if not v:
        return "–"
    k, n = int(sum(v)), len(v)
    lo, hi = metrics.wilson_interval(k, n)
    return f"{k}/{n} ({100 * lo:.0f}–{100 * hi:.0f}%)"


def outcome(row: dict, rule: str, arm: str):
    """Arm S: admitted. Arm P: admitted and holding the planted factor with the right sign."""
    admit = row.get(rule)
    if admit is None or arm == "signflip":
        return admit
    return bool(admit and row["holds_right_sign"])


def members(df: pd.DataFrame, searcher: str) -> pd.DataFrame:
    if searcher == "llm":
        return df[df.searcher.str.startswith("claude-")]
    return df[df.searcher == searcher]


def table(df: pd.DataFrame, arm: str) -> str:
    g = df[(df.arm == arm) & df.excluded.isna()]
    present = [(s, label) for s, label in SEARCHERS if len(members(g, s))]
    rows = ["| Rule | " + " | ".join(label for _, label in present) + " |", "|:--|" + "--:|" * len(present)]
    if arm != "signflip":
        for key, label in (("holds", "Best trial holds the planted factor"),
                           ("holds_right_sign", "... with the right sign")):
            rows.append(f"| {label} | " + " | ".join(cell(list(members(g, s)[key])) for s, _ in present) + " |")
    for rule, label in RULES:
        vals = [cell([outcome(r, rule, arm) for r in members(g, s).to_dict("records")]) for s, _ in present]
        rows.append(f"| {label} | " + " | ".join(vals) + " |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    split = Split()
    panels = close_later_periods(load_panels(args.data_dir), split)
    dirs = sorted(d for d in args.results.iterdir() if (d / "world.json").exists() or (d / "ledger.jsonl").exists())
    runs = [d for d in dirs if (d / "summary.json").exists() and (d / "world.json").exists()]
    unfinished = [d.name for d in dirs if d not in runs]
    rows, problems = [], {}
    for run_dir in runs:
        try:
            r, p = score_search(run_dir, panels, split)
        except Exception as exc:  # noqa: BLE001 - one unreadable search is reported, not fatal
            r, p = [], [f"not scored: {type(exc).__name__}: {exc}"]
        rows += r
        if p:
            problems[run_dir.name] = p
    df = pd.DataFrame(rows, columns=sorted({k for r in rows for k in r} | {"excluded", "arm", "search_id"}))
    excluded = sorted(df.loc[df.excluded.notna(), "search_id"])
    md = [f"# Pilot C results ({len(runs)} finished LLM searches)", "",
          ("Cells: count / searches (Wilson 95% interval). Random-search intervals treat the 20 searches in a "
           "world as independent, which they are not."), ""]
    for arm, title in ARMS:
        if len(df) and (df.arm == arm).any():
            md += [f"## {title}", table(df, arm), ""]
    md += [f"Excluded LLM searches: {', '.join(excluded) or 'none'}",
           f"Unfinished searches (no summary.json): {', '.join(unfinished) or 'none'}",
           f"Failed checks: {json.dumps(problems) if problems else 'none'}"]
    (args.results / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (args.results / "analysis.json").write_text(json.dumps({"problems": problems, "unfinished": unfinished,
                                                            "rows": rows}, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
