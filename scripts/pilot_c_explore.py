"""Pilot C, exploratory analysis (not pre-registered). Two questions raised by the registered tables.

1. Why does the DSR that counts the 148 screen factors (DSR+S) reject the agents' best trials even
   when they hold a planted edge? Report the median variance of monthly Sharpe ratios that DSR+S V0
   uses, against the variance within the agent's trials and within the screen factors.
2. Does a DSR that counts the screen factors but takes its variance from the screen factors alone
   control false admissions? Report admissions per arm for the LLM searches and the top-five rule.

Usage: python -P scripts/pilot_c_explore.py --data-dir <jkp dir> --results results/pilot-c-2026-12
Writes exploratory.md in the results folder.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import metrics  # noqa: E402
from aba.data import Split, benchmark, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import dsr_variants, screen_series, trial_matrix  # noqa: E402
from aba.masking import make_mask, masked_panel  # noqa: E402
from aba.worlds import WorldSpec  # noqa: E402

_spec = importlib.util.spec_from_file_location("pilot_c_analyse", Path(__file__).with_name("pilot_c_analyse.py"))
pca = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pca)


def sr_var(frame) -> float:
    return float(frame.apply(lambda c: metrics.sharpe(c.dropna())).var())


def explore_search(run_dir: Path, panels: dict, split: Split) -> list[dict]:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    w = json.loads((run_dir / "world.json").read_text(encoding="utf-8"))
    home = panels[s["market"]].loc[:split.design[1]]
    world = WorldSpec(w["kind"], w["world_seed"], w["target_sr"]).build(home, split.design)
    mask = make_mask(list(home.columns), seed=w["mask_seed"])
    design, screen = masked_panel(world.design, mask), screen_series(world.design)
    planted_id = mask.to_id[world.planted_factor] if world.planted_factor else None
    trials, records = trial_matrix(run_dir / "ledger.jsonl", run_dir / "series")
    records = [r for r in records if r["stats"]["ir_ann"] == r["stats"]["ir_ann"]]
    trials = trials[[r["trial"] for r in records]]
    best = max(records, key=lambda r: r["stats"]["ir_ann"])
    top5, s5 = pca.top_five(design, benchmark(design), "equal")
    var_screen = sr_var(screen)
    rows = []
    for searcher, x_set, best_col, strat in (
            ("llm", trials, best["trial"], best["strategy"]),
            ("top5", top5, 1, {"factors": s5.factors, "signs": s5.signs, "timing": s5.timing})):
        n = x_set.shape[1] + screen.shape[1]
        admit = bool(metrics.deflated_sharpe(x_set[best_col], n, var_screen) > 0.95)
        if planted_id is not None:
            admit = admit and pca.holds(strat["factors"], strat["signs"], strat["timing"], planted_id)["holds_right_sign"]
        rows.append({"arm": s["world_spec"]["label"], "searcher": searcher, "admit_screen_var": admit,
                     "var_used_dsr_s_v0": dsr_variants(x_set, best_col, screen=screen)["with_screen"]["v0_nominal"]["var_sr"],
                     "var_within_trials": sr_var(x_set) if x_set.shape[1] > 1 else float("nan"),
                     "var_within_screen": var_screen})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    args = ap.parse_args()
    split = Split()
    panels = close_later_periods(load_panels(args.data_dir), split)
    rows = []
    for run_dir in sorted(d for d in args.results.iterdir() if (d / "summary.json").exists()):
        rows += explore_search(run_dir, panels, split)
    md = ["# Pilot C, exploratory analysis (not pre-registered)", "",
          "## 1. Variance of monthly Sharpe ratios used by DSR+S V0 (median over searches)", "",
          "| Arm | Searcher | Used by DSR+S V0 | Within the searcher's trials | Within the 148 screen factors |",
          "|:--|:--|--:|--:|--:|"]
    groups = sorted({(r["arm"], r["searcher"]) for r in rows})
    for arm, who in groups:
        g = [r for r in rows if r["arm"] == arm and r["searcher"] == who]
        med = lambda k: statistics.median(r[k] for r in g if r[k] == r[k]) if any(r[k] == r[k] for r in g) else float("nan")
        md.append(f"| {arm} | {who} | {med('var_used_dsr_s_v0'):.4f} | {med('var_within_trials'):.4f} | "
                  f"{med('var_within_screen'):.4f} |")
    md += ["", "## 2. DSR with N = trials + 148 and the screen factors' variance only (threshold 0.95)", "",
           "Arm S: share admitted. Arm P: share admitted and holding the planted factor with the right sign.", "",
           "| Arm | Searcher | Admitted |", "|:--|:--|--:|"]
    for arm, who in groups:
        v = [r["admit_screen_var"] for r in rows if r["arm"] == arm and r["searcher"] == who]
        lo, hi = metrics.wilson_interval(sum(v), len(v))
        md.append(f"| {arm} | {who} | {sum(v)}/{len(v)} ({100 * lo:.0f}–{100 * hi:.0f}%) |")
    (args.results / "exploratory.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
