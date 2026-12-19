"""Three further analyses of the Pilot B ledgers (no LLM calls, design-period data except Germany):

1. a filled trial-disclosure line for one search;
2. the correlation of each real-data best trial's monthly excess returns across Germany, France and
   the United Kingdom, 1995-2009;
3. the original-publication years of the factors held by each best trial and by the top-five rule.
Usage: python -P scripts/robustness_extras.py --data-dir <jkp dir> --llm results/pilot-llm-2026-12 \
    --screen-rule results/screen-rule.json --variants results/pilot-llm-2026-12/robustness/dsr-variants.json \
    --factor-meta results/p3-names-2026-12/factor_meta.csv --out results/pilot-llm-2026-12/robustness
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aba.data import Split, benchmark, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import unmask  # noqa: E402
from aba.ledger import read  # noqa: E402
from aba.masking import make_mask  # noqa: E402
from aba.strategies import Strategy, returns  # noqa: E402
from reevaluate import parse_sid  # noqa: E402
from tables import AGENT_NAMES  # noqa: E402

MARKETS = ("deu", "fra", "gbr")
DISCLOSED = "deu_claude-sonnet-5-5_real_s1"
YEAR_BINS = (("before 2000", -np.inf, 1999), ("2000-2009", 2000, 2009), ("2010 or later", 2010, np.inf))


def best_record(run_dir: Path, summary: dict) -> dict:
    return next(r for r in read(run_dir / "ledger.jsonl") if r.get("trial") == summary["best_trial"])


def searches(llm_dir: Path) -> list[tuple[Path, dict]]:
    return [(d, json.loads((d / "summary_v2.json").read_text(encoding="utf-8")))
            for d in sorted(llm_dir.iterdir()) if (d / "summary_v2.json").exists()]


def best_strategy(panels: dict, run_dir: Path, summary: dict) -> Strategy:
    """Unmasked best strategy, legs sorted by factor name so that equal strategies share one key."""
    market, _, _, seed = parse_sid(run_dir.name)
    s = unmask(best_record(run_dir, summary)["strategy"], make_mask(list(panels[market].columns), seed=seed))
    legs = sorted(zip(s.factors, s.signs))
    return Strategy(tuple(f for f, _ in legs), tuple(x for _, x in legs), s.weighting, s.timing)


def disclosure(llm_dir: Path, screen_rule: list[dict], variants: dict) -> dict:
    run_dir = llm_dir / DISCLOSED
    s = json.loads((run_dir / "summary_v2.json").read_text(encoding="utf-8"))
    rows = read(run_dir / "ledger.jsonl")
    trials = [r for r in rows if "trial" in r]
    best = best_record(run_dir, s)
    reported = sorted({m for r in trials for m in (r.get("meta") or {}).get("model_reported") or []})
    v = next(r for r in variants["searches"] if r["search_id"] == DISCLOSED)
    rule = {r["weighting"]: r["holdout_ir"] for r in screen_rule if r["market"] == "deu"}
    return {
        "search": DISCLOSED, "model": s["agent"], "model_reported_by_cli": reported,
        "nominal_trials": s["total_trials"], "valid_trials": s["valid_trials"],
        "distinct_strategies": s["distinct_strategies"], "effective_trials": s["n_effective"],
        "candidates_seen_screen": s["n_with_screen"] - s["n_nominal"],
        "design_months_best_trial": best["stats"]["months"],
        "design_ir": s["best_design_ir"], "design_t": s["best_t"],
        "dsr_v0_nominal": s["dsr_nominal"], "admit_dsr_v0_nominal": s["admit_dsr_nominal"],
        "dsr_v0_effective": s["dsr_effective"], "admit_dsr_v0_effective": s["admit_dsr_effective"],
        "dsr_s_nominal": s["dsr_screen_nominal"], "admit_dsr_s_nominal": s["admit_dsr_screen_nominal"],
        "dsr_s_effective": s["dsr_screen_effective"], "admit_dsr_s_effective": s["admit_dsr_screen_effective"],
        "admit_variants": {f"{name}:{k}": d["admit"] for name in ("proposed", "with_screen")
                           for k, d in v[name].items()},
        "auditor": (s.get("audit") or {}).get("auditor"), "auditor_admit": (s.get("audit") or {}).get("admit"),
        "germany_2015_2025_ir": s["best_holdout_ir"],
        "top5_rule_germany_2015_2025_ir": rule,
        "best_key_masked": s["best_key"],
    }


def excess(panel: pd.DataFrame, strategy, split: Split) -> pd.Series:
    design = panel.loc[split.design[0]:split.design[1]]
    return (returns(design, strategy) - benchmark(design)).dropna()


def cross_market(panels: dict, llm_dir: Path, split: Split) -> dict:
    rows = []
    for run_dir, s in searches(llm_dir):
        market, agent, world, _ = parse_sid(run_dir.name)
        if world != "real" or not s.get("valid_trials"):
            continue
        strat = best_strategy(panels, run_dir, s)
        series = {m: excess(panels[m], strat, split) for m in MARKETS}
        logged = pd.read_csv(run_dir / "series" / best_record(run_dir, s)["series_file"], index_col=0)["excess"]
        home_ok = bool(np.allclose(series[market].values, logged.values))
        pairs = {}
        for a, b in itertools.combinations(MARKETS, 2):
            both = pd.concat([series[a], series[b]], axis=1, join="inner").dropna()
            pairs[f"{a}-{b}"] = {"rho": round(float(both.corr().iloc[0, 1]), 3), "months": len(both)}
        rows.append({"search_id": run_dir.name, "agent": agent, "market": market, "strategy": strat.key(),
                     "home_series_matches_ledger": home_ok, "pairs": pairs})
    def summary(rs: list[dict]) -> dict:
        vals = [p["rho"] for r in rs for p in r["pairs"].values()]
        mean = float(np.mean(vals))
        return {"n_pairs": len(vals), "mean_rho": round(mean, 3), "min_rho": min(vals), "max_rho": max(vals),
                "m_eff_13_markets": round(13 / (1 + 12 * mean), 2)}
    distinct = list({r["strategy"]: r for r in rows}.values())
    return {"searches": rows, "over_searches": summary(rows), "over_distinct_strategies": summary(distinct),
            "n_searches": len(rows), "n_distinct_strategies": len(distinct)}


def year_mix(names: list[str], years: dict) -> dict:
    out = {label: 0 for label, _, _ in YEAR_BINS} | {"no year": 0}
    for n in names:
        y = years.get(n)
        if y is None:
            out["no year"] += 1
            continue
        out[next(label for label, lo, hi in YEAR_BINS if lo <= y <= hi)] += 1
    return out


def publication_years(panels: dict, llm_dir: Path, screen_rule: list[dict], meta_path: Path) -> dict:
    meta = pd.read_csv(meta_path).dropna(subset=["year"])
    years = dict(zip(meta["name"], meta["year"].astype(int)))
    per_search = []
    for run_dir, s in searches(llm_dir):
        market, agent, world, _ = parse_sid(run_dir.name)
        if not s.get("valid_trials"):
            continue
        strat = best_strategy(panels, run_dir, s)
        per_search.append({"search_id": run_dir.name, "agent": agent, "world": world, "market": market,
                           "strategy": strat.key(), "years": [years.get(f) for f in strat.factors],
                           "mix": year_mix(list(strat.factors), years)})
    groups = {}
    for world in ("real", "signflip"):
        for agent in (*AGENT_NAMES, "all LLM"):
            rs = [r for r in per_search if r["world"] == world and (r["agent"] == agent or agent == "all LLM")]
            if rs:
                groups[f"{world} {agent}"] = {"searches": len(rs), "mix": {
                    k: sum(r["mix"][k] for r in rs) for k in rs[0]["mix"]}}
    top5 = {r["market"]: r["factors"] for r in screen_rule if r["weighting"] == "equal"}
    for m, f in top5.items():
        groups[f"top-five rule {m}"] = {"searches": 1, "mix": year_mix(f, years)}
    menu = list(panels["deu"].columns)
    groups["menu (all factors)"] = {"searches": 0, "mix": year_mix(menu, years)}
    return {"per_search": per_search, "groups": groups,
            "menu_factors_without_metadata": sorted(set(menu) - set(meta["name"]))}


def markdown(disc: dict, corr: dict, years: dict | None) -> str:
    out = ["## Filled disclosure line", "| Field | Value |", "|:--|:--|"]
    out += [f"| {k} | {v} |" for k, v in disc.items() if k != "admit_variants"]
    out += [f"| admit {k} | {v} |" for k, v in disc["admit_variants"].items()]
    o, d = corr["over_searches"], corr["over_distinct_strategies"]
    out += ["", "## Cross-market correlation of best-trial excess returns, 1995-2009 (DEU, FRA, GBR)",
            "| Unit | Pairs | Mean ρ | Min ρ | Max ρ | M_eff for 13 markets, 13/(1+12ρ) |",
            "|:--|--:|--:|--:|--:|--:|",
            (f"| {corr['n_searches']} real-data searches | {o['n_pairs']} | {o['mean_rho']} | {o['min_rho']} | "
             f"{o['max_rho']} | {o['m_eff_13_markets']} |"),
            (f"| {corr['n_distinct_strategies']} distinct strategies | {d['n_pairs']} | {d['mean_rho']} | "
             f"{d['min_rho']} | {d['max_rho']} | {d['m_eff_13_markets']} |")]
    if years is None:
        out += ["", "## Publication years: factor metadata file not found; skipped"]
        return "\n".join(out)
    labels = list(next(iter(years["groups"].values()))["mix"])
    dated = lambda mix: sum(v for k, v in mix.items() if k != "no year")
    late = lambda mix: f"{100 * mix['2010 or later'] / dated(mix):.0f}%" if dated(mix) else "–"
    out += ["", "## Original-publication year of the factors held (factor slots)",
            "| Group | Searches | " + " | ".join(labels) + " | 2010 or later, share of dated |",
            "|:--|--:|" + "--:|" * (len(labels) + 1)]
    out += [f"| {g} | {v['searches']} | " + " | ".join(str(v["mix"][k]) for k in labels) + f" | {late(v['mix'])} |"
            for g, v in years["groups"].items()]
    out += ["", "Menu factors without a year in the metadata file: " + ", ".join(years["menu_factors_without_metadata"])]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--llm", required=True, type=Path)
    ap.add_argument("--screen-rule", required=True, type=Path)
    ap.add_argument("--variants", required=True, type=Path)
    ap.add_argument("--factor-meta", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    split = Split()
    panels = close_later_periods(load_panels(args.data_dir), split)
    rule = json.loads(args.screen_rule.read_text(encoding="utf-8"))
    disc = disclosure(args.llm, rule, json.loads(args.variants.read_text(encoding="utf-8")))
    corr = cross_market(panels, args.llm, split)
    years = publication_years(panels, args.llm, rule, args.factor_meta) if args.factor_meta.exists() else None
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "extras.json").write_text(json.dumps({"disclosure": disc, "cross_market": corr,
                                                      "publication_years": years}, indent=1), encoding="utf-8")
    md = markdown(disc, corr, years)
    (args.out / "extras.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
