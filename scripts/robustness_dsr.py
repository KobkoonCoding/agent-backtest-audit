"""Pilot B admissions under four choices of the DSR's variance term (existing ledgers, no LLM calls).

V0 is the published rule and must reproduce every published DSR value; V1 floors the variance at
that of random search in the same world; V2 uses one trial per correlation cluster; V3 floors it at
1/T. Each on the proposed trials and with the factor screen added (DSR+S).
Usage: python -P scripts/robustness_dsr.py --data-dir <jkp dir> --llm results/pilot-llm-2026-12 \
    --random results/baseline-random-2026-12 --out results/pilot-llm-2026-12/robustness
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aba import metrics  # noqa: E402
from aba.data import Split, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import dsr_variants, screen_series, trial_matrix  # noqa: E402
from aba.worlds import sign_flip  # noqa: E402
from reevaluate import parse_sid  # noqa: E402
from tables import AGENT_NAMES, share  # noqa: E402

VARIANTS = ("v0_nominal", "v0_effective", "v1_nominal", "v1_effective", "v2_clusters",
            "v3_nominal", "v3_effective")
LABELS = {"v0_nominal": "V0 nom.", "v0_effective": "V0 eff.", "v1_nominal": "V1 nom.",
          "v1_effective": "V1 eff.", "v2_clusters": "V2 clusters", "v3_nominal": "V3 nom.",
          "v3_effective": "V3 eff."}
SETS = {"proposed": "DSR", "with_screen": "DSR+S"}
PUBLISHED = {("proposed", "v0_nominal"): "dsr_nominal", ("proposed", "v0_effective"): "dsr_effective",
             ("with_screen", "v0_nominal"): "dsr_screen_nominal",
             ("with_screen", "v0_effective"): "dsr_screen_effective"}
SENSITIVITY_RHO = (0.75, 0.5, 0.25)        # cut distance sqrt((1 - rho) / 2)


@dataclass(frozen=True)
class Run:
    path: Path
    market: str
    agent: str
    world: str
    seed: int
    summary: dict


def load_runs(base: Path) -> list[Run]:
    runs = []
    for d in sorted(p for p in base.iterdir() if (p / "summary_v2.json").exists()):
        market, agent, world, seed = parse_sid(d.name)
        runs.append(Run(d, market, agent, world, seed,
                        json.loads((d / "summary_v2.json").read_text(encoding="utf-8"))))
    return runs


def world_key(run: Run) -> tuple:
    return (run.market, "real") if run.world == "real" else (run.market, "signflip", run.seed)


def design_panel(panels: dict, run: Run, split: Split) -> pd.DataFrame:
    home = panels[run.market]
    if run.world == "signflip":
        home = sign_flip(home, seed=10_000 + run.seed)
    return home.loc[split.design[0]:split.design[1]]


def valid_trials(run: Run) -> pd.DataFrame:
    trials, records = trial_matrix(run.path / "ledger.jsonl", run.path / "series")
    keep = [r["trial"] for r in records if r["stats"]["ir_ann"] == r["stats"]["ir_ann"]]
    return trials[keep]


def random_floors(runs: list[Run]) -> dict:
    """Cross-trial variance of monthly Sharpe ratios of random-search trials, by world.

    Keys: (market, "real") pools the 100 searches in the one real world; (market, "signflip", seed)
    is the one random search in that sign-flip world; (market, "signflip", "all") pools all 100
    sign-flip worlds of the market (the world-type alternative).
    """
    pools: dict[tuple, list[float]] = {}
    for run in runs:
        srs = list(valid_trials(run).apply(metrics.sharpe).dropna())
        pools.setdefault(world_key(run), []).extend(srs)
        if run.world == "signflip":
            pools.setdefault((run.market, "signflip", "all"), []).extend(srs)
    return {k: {"var_sr": float(np.var(v, ddof=1)), "trials": len(v)} for k, v in pools.items()}


def evaluate(run: Run, panels: dict, split: Split, floors: dict) -> dict:
    trials = valid_trials(run)
    best = run.summary["best_trial"]
    screen = screen_series(design_panel(panels, run, split))
    floor = floors[world_key(run)]["var_sr"]
    out = dsr_variants(trials, best, floor_var=floor, screen=screen)
    row = {"search_id": run.path.name, "agent": run.agent, "market": run.market, "world": run.world,
           "seed": run.seed, "best_trial": best, "months": out["months"], "floor_var_sr": floor,
           "admit_t3": run.summary.get("admit_t3"),
           "audit_admit": (run.summary.get("audit") or {}).get("admit"),
           "proposed": out["proposed"], "with_screen": out["with_screen"]}
    if run.world == "signflip":
        alt = floors[(run.market, "signflip", "all")]["var_sr"]
        x = trials[best]
        row["v1_world_type"] = {}
        for name in SETS:
            for count in ("nominal", "effective"):
                v0 = out[name][f"v0_{count}"]
                dsr = metrics.deflated_sharpe(x, v0["n"], max(v0["var_sr"], alt)) if not np.isnan(v0["n"]) else np.nan
                row["v1_world_type"][f"{name}_{count}"] = {"dsr": round(dsr, 4),
                                                           "admit": None if np.isnan(dsr) else bool(dsr > 0.95)}
    row["cut_sensitivity"] = {}
    for rho in SENSITIVITY_RHO:
        cut = float(np.sqrt((1 - rho) / 2))
        v2 = dsr_variants(trials, best, screen=screen, cut=cut)
        row["cut_sensitivity"][str(rho)] = {name: {k: v2[name]["v2_clusters"][k] for k in ("n", "dsr", "admit")}
                                            for name in SETS}
    return row


def missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def v0_mismatches(row: dict, summary: dict) -> list[str]:
    bad = []
    for (name, variant), key in PUBLISHED.items():
        mine, pub = row[name][variant]["dsr"], summary.get(key)
        if not ((missing(mine) and missing(pub)) or mine == pub):
            bad.append(f"{row['search_id']} {key}: {mine} != {pub}")
        if row[name][variant]["admit"] != summary.get(f"admit_{key}"):
            bad.append(f"{row['search_id']} admit_{key}")
    return bad


GROUPS = [(w, a) for w in ("real", "signflip") for a in AGENT_NAMES]


def column(df: pd.DataFrame, world: str, agent: str, values) -> str:
    g = df[(df.world == world) & (df.agent == agent)]
    return share(pd.Series(list(values(g)), dtype=object)) if len(g) else "–"


def table_variants(df: pd.DataFrame) -> str:
    present = [(w, a) for w, a in GROUPS if len(df[(df.world == w) & (df.agent == a)])]
    head = "| Rule | " + " | ".join(f"{'Real' if w == 'real' else 'Sign-flip'} {AGENT_NAMES[a]}" for w, a in present) + " |"
    rows = [head, "|:--|" + "--:|" * len(present)]
    for name, set_label in SETS.items():
        for variant in VARIANTS:
            cells = [column(df, w, a, lambda g, n=name, v=variant: (r[n][v]["admit"] for r in g.to_dict("records")))
                     for w, a in present]
            rows.append(f"| {set_label} {LABELS[variant]} | " + " | ".join(cells) + " |")
    for key, label in (("admit_t3", "t > 3"), ("audit_admit", "Auditor")):
        cells = [column(df, w, a, lambda g, k=key: g[k]) for w, a in present]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_world_type_floor(df: pd.DataFrame) -> str:
    sf = df[df.world == "signflip"]
    rows = ["| Sign-flip search | DSR V1 nom. | DSR V1 eff. | DSR+S V1 nom. | DSR+S V1 eff. |", "|:--|--:|--:|--:|--:|"]
    for a in AGENT_NAMES:
        g = sf[sf.agent == a]
        if len(g):
            cells = [share(pd.Series([r["v1_world_type"][k]["admit"] for r in g.to_dict("records")], dtype=object))
                     for k in ("proposed_nominal", "proposed_effective", "with_screen_nominal", "with_screen_effective")]
            rows.append(f"| {AGENT_NAMES[a]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_cut_sensitivity(df: pd.DataFrame) -> str:
    present = [(w, a) for w, a in GROUPS if len(df[(df.world == w) & (df.agent == a)])]
    rows = ["| Cut at the distance of ρ | Set | " + " | ".join(f"{'Real' if w == 'real' else 'Sign-flip'} {AGENT_NAMES[a]}"
                                                  for w, a in present) + " |",
            "|:--|:--|" + "--:|" * len(present)]
    for rho in SENSITIVITY_RHO:
        for name, set_label in SETS.items():
            cells = [column(df, w, a, lambda g, r_=str(rho), n=name: (r["cut_sensitivity"][r_][n]["admit"]
                                                                     for r in g.to_dict("records")))
                     for w, a in present]
            rows.append(f"| {rho} | {set_label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def fmt(v, nd=3) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def table_signflip_detail(df: pd.DataFrame) -> str:
    """Inputs behind each LLM sign-flip decision: variances in annualised Sharpe-ratio units."""
    ann = lambda var: "–" if missing(var) else fmt(np.sqrt(var) * np.sqrt(12), 3)
    rows = ["| Search | T | own SD | V1 floor SD | 1/T SD | clusters | DSR V0 nom. | V1 nom. | V2 | V3 nom. |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    llm = df[(df.world == "signflip") & (df.agent != "random")].sort_values(["market", "agent"])
    for r in llm.to_dict("records"):
        p = r["proposed"]
        rows.append(f"| {r['market'].upper()} {AGENT_NAMES[r['agent']]} s{r['seed']} | {r['months']} | "
                    f"{ann(p['v0_nominal']['var_sr'])} | {ann(r['floor_var_sr'])} | {ann(1 / r['months'])} | "
                    f"{int(p['v2_clusters']['n'])} | {fmt(p['v0_nominal']['dsr'])} | {fmt(p['v1_nominal']['dsr'])} | "
                    f"{fmt(p['v2_clusters']['dsr'])} | {fmt(p['v3_nominal']['dsr'])} |")
    return "\n".join(rows)


def published_table3(path: Path) -> dict:
    """Cells of the published Table 3, keyed by (world, search, column)."""
    section = path.read_text(encoding="utf-8").split("## Table 3")[1].split("##")[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    out = {}
    for line in lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        for h, c in zip(head[3:], cells[3:]):
            out[(cells[0], cells[1], h)] = c
    return out


def check_table3(df: pd.DataFrame, published: dict) -> list[str]:
    cols = {"DSR nom.": ("proposed", "v0_nominal"), "DSR eff.": ("proposed", "v0_effective"),
            "DSR+S nom.": ("with_screen", "v0_nominal"), "DSR+S eff.": ("with_screen", "v0_effective")}
    bad = []
    for w, a in GROUPS:
        wl = "Real" if w == "real" else "Sign-flip"
        for col, (name, variant) in cols.items():
            mine = column(df, w, a, lambda g, n=name, v=variant: (r[n][v]["admit"] for r in g.to_dict("records")))
            if published.get((wl, AGENT_NAMES[a], col)) != mine:
                bad.append(f"{wl} {AGENT_NAMES[a]} {col}: {mine} != {published.get((wl, AGENT_NAMES[a], col))}")
    return bad


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--llm", required=True, type=Path)
    ap.add_argument("--random", required=True, type=Path)
    ap.add_argument("--published", type=Path, default=Path("results/pilot-tables.md"))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    split = Split()
    panels = close_later_periods(load_panels(args.data_dir), split)
    llm_runs, random_runs = load_runs(args.llm), load_runs(args.random)
    floors = random_floors(random_runs)
    rows, mismatches = [], []
    for i, run in enumerate(llm_runs + random_runs):
        row = evaluate(run, panels, split, floors)
        mismatches += v0_mismatches(row, run.summary)
        rows.append(row)
        if i % 50 == 0:
            print(f"{i + 1}/{len(llm_runs) + len(random_runs)} {run.path.name}", flush=True)
    df = pd.DataFrame(rows)
    mismatches += check_table3(df, published_table3(args.published))
    args.out.mkdir(parents=True, exist_ok=True)
    floor_rows = {"|".join(map(str, k)): v for k, v in floors.items() if k[1] == "real" or k[2] in (1, "all")}
    (args.out / "dsr-variants.json").write_text(json.dumps(clean({
        "v0_mismatches": mismatches, "floors": floor_rows, "cluster_cut_distance": metrics.CLUSTER_CUT,
        "searches": rows}), indent=1), encoding="utf-8")
    md = ["## DSR variance variants: admissions of the best trial (k/n)", table_variants(df), "",
          "## V1 with the world-type floor (all 100 random sign-flip worlds of the market)",
          table_world_type_floor(df), "",
          "## V2 cluster-cut sensitivity", table_cut_sensitivity(df), "",
          "## LLM sign-flip searches: inputs (annualised Sharpe-ratio SDs) and DSR values",
          table_signflip_detail(df), "",
          f"V0 check against summary_v2.json and the published Table 3: {len(mismatches)} mismatches"]
    (args.out / "dsr-variants.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    if mismatches:
        print("\n".join(mismatches[:20]))
        raise SystemExit("V0 does not reproduce the published values")


if __name__ == "__main__":
    main()
