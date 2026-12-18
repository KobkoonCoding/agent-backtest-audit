"""Aggregate search summaries into the pilot tables.

Usage: python -P scripts/aggregate.py results/pilot-llm-2026-12 results/baseline-random-2026-12 results/pilot-tables.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load(dir_: Path) -> pd.DataFrame:
    """One row per finished run; summary_v2.json (current re-evaluation) is required for each."""
    rows = []
    for run in sorted(p for p in Path(dir_).iterdir() if (p / "summary.json").exists()):
        f = run / "summary_v2.json"
        if not f.exists():
            raise SystemExit(f"{run.name}: not re-evaluated; run scripts/reevaluate.py first")
        d = json.loads(f.read_text(encoding="utf-8"))
        audit = d.pop("audit", None) or {}
        d["audit_admit"] = audit.get("admit")
        rows.append(d)
    df = pd.DataFrame(rows)
    if len(df) and df.get("eval_version", pd.Series([None])).nunique(dropna=False) > 1:
        raise SystemExit(f"{dir_}: summaries from different evaluation versions")
    return df


def describe(df: pd.DataFrame) -> dict:
    out = {"searches": int(len(df))}
    num = ["valid_trials", "distinct_strategies", "n_effective", "best_design_ir", "median_design_ir",
           "best_t", "best_breakeven_bp_design", "best_breakeven_bp_holdout", "best_validation_ir", "best_holdout_ir",
           "best_country_holdout_median_ir", "all_trials_median_design_ir",
           "all_trials_median_holdout_ir", "premium_decay", "best_drop", "selection_loss"]
    for c in num:
        if c in df and df[c].notna().any():
            out[f"median_{c}"] = round(float(df[c].median()), 3)
    for c in ("admit_dsr_nominal", "admit_dsr_effective", "admit_t3", "audit_admit"):
        if c in df and df[c].notna().any():
            out[f"rate_{c}"] = round(float(df[c].dropna().astype(bool).mean()), 3)
            out[f"n_{c}"] = int(df[c].notna().sum())
    return out


def main() -> None:
    llm_dir, rnd_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    llm, rnd = load(llm_dir), load(rnd_dir)
    if llm.empty or rnd.empty:
        raise SystemExit("no finished runs found")
    tables = {}
    for world in ("real", "signflip"):
        for agent, g in llm[llm.world == world].groupby("agent"):
            tables[f"{world}|{agent}"] = describe(g)
        tables[f"{world}|llm_all"] = describe(llm[llm.world == world])
        tables[f"{world}|random"] = describe(rnd[rnd.world == world])
    real_llm = llm[llm.world == "real"]
    real_rnd = rnd[rnd.world == "real"]
    if len(real_llm) and len(real_rnd):
        # Percentile of each LLM search's best holdout IR within the random-search distribution
        # for the same market.
        pct = []
        for _, r in real_llm.iterrows():
            ref = real_rnd[real_rnd.market == r.market]["best_holdout_ir"].dropna().values
            if len(ref) and pd.notna(r.best_holdout_ir):
                pct.append(float((ref < r.best_holdout_ir).mean() + 0.5 * (ref == r.best_holdout_ir).mean()))
        tables["llm_best_holdout_percentile_vs_random"] = {
            "median": round(float(np.median(pct)), 3) if pct else None, "n": len(pct)}
    out_path.write_text(json.dumps(tables, indent=2), encoding="utf-8")
    print(json.dumps(tables, indent=2))


if __name__ == "__main__":
    main()
