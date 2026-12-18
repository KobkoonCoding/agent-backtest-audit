"""Top-5 screen rule in sign-flip worlds (design period only; no later periods are used).

For each market and seed, builds the same sign-flip world as run_search.py (seed 10_000 + seed),
ranks factors by design-period IR against the benchmark, and holds the top five long.
Usage: python -P scripts/screen_rule_null.py <jkp dir> results/screen-rule-null.json [n_seeds]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import metrics  # noqa: E402
from aba.data import Split, benchmark, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import period_ir  # noqa: E402
from aba.strategies import Strategy  # noqa: E402
from aba.worlds import sign_flip  # noqa: E402

K = 5


def top_rule_ir(design, weighting: str) -> float:
    bench = benchmark(design)
    ir = {f: metrics.annualised(metrics.sharpe((design[f] - bench).dropna())) for f in design.columns}
    top = sorted(ir, key=lambda f: ir[f] if ir[f] == ir[f] else -np.inf, reverse=True)[:K]
    return period_ir(design, Strategy(tuple(top), (1,) * K, weighting, "none"), ("1900-01-01", "2100-01-01"))


def main() -> None:
    split = Split()
    panels = close_later_periods(load_panels(Path(sys.argv[1])), split)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    rows = []
    for market in ("deu", "fra", "gbr"):
        for seed in range(1, n + 1):
            world = sign_flip(panels[market], seed=10_000 + seed)
            design = world.loc[split.design[0]:split.design[1]]
            rows.append({"market": market, "seed": seed,
                         "ir_equal": round(top_rule_ir(design, "equal"), 3),
                         "ir_inverse_vol": round(top_rule_ir(design, "inverse_vol"), 3)})
    out = {"rows": rows, "summary": {}}
    for m in ("deu", "fra", "gbr"):
        eq = [r["ir_equal"] for r in rows if r["market"] == m]
        iv = [r["ir_inverse_vol"] for r in rows if r["market"] == m]
        out["summary"][m] = {"median_equal": round(float(np.median(eq)), 2),
                             "median_inverse_vol": round(float(np.median(iv)), 2),
                             "seed1_equal": eq[0], "seed1_inverse_vol": iv[0]}
    allv = [max(r["ir_equal"], r["ir_inverse_vol"]) for r in rows]
    out["summary"]["all_markets_median_of_better_weighting"] = round(float(np.median(allv)), 2)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
