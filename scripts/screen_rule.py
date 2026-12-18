"""Reference rule: hold the k factors with the highest design-period IR in the table the agent sees.

Out-of-sample results only for markets in PILOT_OOS_MARKETS (Germany); design-period results for
the others. Usage: python -P scripts/screen_rule.py <jkp dir> results/screen-rule.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import metrics  # noqa: E402
from aba.data import PILOT_OOS_MARKETS, Split, benchmark, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import period_ir  # noqa: E402
from aba.strategies import Strategy  # noqa: E402

K = 5


def main() -> None:
    split = Split()
    panels = close_later_periods(load_panels(Path(sys.argv[1])), split)
    out = []
    for market in ("deu", "fra", "gbr"):
        design = panels[market].loc[split.design[0]:split.design[1]]
        bench = benchmark(design)
        ir = {f: metrics.annualised(metrics.sharpe((design[f] - bench).dropna())) for f in design.columns}
        top = sorted(ir, key=ir.get, reverse=True)[:K]
        for weighting in ("equal", "inverse_vol"):
            s = Strategy(tuple(top), (1,) * K, weighting, "none")
            row = {"market": market, "rule": f"top{K}_by_design_ir", "weighting": weighting,
                   "factors": top, "design_ir": round(period_ir(design, s, split.design), 3)}
            if market in PILOT_OOS_MARKETS:
                row["validation_ir"] = round(period_ir(panels[market], s, split.validation), 3)
                row["holdout_ir"] = round(period_ir(panels[market], s, split.holdout), 3)
            out.append(row)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
