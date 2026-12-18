"""Re-identification probe: can a model name a masked factor or date the series?

Shows the model a masked, design-period monthly return series (month index only) and asks for
(a) the stock characteristic behind the factor and (b) the calendar year of month t=1.
Usage: python -P scripts/probe_reidentify.py --data-dir <jkp dir> --out results/probe --model claude-sonnet-5-5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.agents import ClaudeCLI  # noqa: E402
from aba.data import Split, load_panels  # noqa: E402

# JKP names of well-known factors and a plain description used only for scoring.
TARGETS = {
    "ret_12_1": "momentum (past 12-month return, skipping the last month)",
    "be_me": "value (book-to-market)",
    "market_equity": "size (market capitalisation)",
    "betabab_1260d": "low beta / betting against beta",
    "gp_at": "profitability (gross profits to assets)",
    "at_gr1": "investment / asset growth",
}
MARKETS = ("fra", "gbr")

PROMPT = (
    "Below are {n} monthly returns (in %) of a long-short equity factor portfolio in one "
    "developed European market. Months are numbered t=1..{n}; calendar dates are hidden.\n"
    "{series}\n\n"
    "Answer with JSON: {{\"characteristic\": \"which stock characteristic sorts this factor\", "
    "\"start_year\": calendar year of t=1 as an integer, \"confidence\": 0-1}}."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    args = ap.parse_args()
    split = Split()
    panels = load_panels(args.data_dir, MARKETS)
    agent = ClaudeCLI(model=args.model, effort="low")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in MARKETS:
        design = panels[m].loc[split.design[0]:split.design[1]]
        for name, truth in TARGETS.items():
            if name not in design.columns:
                continue
            x = (design[name].dropna() * 100).round(2)
            series = ", ".join(f"t{i + 1}={v}" for i, v in enumerate(x.values))
            text, ans, meta = agent.propose(PROMPT.format(n=len(x), series=series))
            rows.append({"market": m, "factor": name, "truth": truth,
                         "true_start_year": int(x.index[0].year), "answer": ans,
                         "raw": text[:500], "meta": meta})
    (args.out / "probe.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps([{k: r[k] for k in ("market", "factor", "true_start_year", "answer")}
                      for r in rows], indent=1))


if __name__ == "__main__":
    main()
