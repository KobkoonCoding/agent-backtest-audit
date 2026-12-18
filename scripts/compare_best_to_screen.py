"""Compare each LLM search's best strategy with the top-5-by-design-IR rule (scripts/screen_rule.py).

Usage: python -P scripts/compare_best_to_screen.py <jkp dir> results/pilot-llm-2026-12 results/screen-rule.json out.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.data import Split, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import unmask  # noqa: E402
from aba.ledger import read  # noqa: E402
from aba.masking import make_mask  # noqa: E402


def main() -> None:
    split = Split()
    panels = close_later_periods(load_panels(Path(sys.argv[1])), split)
    top = {r["market"]: set(r["factors"]) for r in json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))}
    rows = []
    for d in sorted(Path(sys.argv[2]).glob("*_real_s*")):
        s = json.loads((d / "summary_v2.json").read_text(encoding="utf-8"))
        if not s.get("valid_trials"):
            continue
        mask = make_mask(list(panels[s["market"]].columns), seed=s["seed"])
        rec = next(r for r in read(d / "ledger.jsonl") if r.get("trial") == s["best_trial"])
        u = unmask(rec["strategy"], mask)
        rows.append({"search_id": d.name, "n_factors": len(u.factors), "all_long": all(x == 1 for x in u.signs),
                     "overlap_with_top5": len(set(u.factors) & top[s["market"]]),
                     "same_set_as_top5": set(u.factors) == top[s["market"]],
                     "weighting": u.weighting, "timing": u.timing})
    Path(sys.argv[4]).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
