"""Time and CLI-reported cost per search from the Pilot B ledgers, and the projected Pilot C run time.

Wall time of a search = summary.json write time minus the start of its first trial (first series file
time minus that trial's seconds); it includes the auditor call. Pilot B ran three searches at once.
Usage: python -P scripts/pilot_c_runtime.py results/pilot-llm-2026-12 <out.json> [workers]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.ledger import read  # noqa: E402

SEARCHES_PER_MODEL = 60          # arm S 24, arm P (1.0) 24, arm P (0.5) 12
MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5")


def search_times(run_dir: Path) -> dict:
    trials = [r for r in read(run_dir / "ledger.jsonl") if "trial" in r]
    first = min((run_dir / "series").iterdir(), key=os.path.getmtime)
    start = os.path.getmtime(first) - trials[0]["seconds"]
    return {"agent_seconds": sum(r["seconds"] for r in trials),
            "wall_seconds": os.path.getmtime(run_dir / "summary.json") - start,
            "cost_usd": sum((r.get("meta") or {}).get("cost_usd") or 0 for r in trials)}


def main() -> None:
    base, out = Path(sys.argv[1]), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    per_model = {}
    for m in MODELS:
        runs = [search_times(d) for d in sorted(base.glob(f"*_{m}_*")) if (d / "summary.json").exists()]
        per_model[m] = {"searches": len(runs),
                        **{f"median_{k}": round(float(np.median([r[k] for r in runs])), 3) for k in runs[0]},
                        **{f"max_{k}": round(float(np.max([r[k] for r in runs])), 3) for k in runs[0]}}
    total = sum(SEARCHES_PER_MODEL * per_model[m]["median_wall_seconds"] for m in MODELS)
    slowest = sum(SEARCHES_PER_MODEL * per_model[m]["max_wall_seconds"] for m in MODELS)
    result = {"pilot_b": per_model, "workers": workers, "searches_per_model": SEARCHES_PER_MODEL,
              "projected_hours_at_median": round(total / workers / 3600, 2),
              "projected_hours_if_every_search_as_slow_as_the_slowest": round(slowest / workers / 3600, 2),
              "projected_cli_cost_usd": round(sum(SEARCHES_PER_MODEL * per_model[m]["median_cost_usd"]
                                                  for m in MODELS), 2)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
