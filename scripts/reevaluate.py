"""Re-evaluate finished searches from their ledgers with the current evaluation code.

Writes summary_v2.json next to each ledger and keeps the original auditor decision.
Usage: python -P scripts/reevaluate.py --data-dir <jkp dir> results/pilot-llm-2026-12 [more dirs]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.data import PILOT_OOS_MARKETS, Split, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import mask_check, summarise  # noqa: E402
from aba.ledger import head, read, verify  # noqa: E402
from aba.masking import make_mask  # noqa: E402
from aba.worlds import sign_flip  # noqa: E402


def parse_sid(sid: str) -> tuple[str, str, str, int]:
    market, rest = sid.split("_", 1)
    agent, world, seed = rest.rsplit("_", 2)
    return market, agent, world, int(seed.lstrip("s"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("dirs", nargs="+", type=Path)
    args = ap.parse_args()
    split = Split()
    panels = close_later_periods(load_panels(args.data_dir), split)
    for base in args.dirs:
        # Only finished runs (summary.json is written last), so running searches are not scored.
        for run_dir in sorted(p for p in base.iterdir() if (p / "summary.json").exists()):
            market, agent, world, seed = parse_sid(run_dir.name)
            home = panels[market]
            if world == "signflip":
                home = sign_flip(home, seed=10_000 + seed)
            mask = make_mask(list(home.columns), seed=seed)
            ledger_path, series_dir = run_dir / "ledger.jsonl", run_dir / "series"
            ok = verify(ledger_path, series_dir)
            valid = [r for r in read(ledger_path) if r.get("stats")]
            mask_ok = mask_check(valid, home, mask, split)
            summary = summarise(ledger_path, series_dir, panels, market, mask, split, world,
                                oos=market in PILOT_OOS_MARKETS,
                                design_panel=home.loc[split.design[0]:split.design[1]])
            head_hash, n_records = head(ledger_path)
            old = run_dir / "summary.json"
            audit = json.loads(old.read_text(encoding="utf-8")).get("audit") if old.exists() else None
            summary.update({"search_id": run_dir.name, "agent": agent, "market": market,
                            "world": world, "seed": seed, "ledger_ok": ok, "mask_ok": mask_ok,
                            "ledger_head": head_hash, "ledger_records": n_records,
                            "audit": audit})
            (run_dir / "summary_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(run_dir.name, summary.get("valid_trials"), ok)


if __name__ == "__main__":
    main()
