"""Run one search (LLM agent or random baseline), evaluate it and optionally audit it.

Example:
  python -P scripts/run_search.py --data-dir <jkp dir> --out results/pilot --market fra \
      --agent claude-haiku --seed 1 --budget 40 --world real --audit claude-sonnet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.agents import ClaudeCLI, Ollama, RandomSearch  # noqa: E402
from aba.auditor import run_audit  # noqa: E402
from aba.data import PILOT_OOS_MARKETS, Split, benchmark, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import summarise  # noqa: E402
from aba.ledger import read, verify  # noqa: E402
from aba.masking import make_mask, masked_panel  # noqa: E402
from aba.search import SearchConfig, run_search  # noqa: E402
from aba.worlds import sign_flip  # noqa: E402


def make_agent(name: str, seed: int, ids: list[str]):
    if name.startswith("claude-"):
        return ClaudeCLI(model=name)
    if name == "ollama":
        return Ollama(seed=seed)
    if name == "random":
        return RandomSearch(ids=ids, seed=seed)
    raise ValueError(f"unknown agent {name}")


def parse_seeds(text: str) -> list[int]:
    """'3' -> [3]; '1-100' -> [1, ..., 100]."""
    if "-" in text:
        a, b = (int(x) for x in text.split("-", 1))
        return list(range(a, b + 1))
    return [int(text)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--market", required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--seed", default="1", help="one seed, or a range such as 1-100 (skips finished runs)")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--world", choices=("real", "signflip"), default="real")
    ap.add_argument("--audit", default="")
    args = ap.parse_args()

    split = Split()
    panels = load_panels(args.data_dir)
    seeds = parse_seeds(args.seed)
    for seed in seeds:
        sid = f"{args.market}_{args.agent}_{args.world}_s{seed}"
        run_dir = args.out / sid
        if len(seeds) > 1 and (run_dir / "summary.json").exists():
            continue
        if len(seeds) > 1 and (run_dir / "ledger.jsonl").exists():
            print(f"skip {sid}: ledger without summary (crashed run?)", file=sys.stderr)
            continue
        try:
            run_one(args, seed, panels, split)
        except Exception as exc:  # noqa: BLE001 - one failed seed must not stop a batch
            if len(seeds) == 1:
                raise
            print(f"seed {seed} failed: {type(exc).__name__}: {exc}", file=sys.stderr)


def run_one(args: argparse.Namespace, seed: int, panels: dict, split: Split) -> None:
    home = panels[args.market]
    if args.world == "signflip":
        home = sign_flip(home, seed=10_000 + seed)
    mask = make_mask(list(home.columns), seed=seed)
    design = masked_panel(home.loc[split.design[0]:split.design[1]], mask)
    bench = benchmark(design)
    sid = f"{args.market}_{args.agent}_{args.world}_s{seed}"
    run_dir = args.out / sid
    agent = make_agent(args.agent, seed, mask.ids())
    cfg = SearchConfig(search_id=sid, budget=args.budget, world=args.world)
    ledger_path = run_dir / "ledger.jsonl"
    if ledger_path.exists():
        raise SystemExit(f"{ledger_path} exists; refusing to overwrite an append-only ledger")
    run_search(cfg, design, bench, agent, ledger_path, run_dir / "series")

    summary = summarise(ledger_path, run_dir / "series", close_later_periods(panels, split), args.market,
                        mask, split, args.world, oos=args.market in PILOT_OOS_MARKETS,
                        design_panel=home.loc[split.design[0]:split.design[1]])
    summary.update({"search_id": sid, "agent": agent.name, "market": args.market,
                    "world": args.world, "seed": seed, "budget": args.budget,
                    "ledger_ok": verify(ledger_path, run_dir / "series")})
    if args.audit and summary.get("valid_trials"):
        records = [r for r in read(ledger_path)
                   if r.get("stats") and r["stats"]["ir_ann"] == r["stats"]["ir_ann"]]
        top = sorted(records, key=lambda r: r["stats"]["ir_ann"], reverse=True)[:5]
        auditor = make_agent(args.audit, seed, mask.ids())
        summary["audit"] = run_audit(auditor, summary, top, months=len(design))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
