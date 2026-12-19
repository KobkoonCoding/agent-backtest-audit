"""Run one search (LLM agent or random baseline), evaluate it and optionally audit it.

Example:
  python -P scripts/run_search.py --data-dir <jkp dir> --out results/pilot --market fra \
      --agent claude-haiku --seed 1 --budget 40 --world real --audit claude-sonnet
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.agents import ClaudeCLI, Ollama, RandomSearch  # noqa: E402
from aba.auditor import run_audit  # noqa: E402
from aba.data import PILOT_OOS_MARKETS, Split, benchmark, close_later_periods, load_panels  # noqa: E402
from aba.evaluate import summarise  # noqa: E402
from aba.ledger import Locked, exclusive, read, verify  # noqa: E402
from aba.masking import make_mask, masked_panel  # noqa: E402
from aba.search import SearchConfig, run_search  # noqa: E402
from aba.worlds import KINDS, World, WorldSpec  # noqa: E402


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


def world_spec(args: argparse.Namespace, seed: int) -> WorldSpec:
    if args.world == "real":
        return WorldSpec()
    return WorldSpec(args.world, args.world_seed_base + seed, args.planted_sr)


def search_id(args: argparse.Namespace, spec: WorldSpec, seed: int) -> str:
    return f"{args.market}_{args.agent}_{spec.label}_s{seed}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--market", required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--seed", default="1", help="one seed, or a range such as 1-100 (skips finished runs)")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--world", choices=KINDS, default="real")
    ap.add_argument("--planted-sr", type=float, default=None,
                    help="planted worlds: annualised Sharpe ratio of the planted factor")
    ap.add_argument("--world-seed-base", type=int, default=10_000, help="world seed = base + seed")
    ap.add_argument("--mask-seed-base", type=int, default=0, help="mask seed = base + seed")
    ap.add_argument("--resume", action="store_true",
                    help="skip finished searches and continue interrupted ones from their ledgers")
    ap.add_argument("--audit", default="")
    args = ap.parse_args()

    split = Split()
    panels = load_panels(args.data_dir)
    seeds = parse_seeds(args.seed)
    for seed in seeds:
        spec = world_spec(args, seed)
        run_dir = args.out / search_id(args, spec, seed)
        if (args.resume or len(seeds) > 1) and (run_dir / "summary.json").exists():
            continue
        if len(seeds) > 1 and not args.resume and (run_dir / "ledger.jsonl").exists():
            print(f"skip {run_dir.name}: ledger without summary (crashed run?)", file=sys.stderr)
            continue
        try:
            run_one(args, seed, spec, panels, split)
        except Exception as exc:  # noqa: BLE001 - one failed seed must not stop a batch
            if len(seeds) == 1:
                raise
            print(f"seed {seed} failed: {type(exc).__name__}: {exc}", file=sys.stderr)


def world_record(spec: WorldSpec, world: World, mask, mask_seed: int) -> dict:
    """What defines the search's world, written before the first trial (never shown to the agent)."""
    return {"kind": spec.kind, "label": spec.label, "world_seed": spec.seed, "mask_seed": mask_seed,
            "target_sr": spec.target_sr, "planted_factor": world.planted_factor,
            "planted_id": mask.to_id[world.planted_factor] if world.planted_factor else None,
            "drift_monthly": world.drift}


def write_atomic(path: Path, text: str) -> None:
    """A reader never sees a half-written file: write a temporary file, then rename it."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def keep_world_record(path: Path, record: dict) -> None:
    """Write world.json, or check that an interrupted search is resumed in the same world."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(record)):
            raise SystemExit(f"{path} describes another world; refusing to resume")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(record, indent=2))


@contextmanager
def sole_writer(run_dir: Path):
    """Exit cleanly, without touching the search, if another process is running it."""
    try:
        with exclusive(run_dir / "search.lock"):
            yield
    except Locked as exc:
        raise SystemExit(f"{run_dir.name} is being run by another process") from exc


def run_one(args: argparse.Namespace, seed: int, spec: WorldSpec, panels: dict, split: Split) -> None:
    home = panels[args.market].loc[:split.design[1]]   # a search never needs a later month
    world = spec.build(home, split.design)
    mask_seed = args.mask_seed_base + seed
    mask = make_mask(list(home.columns), seed=mask_seed)
    design = masked_panel(world.design, mask)
    bench = benchmark(design)
    sid = search_id(args, spec, seed)
    run_dir = args.out / sid
    agent = make_agent(args.agent, seed, mask.ids())
    cfg = SearchConfig(search_id=sid, budget=args.budget, world=spec.label)
    ledger_path = run_dir / "ledger.jsonl"
    if ledger_path.exists() and not args.resume:
        raise SystemExit(f"{ledger_path} exists; refusing to overwrite an append-only ledger")
    with sole_writer(run_dir):
        if (run_dir / "summary.json").exists():          # finished by another process meanwhile
            return
        record = world_record(spec, world, mask, mask_seed)
        keep_world_record(run_dir / "world.json", record)
        run_search(cfg, design, bench, agent, ledger_path, run_dir / "series", resume=args.resume)
        summary = summarise(ledger_path, run_dir / "series", close_later_periods(panels, split), args.market,
                            mask, split, spec.label, oos=args.market in PILOT_OOS_MARKETS,
                            design_panel=world.design)
        summary.update({"search_id": sid, "agent": agent.name, "market": args.market,
                        "world": spec.label, "seed": seed, "budget": args.budget, "world_spec": record,
                        "ledger_ok": verify(ledger_path, run_dir / "series")})
        if args.audit and summary.get("valid_trials"):
            records = [r for r in read(ledger_path)
                       if r.get("stats") and r["stats"]["ir_ann"] == r["stats"]["ir_ann"]]
            top = sorted(records, key=lambda r: r["stats"]["ir_ann"], reverse=True)[:5]
            auditor = make_agent(args.audit, seed, mask.ids())
            summary["audit"] = run_audit(auditor, summary, top, months=len(design))
        write_atomic(run_dir / "summary.json", json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
