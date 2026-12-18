"""Run the masking-study LLM calls (E1, E1 at high effort, E4 reruns of E1, E2 recall) with a ledger.

Every CLI call is one hash-chained ledger row. Reruns skip tasks that already have a valid answer
and tasks that used all their attempts, so the script can be restarted at any point.
Prompts that contain JKP-derived returns are logged as template id + parameters + SHA-256;
scripts/p2_verify.py rebuilds them from the data and checks the hashes.

Usage: python -P scripts/p2_run_llm.py --data-dir <jkp dir> --out results/p2-masking-2026-12 \
           --experiment e1 [--models claude-haiku-5-5 ...] [--limit 10]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import reid  # noqa: E402
from aba.agents import ClaudeCLI, claude_executable  # noqa: E402
from aba.ledger import Ledger, read  # noqa: E402

MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
ATTEMPTS = 3
PAUSE_S = 20
MAX_FAIL_SHARE = 0.2


@dataclass(frozen=True)
class Task:
    key: str
    experiment: str
    model: str
    effort: str
    template_id: str
    params: dict
    system: str
    prompt: str
    log_prompt: bool


def e1_task(experiment, model, effort, item, mask, panels) -> Task:
    seed = reid.mask_seed(item.item_id, mask)
    shown, mparams = reid.apply_mask(reid.item_values(item, panels), mask, seed)
    return Task(f"{experiment}|{model}|{effort}|{mask}|{item.item_id}", experiment, model, effort,
                "e1-v1", {"item_id": item.item_id, "mask": mask, "mask_seed": seed,
                          "mask_params": mparams},
                reid.SYSTEM_E1, reid.e1_prompt(item, shown, mask), False)


def e2_task(model, series, year) -> Task:
    return Task(f"e2|{model}|low|{series}|{year}", "e2", model, "low", "e2-v1",
                {"series": series, "year": year}, reid.SYSTEM_E2, reid.e2_prompt(series, year), True)


def build_tasks(experiment: str, models: tuple[str, ...], items, panels) -> list[Task]:
    by_id = {i.item_id: i for i in items}
    panels_items = [i for i in items if i.kind == "panel"]
    if experiment == "smoke":
        return [e1_task("smoke", MODELS[0], "low", by_id["fra-S01"], "D0", panels),
                e1_task("smoke", MODELS[1], "low", by_id["gbr-P01"], "D0", panels),
                e1_task("smoke", MODELS[2], "low", by_id["deu-P01"], "D3", panels),
                e1_task("smoke", MODELS[1], "low", by_id["fra-P02"], "D2", panels),
                e2_task(MODELS[0], "us_mkt", 2000), e2_task(MODELS[2], "eu_wml", 2003)]
    if experiment == "e1":
        return [e1_task("e1", m, "low", it, "D0", panels) for it in items for m in models]
    if experiment == "e1_high":
        return [e1_task("e1_high", m, "high", it, "D0", panels) for it in panels_items for m in models]
    if experiment == "e4":
        return [e1_task("e4", m, "low", it, mask, panels)
                for mask in ("D1", "D2", "D3") for it in panels_items for m in models]
    if experiment == "e2":
        return [e2_task(m, s, y) for s in reid.E2_SERIES for y in reid.E2_YEARS for m in models]
    raise ValueError(experiment)


def parse(task: Task, text: str, items_by_id) -> dict | list | None:
    if task.template_id == "e1-v1":
        return reid.parse_e1(text, items_by_id[task.params["item_id"]])
    return reid.parse_e2(text)


class Runner:
    def __init__(self, ledger_path: Path, cap: int, cli_version: str, items_by_id):
        self.ledger = Ledger(ledger_path)
        rows = read(ledger_path) if ledger_path.exists() else []
        self.calls = len(rows)
        self.fails = sum(not r["ok"] for r in rows)
        self.cap, self.cli_version, self.items_by_id = cap, cli_version, items_by_id
        self.lock, self.stop = threading.Lock(), threading.Event()

    def _reserve(self) -> bool:
        with self.lock:
            if self.calls >= self.cap:
                self.stop.set()
                print(f"STOP: call cap {self.cap} reached", flush=True)
                return False
            if self.calls >= 20 and self.fails / self.calls > MAX_FAIL_SHARE:
                self.stop.set()
                print(f"STOP: {self.fails}/{self.calls} calls failed", flush=True)
                return False
            self.calls += 1
            return True

    def run(self, task: Task) -> None:
        agent = ClaudeCLI(model=task.model, effort=task.effort, system=task.system)
        for attempt in range(1, ATTEMPTS + 1):
            if self.stop.is_set() or not self._reserve():
                return
            t0 = time.time()
            text, _, meta = agent.propose(task.prompt)
            parsed = None if meta.get("error") else parse(task, text, self.items_by_id)
            ok = parsed is not None
            error = meta.get("error") or (None if ok else "no valid JSON answer")
            with self.lock:
                self.fails += 0 if ok else 1
                self.ledger.append({
                    "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "experiment": task.experiment, "task_key": task.key, "attempt": attempt,
                    "model": task.model, "effort": task.effort, "cli_version": self.cli_version,
                    "template_id": task.template_id, "params": task.params,
                    "prompt_sha256": reid.prompt_sha(task.system, task.prompt),
                    "system": task.system, "prompt": task.prompt if task.log_prompt else None,
                    "raw": text, "parsed": parsed, "ok": ok, "error": error, "meta": meta,
                    "seconds": round(time.time() - t0, 1)})
                print(f"[{self.calls}] {task.key} attempt {attempt}: "
                      f"{'ok' if ok else 'FAIL ' + str(error)[:80]}", flush=True)
            if ok:
                return
            time.sleep(PAUSE_S)


def pending(tasks: list[Task], ledger_path: Path) -> list[Task]:
    rows = read(ledger_path) if ledger_path.exists() else []
    done = {r["task_key"] for r in rows if r["ok"]}
    tries: dict[str, int] = {}
    for r in rows:
        tries[r["task_key"]] = tries.get(r["task_key"], 0) + 1
    return [t for t in tasks if t.key not in done and tries.get(t.key, 0) < ATTEMPTS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--experiment", required=True,
                    choices=("smoke", "e1", "e1_high", "e4", "e2"))
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cap", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    defaults = {"e1_high": ("claude-sonnet-5-5",), "e4": ("claude-sonnet-5-5", "claude-opus-5-5")}
    models = tuple(args.models or defaults.get(args.experiment, MODELS))
    panels = reid.load_open(args.data_dir)
    doc = json.loads((args.out / "items.json").read_text(encoding="utf-8"))
    items = [reid.Item.from_json(d) for d in doc["items"]]
    ledger_path = args.out / "calls.jsonl"
    todo = pending(build_tasks(args.experiment, models, items, panels), ledger_path)[:args.limit]
    cli = subprocess.run([claude_executable(), "--version"], capture_output=True, text=True,
                         check=True).stdout.strip()
    print(f"{len(todo)} tasks to run; CLI {cli}", flush=True)
    runner = Runner(ledger_path, args.cap, cli, {i.item_id: i for i in items})
    with ThreadPoolExecutor(max_workers=min(args.workers, 2)) as pool:
        list(pool.map(runner.run, todo))
    print(f"done; ledger has {runner.calls} calls, {runner.fails} failed", flush=True)


if __name__ == "__main__":
    main()
