"""Run the factor-names CLI calls (E1 name-only priors, E3 recall) and log every attempt.

Usage:
  python -P scripts/p3_run.py --out results/p3-names-2026-12 --experiment smoke
  python -P scripts/p3_run.py --out results/p3-names-2026-12 --experiment e1
  python -P scripts/p3_run.py --out results/p3-names-2026-12 --experiment e3

Every attempt is appended to <out>/calls.jsonl (hash-chained). A task whose current prompt already has a
successful record is skipped, so an interrupted run resumes without repeating calls.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.agents import ClaudeCLI, claude_executable  # noqa: E402
from aba.ledger import Ledger, read  # noqa: E402
from aba.names import (EFFORT, MIN_COVERAGE, SYSTEM, Task, e1_tasks, e3_tasks, parse_reply,  # noqa: E402
                       read_meta, sha256 as sha)

MAX_WORKERS = 2
RETRY_PAUSES = (20, 60)
FAIL_STOP_SHARE, FAIL_STOP_MIN = 0.2, 10


def cli_version() -> str:
    out = subprocess.run([claude_executable(), "--version"], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def smoke_tasks(meta) -> list[Task]:
    first_chunks = [t for t in e1_tasks(meta) if t.task_id.endswith("|deu|1995-2009|o1|c1")]
    recall = [t for t in e3_tasks(meta) if t.params["market"] == "deu" and t.params["factor"] in ("be_me", "ret_12_1")]
    return first_chunks + recall


class Runner:
    def __init__(self, ledger_path: Path, max_calls: int):
        self.ledger = Ledger(ledger_path)
        self.lock = threading.Lock()
        rows = read(ledger_path) if ledger_path.exists() else []
        self.calls = len(rows)
        self.done = {(r["task_id"], r["prompt_sha256"]) for r in rows if r.get("ok")}
        self.attempts = self.failures = 0
        self.max_calls = max_calls
        self.stopped = ""
        self.version = cli_version()

    def reserve(self) -> bool:
        with self.lock:
            if self.stopped or self.calls >= self.max_calls:
                self.stopped = self.stopped or f"call budget {self.max_calls} reached"
                return False
            self.calls += 1
            return True

    def record(self, task: Task, attempt: int, raw: str, meta: dict, seconds: float) -> bool:
        parsed, coverage = parse_reply(raw, task.keys) if not meta.get("error") else ({}, 0.0)
        ok = not meta.get("error") and coverage >= MIN_COVERAGE
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "task_id": task.task_id,
                 "experiment": task.experiment, "model": task.model, "effort": EFFORT, "cli_version": self.version,
                 "template": task.template, "params": task.params, "system_sha256": sha(SYSTEM),
                 "prompt_sha256": sha(task.prompt), "prompt": task.prompt, "raw": raw, "parsed": parsed,
                 "coverage": round(coverage, 4), "ok": ok, "error": meta.get("error", "" if ok else "low coverage"),
                 "attempt": attempt, "meta": meta, "seconds": round(seconds, 1)}
        with self.lock:
            self.ledger.append(entry)
            self.attempts += 1
            self.failures += 0 if ok else 1
            if self.attempts >= FAIL_STOP_MIN and self.failures / self.attempts > FAIL_STOP_SHARE:
                self.stopped = f"{self.failures} of {self.attempts} attempts failed"
        return ok

    def run_task(self, task: Task) -> None:
        agent = ClaudeCLI(model=task.model, effort=EFFORT, system=SYSTEM)
        for attempt in range(1, len(RETRY_PAUSES) + 2):
            if not self.reserve():
                return
            start = time.time()
            raw, _ignored, meta = agent.propose(task.prompt)
            ok = self.record(task, attempt, raw, meta, time.time() - start)
            print(f"{task.task_id} attempt {attempt}: {'ok' if ok else 'FAIL'}", flush=True)
            if ok:
                return
            if attempt <= len(RETRY_PAUSES):
                time.sleep(RETRY_PAUSES[attempt - 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--experiment", required=True, choices=("smoke", "e1", "e3"))
    ap.add_argument("--max-calls", type=int, default=450)
    args = ap.parse_args()

    meta = read_meta(args.out / "factor_meta.csv")
    tasks = {"smoke": smoke_tasks, "e1": e1_tasks, "e3": e3_tasks}[args.experiment](meta)
    runner = Runner(args.out / "calls.jsonl", args.max_calls)
    todo = [t for t in tasks if (t.task_id, sha(t.prompt)) not in runner.done]
    print(f"{len(tasks)} tasks, {len(todo)} to run, {runner.calls} calls already logged", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        list(pool.map(runner.run_task, todo))
    print(f"attempts {runner.attempts}, failures {runner.failures}, calls logged {runner.calls}", flush=True)
    if runner.stopped:
        sys.exit(f"stopped: {runner.stopped}")


if __name__ == "__main__":
    main()
