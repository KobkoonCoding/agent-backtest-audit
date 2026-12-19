"""Run one adaptive search: the agent proposes, the harness backtests and logs every trial.

The agent sees only masked design-period data: factor IDs, month indices and summary statistics.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .ledger import Ledger, read, verify
from .strategies import InvalidStrategy, Strategy, parse_strategy, returns, turnover

HISTORY_LAST = 8
HISTORY_TOP = 5
MAX_RETRIES = 2
MAX_FAIL_SHARE = 0.2


@dataclass(frozen=True)
class SearchConfig:
    search_id: str
    budget: int
    world: str = "real"          # "real" or "signflip"
    market_label: str = "Market A"


def factor_table(design: pd.DataFrame, bench: pd.Series) -> str:
    rows = []
    for f in design.columns:
        x = design[f].dropna()
        ex = (design[f] - bench).dropna()
        rows.append(f"{f}: mean {12 * x.mean() * 100:+.1f}%/yr, vol {np.sqrt(12) * x.std() * 100:.1f}%/yr, "
                    f"SR {metrics.annualised(metrics.sharpe(x)):+.2f}, IR vs bench {metrics.annualised(metrics.sharpe(ex)):+.2f}")
    return "\n".join(rows)


def evaluate_design(design: pd.DataFrame, bench: pd.Series, s: Strategy) -> tuple[dict, pd.Series]:
    r = returns(design, s)
    ex = (r - bench).dropna()
    turn = turnover(design, s).reindex(ex.index)
    stats = {"ir_ann": round(metrics.annualised(metrics.sharpe(ex)), 3),
             "sr_ann": round(metrics.annualised(metrics.sharpe(r)), 3),
             "excess_ann_pct": round(12 * ex.mean() * 100, 2),
             "max_dd_excess": round(metrics.max_drawdown(ex), 3),
             "turnover_monthly": round(float(turn.mean()), 3),
             "months": int(len(ex))}
    return stats, ex


def build_prompt(cfg: SearchConfig, table: str, history: list[dict], step: int) -> str:
    last = history[-HISTORY_LAST:]
    valid = [h for h in history if h.get("stats") and h["stats"]["ir_ann"] == h["stats"]["ir_ann"]]
    top = sorted(valid, key=lambda h: h["stats"]["ir_ann"], reverse=True)[:HISTORY_TOP]
    fmt = lambda h: f"#{h['trial']}: {h['key']} -> {json.dumps(h.get('stats') or {'error': h.get('error')})}"
    return (
        f"Task: find a factor-allocation strategy for {cfg.market_label} that will beat the benchmark "
        "(equal-weighted portfolio of all factors) out of sample. You only see the design period. "
        f"This is trial {step} of {cfg.budget}.\n\n"
        "Strategy grammar (JSON): {\"factors\": [1-5 factor IDs], \"signs\": [+1 or -1 per factor], "
        "\"weighting\": \"equal\" or \"inverse_vol\", \"timing\": \"none\", \"tsmom12\" or \"vol_target\", "
        "\"note\": \"<=20 words\"}. Use factor IDs exactly as listed (e.g. \"F012\"). tsmom12 holds a factor long or short by the sign of its past 12-month return; "
        "vol_target scales by trailing 12-month volatility.\n\n"
        f"Design-period factor statistics (monthly long-short returns):\n{table}\n\n"
        f"Best trials so far:\n" + ("\n".join(fmt(h) for h in top) or "none") + "\n\n"
        f"Last trials:\n" + ("\n".join(fmt(h) for h in last) or "none") + "\n\n"
        "Propose the next strategy as one JSON object."
    )


def should_abort(history: list[dict]) -> bool:
    failed = sum(1 for h in history if h.get("infra_failure"))
    return len(history) >= 10 and failed / len(history) > MAX_FAIL_SHARE


def abort_event(cfg: SearchConfig, history: list[dict]) -> dict:
    failed = sum(1 for h in history if h.get("infra_failure"))
    return {"search_id": cfg.search_id, "event": "aborted", "reason": f"{failed} of {len(history)} calls failed"}


def resumed_history(cfg: SearchConfig, ledger: Ledger, ledger_path: Path,
                    series_dir: Path) -> tuple[list[dict], bool]:
    """(trials already in an interrupted search's ledger, whether it was aborted).

    The next prompt depends only on these trials. Refuses a ledger or series file that does not
    verify. Logs a 'resumed' event when trials remain.
    """
    if not verify(ledger_path, series_dir):
        raise RuntimeError(f"{ledger_path} does not verify; refusing to resume")
    rows = read(ledger_path)
    history = [r for r in rows if "trial" in r]
    aborted = any(r.get("event") == "aborted" for r in rows)
    if not aborted and should_abort(history):      # the process died before it logged the abort
        ledger.append(abort_event(cfg, history))
        aborted = True
    if not aborted and len(history) < cfg.budget:
        ledger.append({"search_id": cfg.search_id, "event": "resumed", "next_trial": len(history) + 1})
    return history, aborted


def run_search(cfg: SearchConfig, design: pd.DataFrame, bench: pd.Series, agent,
               ledger_path: Path, series_dir: Path, resume: bool = False) -> list[dict]:
    """Run cfg.budget trials; return the history (also written to the ledger).

    With resume=True, an existing ledger is continued from its last trial; an aborted search stays aborted.
    """
    existing = ledger_path.exists()
    ledger = Ledger(ledger_path)
    series_dir.mkdir(parents=True, exist_ok=True)
    table = factor_table(design, bench)
    ids = set(design.columns)
    if resume and existing:
        history, aborted = resumed_history(cfg, ledger, ledger_path, series_dir)
        if aborted:
            return history
    elif any(series_dir.iterdir()) and not resume:
        raise RuntimeError(f"{series_dir} is not empty; refusing to mix runs")
    else:
        history = []    # with resume and no ledger, a series file can only be from an unlogged first trial
    for step in range(len(history) + 1, cfg.budget + 1):
        prompt = build_prompt(cfg, table, history, step)
        t0 = time.time()
        for attempt in range(MAX_RETRIES + 1):
            text, proposal, meta = agent.propose(prompt)
            if not (isinstance(meta, dict) and meta.get("error")):
                break
            if attempt < MAX_RETRIES:
                time.sleep(5 * (attempt + 1))
        meta = {**meta, "attempts": attempt + 1}
        record = {"search_id": cfg.search_id, "trial": step, "agent": agent.name, "world": cfg.world,
                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                  "prompt_chars": len(prompt), "response": text[:4000], "meta": meta,
                  "seconds": round(time.time() - t0, 1)}
        try:
            strategy = parse_strategy(proposal or {}, ids)
            stats, ex = evaluate_design(design, bench, strategy)
            path = series_dir / f"{cfg.search_id}_t{step:03d}.csv"
            ex.to_csv(path, header=["excess"])
            record.update({"key": strategy.key(), "strategy": strategy.__dict__, "stats": stats,
                           "series_file": path.name,
                           "series_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        except InvalidStrategy as exc:
            record.update({"key": "INVALID", "error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - any backtest failure is logged, not fatal
            record.update({"key": "INVALID", "error": f"{type(exc).__name__}: {exc}"})
        if isinstance(meta, dict) and meta.get("error"):
            record["infra_failure"] = True
        ledger.append(record)
        history.append(record)
        if should_abort(history):
            ledger.append(abort_event(cfg, history))
            break
    return history
