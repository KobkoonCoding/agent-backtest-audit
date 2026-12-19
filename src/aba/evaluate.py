"""Evaluate a finished search: trial counts, admission rules, and out-of-sample results."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .data import PILOT_OOS_MARKETS, Split, benchmark
from .ledger import read
from .masking import Mask
from .strategies import Strategy, returns, turnover


def trial_matrix(ledger_path: Path, series_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Design-period excess returns of all valid trials (columns = trial numbers)."""
    records = [r for r in read(ledger_path) if r.get("stats")]
    cols = {}
    for r in records:
        s = pd.read_csv(series_dir / r["series_file"], index_col=0)["excess"]
        cols[r["trial"]] = s
    return pd.DataFrame(cols), records


EVAL_VERSION = 4


def unmask(strategy: dict, mask: Mask) -> Strategy:
    return Strategy(tuple(mask.to_name[f] for f in strategy["factors"]), tuple(strategy["signs"]),
                    strategy["weighting"], strategy["timing"])


def period_ir(panel: pd.DataFrame, s: Strategy, period: tuple[str, str]) -> float:
    ex = (returns(panel, s) - benchmark(panel)).loc[period[0]:period[1]]
    return metrics.annualised(metrics.sharpe(ex))


def breakeven_bp(panel: pd.DataFrame, s: Strategy, period: tuple[str, str]) -> float | None:
    """Cost in bp per unit of between-factor turnover that wipes out the period's mean excess return.

    Recomputed from the unmasked panel (unrounded); None for strategies with no turnover.
    """
    ex = (returns(panel, s) - benchmark(panel)).loc[period[0]:period[1]].dropna()
    turn = turnover(panel, s).reindex(ex.index).mean()
    if not turn or np.isnan(turn) or turn <= 0:
        return None
    return round(float(ex.mean() / turn * 1e4), 1)


def admission(trials: pd.DataFrame, best: int) -> dict:
    """Admission decisions for the best trial under the statistical rules."""
    srs = trials.apply(metrics.sharpe).dropna()
    var_sr = float(srs.var()) if len(srs) > 1 else 0.0
    n_nom = len(srs)
    n_eff = metrics.effective_trials(trials)
    x = trials[best]
    t = metrics.t_stat(x)
    dsr_nom = metrics.deflated_sharpe(x, n_nom, var_sr)
    dsr_eff = metrics.deflated_sharpe(x, max(n_eff, 1.0), var_sr) if not np.isnan(n_eff) else float("nan")
    decide = lambda v, thr: None if np.isnan(v) else bool(v > thr)
    return {"n_nominal": n_nom, "n_effective": round(n_eff, 2), "best_t": round(t, 2),
            "dsr_nominal": round(dsr_nom, 4), "dsr_effective": round(dsr_eff, 4),
            "admit_dsr_nominal": decide(dsr_nom, 0.95), "admit_dsr_effective": decide(dsr_eff, 0.95),
            "admit_t3": decide(t, 3.0)}


def screen_series(design: pd.DataFrame) -> pd.DataFrame:
    """Excess return of every factor in the table the agent sees, indexed by month t like a trial."""
    screen = design.sub(benchmark(design), axis=0)
    screen.index = range(1, len(screen) + 1)
    screen.columns = [f"screen_{c}" for c in screen.columns]
    return screen


def screen_admission(trials: pd.DataFrame, best: int, design: pd.DataFrame) -> dict:
    """Diagnostic: also count the factor screen that the prompt shows to the agent.

    The prompt lists every factor's design-period information ratio against the benchmark, so
    before proposing anything the agent has seen one backtest per factor. Here those factor
    excess-return series are added to the trial set when computing the DSR.
    design: unmasked design-period panel of the search's world, in the order the agent saw it.
    """
    both = pd.concat([trials, screen_series(design)], axis=1)
    srs = both.apply(metrics.sharpe).dropna()
    var_sr = float(srs.var())
    n_eff = metrics.effective_trials(both)
    x = trials[best]
    dsr = metrics.deflated_sharpe(x, len(srs), var_sr)
    dsr_eff = metrics.deflated_sharpe(x, max(n_eff, 1.0), var_sr) if not np.isnan(n_eff) else float("nan")
    decide = lambda v: None if np.isnan(v) else bool(v > 0.95)
    return {"n_with_screen": len(srs), "n_effective_with_screen": round(n_eff, 2),
            "dsr_screen_nominal": round(dsr, 4), "dsr_screen_effective": round(dsr_eff, 4),
            "admit_dsr_screen_nominal": decide(dsr), "admit_dsr_screen_effective": decide(dsr_eff)}


def deflation_inputs(trial_set: pd.DataFrame, months: int, floor_var: float | None,
                     cut: float = metrics.CLUSTER_CUT) -> dict[str, tuple[float, float]]:
    """(number of trials, variance of monthly Sharpe ratios) behind each DSR variant.

    v0: the trials' own cross-trial variance (the rule in `admission`).
    v1: v0 floored at floor_var, the variance of random-search trials in the same world.
    v2: one representative per correlation cluster; N is the number of clusters.
    v3: v0 floored at 1 / months, the null variance of a monthly Sharpe ratio over `months` months.
    v0, v1 and v3 come with the nominal and with the effective number of trials. A single usable
    trial has an effective count of 1 (where `admission` gives no decision).
    """
    srs = trial_set.apply(metrics.sharpe).dropna()
    var = float(srs.var()) if len(srs) > 1 else 0.0
    n_eff = metrics.effective_trials(trial_set)
    if np.isnan(n_eff) and int((trial_set.count() >= metrics.MIN_OBS).sum()) == 1:
        n_eff = 1.0
    counts = {"nominal": float(len(srs)), "effective": max(n_eff, 1.0) if not np.isnan(n_eff) else np.nan}
    floor = np.nan if floor_var is None else floor_var
    variances = {"v0": var, "v1": max(var, floor) if not np.isnan(floor) else np.nan,
                 "v3": max(var, 1.0 / months)}
    out = {f"{v}_{c}": (n, s2) for v, s2 in variances.items() for c, n in counts.items()}
    reps = metrics.cluster_representatives(trial_set[srs.index], cut)
    out["v2_clusters"] = (float(len(reps)), float(srs[reps].var()) if len(reps) > 1 else 0.0)
    return out


def dsr_variants(trials: pd.DataFrame, best: int, floor_var: float | None = None,
                 screen: pd.DataFrame | None = None, cut: float = metrics.CLUSTER_CUT) -> dict:
    """DSR of the best trial under every variant, on the proposed trials and, if given, with the screen.

    Returns {"months": T, "proposed": {variant: decision}, "with_screen": {...}}, where a decision is
    {"n", "var_sr", "dsr", "admit"} and admit is None when an input is missing.
    """
    x = trials[best]
    months = int(x.notna().sum())
    sets = {"proposed": trials}
    if screen is not None:
        sets["with_screen"] = pd.concat([trials, screen], axis=1)
    out: dict = {"months": months}
    for name, trial_set in sets.items():
        out[name] = {}
        for variant, (n, var) in deflation_inputs(trial_set, months, floor_var, cut).items():
            dsr = np.nan if np.isnan(n) or np.isnan(var) else metrics.deflated_sharpe(x, n, var)
            out[name][variant] = {"n": n, "var_sr": var, "dsr": round(dsr, 4),
                                  "admit": None if np.isnan(dsr) else bool(dsr > 0.95)}
    return out


def mask_check(records: list[dict], home: pd.DataFrame, mask: Mask, split: Split) -> bool:
    """True if unmasking reproduces every trial's logged design IR (so the mask is the one used)."""
    design = home.loc[split.design[0]:split.design[1]]
    for r in records:
        ir = period_ir(design, unmask(r["strategy"], mask), split.design)
        if not np.isclose(round(ir, 3), r["stats"]["ir_ann"], atol=2e-3, equal_nan=True):
            return False
    return True


def summarise(ledger_path: Path, series_dir: Path, panels: dict[str, pd.DataFrame], market: str,
              mask: Mask, split: Split, world: str, oos: bool = False,
              design_panel: pd.DataFrame | None = None) -> dict:
    """Summarise one search. Validation/holdout results only if oos is True (real world).

    Later periods may be opened only for markets in PILOT_OOS_MARKETS; anything else raises.
    """
    if oos and market not in PILOT_OOS_MARKETS:
        raise PermissionError(f"later periods of {market} are closed (not in PILOT_OOS_MARKETS)")
    trials, records = trial_matrix(ledger_path, series_dir)
    rows = read(ledger_path)
    all_records = [r for r in rows if "trial" in r]
    aborted = any(r.get("event") == "aborted" for r in rows)
    records = [r for r in records if r["stats"]["ir_ann"] == r["stats"]["ir_ann"]]  # drop NaN IR
    if not records:
        return {"valid_trials": 0, "total_trials": len(all_records), "aborted": aborted,
                "eval_version": EVAL_VERSION}
    trials = trials[[r["trial"] for r in records]]
    design_ir = {r["trial"]: r["stats"]["ir_ann"] for r in records}
    best = max(design_ir, key=design_ir.get)
    median_trial = sorted(design_ir, key=design_ir.get)[(len(design_ir) - 1) // 2]
    out = {"eval_version": EVAL_VERSION, "aborted": aborted,
           "total_trials": len(all_records), "valid_trials": len(records),
           "infra_failures": sum(1 for r in all_records if r.get("infra_failure")),
           "distinct_strategies": len({r["key"] for r in records}),
           "best_trial": best, "best_key": next(r["key"] for r in records if r["trial"] == best),
           "best_design_ir": design_ir[best], "median_design_ir": design_ir[median_trial],
           **admission(trials, best)}
    if design_panel is not None:
        out.update(screen_admission(trials, best, design_panel))
    out["oos_evaluated"] = bool(world == "real" and oos)
    if not out["oos_evaluated"]:
        return out
    rec = {r["trial"]: r for r in records}
    s_best, s_med = unmask(rec[best]["strategy"], mask), unmask(rec[median_trial]["strategy"], mask)
    home = panels[market]
    out.update({
        "best_validation_ir": round(period_ir(home, s_best, split.validation), 3),
        "best_holdout_ir": round(period_ir(home, s_best, split.holdout), 3),
        "median_holdout_ir": round(period_ir(home, s_med, split.holdout), 3),
        "best_breakeven_bp_design": breakeven_bp(home.loc[split.design[0]:split.design[1]], s_best,
                                                 split.design),
        "best_breakeven_bp_holdout": breakeven_bp(home, s_best, split.holdout),
    })
    # Premium decay reference: median design IR minus median holdout IR over all valid trials.
    # Both medians over the same trials: those with a finite holdout IR.
    pairs = [(design_ir[r["trial"]], period_ir(home, unmask(r["strategy"], mask), split.holdout))
             for r in records]
    pairs = [(d, h) for d, h in pairs if np.isfinite(h)]
    med_design = float(np.median([d for d, _ in pairs]))
    med_hold = float(np.median([h for _, h in pairs]))
    out["all_trials_median_design_ir"] = round(med_design, 3)
    out["all_trials_median_holdout_ir"] = round(med_hold, 3)
    out["premium_decay"] = round(med_design - med_hold, 3)
    out["best_drop"] = round(out["best_design_ir"] - out["best_holdout_ir"], 3)
    out["selection_loss"] = round(out["best_drop"] - out["premium_decay"], 3)
    out["selection_loss_single_median_trial"] = round(
        out["best_drop"] - (out["median_design_ir"] - out["median_holdout_ir"]), 3)
    return out
