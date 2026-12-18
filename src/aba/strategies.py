"""Strategy grammar and backtest (no look-ahead).

A strategy selects 1-5 factors, a sign per factor, a weighting scheme and a timing rule.
All timing and weighting signals use data up to t-1 only (shifted by one month).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEIGHTINGS = ("equal", "inverse_vol")
TIMINGS = ("none", "tsmom12", "vol_target")
MAX_FACTORS = 5
VOL_TARGET_MONTHLY = 0.02


@dataclass(frozen=True)
class Strategy:
    factors: tuple[str, ...]
    signs: tuple[int, ...]
    weighting: str = "equal"
    timing: str = "none"

    def key(self) -> str:
        legs = ",".join(f"{'+' if s > 0 else '-'}{f}" for f, s in zip(self.factors, self.signs))
        return f"{legs}|{self.weighting}|{self.timing}"


class InvalidStrategy(ValueError):
    pass


def _normalise_id(f) -> str:
    """Accept 'F012', 'f12' or 12 for factor F012."""
    text = str(f).strip().upper()
    digits = text[1:] if text.startswith("F") else text
    return f"F{int(digits):03d}" if digits.isascii() and digits.isdigit() else text


def _parse_sign(x) -> int:
    """Accept 1, -1, 1.0, -1.0, "1", "+1", "-1"; reject booleans and anything else."""
    if isinstance(x, bool):
        raise InvalidStrategy("'signs' must be +1/-1, not true/false")
    if isinstance(x, (int, float)) and x in (1, -1):
        return int(x)
    if isinstance(x, str) and x.strip() in ("1", "+1", "-1"):
        return int(x.strip())
    raise InvalidStrategy(f"'signs' must be +1/-1, got {x!r}")


def parse_strategy(obj: dict, valid_ids: set[str]) -> Strategy:
    """Validate an agent's JSON proposal and return a Strategy."""
    if not isinstance(obj, dict):
        raise InvalidStrategy("proposal is not a JSON object")
    factors = obj.get("factors")
    if not isinstance(factors, list) or not 1 <= len(factors) <= MAX_FACTORS:
        raise InvalidStrategy(f"'factors' must list 1-{MAX_FACTORS} factor IDs")
    factors = [_normalise_id(f) for f in factors]
    unknown = [f for f in factors if f not in valid_ids]
    if unknown:
        raise InvalidStrategy(f"unknown factor IDs: {unknown}")
    if len(set(factors)) != len(factors):
        raise InvalidStrategy("duplicate factor IDs")
    signs = obj.get("signs")
    if signs is None:  # documented default: all factors long
        signs = [1] * len(factors)
    if not isinstance(signs, list) or len(signs) != len(factors):
        raise InvalidStrategy("'signs' must be a list of +1/-1, one per factor")
    signs = [_parse_sign(x) for x in signs]
    if any(x not in (-1, 1) for x in signs):
        raise InvalidStrategy("'signs' must be +1/-1, one per factor")
    weighting = str(obj.get("weighting", "equal"))
    timing = str(obj.get("timing", "none"))
    if weighting not in WEIGHTINGS:
        raise InvalidStrategy(f"'weighting' must be one of {WEIGHTINGS}")
    if timing not in TIMINGS:
        raise InvalidStrategy(f"'timing' must be one of {TIMINGS}")
    order = np.argsort(factors)
    return Strategy(tuple(factors[i] for i in order), tuple(int(signs[i]) for i in order),
                    weighting, timing)


def _timing_scale(r: pd.Series, timing: str) -> pd.Series:
    if timing == "none":
        return pd.Series(1.0, index=r.index)
    if timing == "tsmom12":
        return np.sign(r.rolling(12).sum().shift(1))
    vol = r.rolling(12).std().shift(1)
    return VOL_TARGET_MONTHLY / vol


def weights(panel: pd.DataFrame, s: Strategy) -> pd.DataFrame:
    """Monthly portfolio weights on each selected factor (known at month start)."""
    signed = panel[list(s.factors)] * np.array(s.signs)
    scale = pd.DataFrame({f: _timing_scale(signed[f], s.timing) for f in s.factors})
    if s.weighting == "equal":
        base = pd.DataFrame(1.0 / len(s.factors), index=panel.index, columns=list(s.factors))
    else:
        inv = 1.0 / signed.rolling(12).std().shift(1)
        base = inv.div(inv.sum(axis=1), axis=0)
    w = base * scale * np.array(s.signs)
    return w


def returns(panel: pd.DataFrame, s: Strategy) -> pd.Series:
    """Strategy return series (NaN until all signals are defined)."""
    w = weights(panel, s)
    r = (w * panel[list(s.factors)]).sum(axis=1, min_count=len(s.factors))
    return r.where(w.notna().all(axis=1))


def turnover(panel: pd.DataFrame, s: Strategy) -> pd.Series:
    """Sum of absolute monthly changes in factor weights (between-factor trading only)."""
    w = weights(panel, s)
    valid = w.notna().all(axis=1)
    turn = w.fillna(0.0).diff().abs().sum(axis=1)
    first = valid.idxmax() if valid.any() else None
    turn = turn.where(valid & valid.shift(1, fill_value=False))
    if first is not None:
        turn.loc[first] = float("nan")
    return turn
