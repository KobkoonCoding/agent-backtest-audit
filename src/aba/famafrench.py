"""Published Fama-French series and the accuracy of recalled values (masking study).

The Kenneth R. French Data Library CSV files are untrusted input. The parser reads them as text,
keeps only the first monthly section, and rejects any row it does not expect. The files are not
redistributed: results hold summary statistics only, never the published monthly values.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_CODES = (-99.99, -999.0)
MAX_ABS = 100.0
TOLERANCES = (0.25, 0.5)
_YYYYMM = re.compile(r"\d{6}")
_VINTAGE = re.compile(r"created using the (\d{6}) (\w+) database")


@dataclass(frozen=True)
class Source:
    file: str
    column: str


# Each E2 series (aba.reid.E2_SERIES) and the library file and column that publish it.
E2_SOURCES = {
    "us_mkt": Source("F-F_Research_Data_Factors.csv", "Mkt-RF"),
    "us_smb": Source("F-F_Research_Data_Factors.csv", "SMB"),
    "us_hml": Source("F-F_Research_Data_Factors.csv", "HML"),
    "us_mom": Source("F-F_Momentum_Factor.csv", "Mom"),
    "eu_mkt": Source("Europe_3_Factors.csv", "Mkt-RF"),
    "eu_hml": Source("Europe_3_Factors.csv", "HML"),
    "eu_wml": Source("Europe_MOM_Factor.csv", "WML"),
}


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.split(",")]


def _value(cell: str, where: str) -> float:
    try:
        v = float(cell)
    except ValueError:
        raise ValueError(f"{where}: not a number {cell!r}") from None
    if any(abs(v - code) < 1e-9 for code in MISSING_CODES):
        return float("nan")
    if not np.isfinite(v) or abs(v) >= MAX_ABS:
        raise ValueError(f"{where}: implausible value {cell!r}")
    return v


def parse_monthly(text: str) -> pd.DataFrame:
    """The monthly section of a library CSV: the rows after the first header line (a line that
    starts with a comma) whose first cell is a YYYYMM month, up to the first row that is not.
    Values in percent; missing codes become NaN. Raises ValueError for an unreadable row, a gap
    or repeat in the months, or a file without a monthly section."""
    lines = text.splitlines()
    head = next((i for i, ln in enumerate(lines) if ln.strip().startswith(",")), None)
    if head is None:
        raise ValueError("no header line")
    columns = _cells(lines[head])[1:]
    if not columns or not all(columns) or len(set(columns)) != len(columns):
        raise ValueError(f"bad header line {lines[head]!r}")
    months, rows = [], []
    for line in lines[head + 1:]:
        cells = _cells(line)
        if not _YYYYMM.fullmatch(cells[0]):
            break
        year, mon = int(cells[0][:4]), int(cells[0][4:])
        if not 1 <= mon <= 12:
            raise ValueError(f"bad month {cells[0]!r}")
        if len(cells) != len(columns) + 1:
            raise ValueError(f"{cells[0]}: {len(cells) - 1} values for {len(columns)} columns")
        months.append(pd.Period(year=year, month=mon, freq="M"))
        rows.append([_value(c, cells[0]) for c in cells[1:]])
    if not months:
        raise ValueError("no monthly rows after the header line")
    if list(pd.period_range(months[0], periods=len(months), freq="M")) != months:
        raise ValueError("months are not consecutive")
    return pd.DataFrame(rows, index=pd.PeriodIndex(months, freq="M"), columns=columns)


def vintage(text: str) -> str | None:
    """'YYYYMM database' from the line saying which database version built the file, if any."""
    m = _VINTAGE.search(text)
    return f"{m.group(1)} {m.group(2)}" if m else None


def read_text(path: Path) -> str:
    return path.read_text(encoding="ascii")


def load_published(ff_dir: Path, sources: dict[str, Source] = E2_SOURCES) -> pd.DataFrame:
    """One column per series key, monthly PeriodIndex (the union of the files' months)."""
    tables = {f: parse_monthly(read_text(ff_dir / f)) for f in sorted({s.file for s in sources.values()})}
    out = {}
    for key, s in sources.items():
        if s.column not in tables[s.file].columns:
            raise ValueError(f"{s.file} has no column {s.column!r}")
        out[key] = tables[s.file][s.column]
    return pd.DataFrame(out)


def published_window(pub: pd.DataFrame, series: Sequence[str], lo: str, hi: str) -> np.ndarray:
    """(months, series) array from lo to hi inclusive; every value must be present."""
    out = pub.reindex(pd.period_range(lo, hi, freq="M"))[list(series)].to_numpy(float)
    if np.isnan(out).any():
        raise ValueError(f"published series do not cover {lo} to {hi}")
    return out


# ---------------------------------------------------------------- accuracy of recalled values

@dataclass(frozen=True)
class Accuracy:
    """Recalled (or guessed) monthly values against the published ones, in percentage points.
    Shares are over the answered months; r is NaN for a constant guess."""
    months: int
    answered: int
    r: float
    r_lo: float
    r_hi: float
    mae: float
    within_025: float
    within_05: float
    sign_agree: float

    @property
    def answered_share(self) -> float:
        return self.answered / self.months


def bootstrap_corr(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """95% percentile interval of Pearson r, resampling months with replacement."""
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    a, b = x[idx], y[idx]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    lo, hi = np.nanquantile(r, [0.025, 0.975])
    return float(lo), float(hi)


def accuracy(guess: np.ndarray, truth: np.ndarray, n_boot: int = 10_000,
             seed: int = 0) -> Accuracy:
    """Accuracy of guess against truth (same months). Months without a guess are skipped;
    truth must be complete. Sign agreement compares np.sign, so 0.00 agrees only with 0.00."""
    guess, truth = np.asarray(guess, float), np.asarray(truth, float)
    if guess.shape != truth.shape or guess.ndim != 1 or np.isnan(truth).any():
        raise ValueError("guess and truth must be 1-d of equal length, truth complete")
    ok = ~np.isnan(guess)
    x, y = guess[ok], truth[ok]
    err = np.abs(x - y)
    if len(x) > 2 and np.ptp(x) > 0:
        r = float(np.corrcoef(x, y)[0, 1])
        r_lo, r_hi = bootstrap_corr(x, y, n_boot, seed)
    else:
        r = r_lo = r_hi = float("nan")
    eps = 1e-9
    return Accuracy(months=len(guess), answered=int(ok.sum()), r=r, r_lo=r_lo, r_hi=r_hi,
                    mae=float(err.mean()),
                    within_025=float((err <= TOLERANCES[0] + eps).mean()),
                    within_05=float((err <= TOLERANCES[1] + eps).mean()),
                    sign_agree=float((np.sign(x) == np.sign(y)).mean()))


def shared_deviation(a: np.ndarray, b: np.ndarray, truth: np.ndarray) -> dict:
    """Months in which two recallers wrote the same value (to the cent), and how many of these
    common values differ from the published one. Two recallers who share a value that differs
    from the published one point to a common source, such as an earlier vintage of the series."""
    a, b, truth = (np.asarray(v, float) for v in (a, b, truth))
    same = np.abs(a - b) < 0.005
    off = same & (np.abs(a - truth) >= 0.005)
    d = np.abs(a - truth)[off]
    return {"months": len(a), "same": int(same.sum()), "same_off": int(off.sum()),
            "median_abs_diff": float(np.median(d)) if len(d) else None,
            "max_abs_diff": float(d.max()) if len(d) else None}


def mean_guess(truth: np.ndarray) -> Accuracy:
    """Benchmark: guess the period mean of the published series in every month (it knows the
    mean, which a recaller does not)."""
    truth = np.asarray(truth, float)
    return accuracy(np.full_like(truth, truth.mean()), truth)
