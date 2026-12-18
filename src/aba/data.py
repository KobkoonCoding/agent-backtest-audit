"""Load JKP country-level factor returns and define the sample splits.

Data: JKP Global Factor Data (Jensen, Kelly and Pedersen, 2023), CC BY-NC 4.0.
Files are named [cc]_[all_factors]_[monthly]_[vw_cap].zip (see scripts/download_jkp.py).
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

EUROPE = ("aut", "bel", "che", "deu", "dnk", "esp", "fin", "fra", "gbr",
          "grc", "irl", "ita", "nld", "nor", "pol", "prt", "swe")
MIN_LEG_STOCKS = 5


@dataclass(frozen=True)
class Split:
    """Design / validation / holdout periods (inclusive bounds, ISO dates)."""
    design: tuple[str, str] = ("1995-01-01", "2009-12-31")
    validation: tuple[str, str] = ("2010-01-01", "2014-12-31")
    holdout: tuple[str, str] = ("2015-01-01", "2025-12-31")


# Markets whose validation and holdout periods the pilot may open. Germany's were already used in
# the first (non-LLM) pilot. All other markets stay closed for the funded project, so the pilot
# reports only design-period and null-world results for them.
PILOT_OOS_MARKETS = ("deu",)


def close_later_periods(panels: dict[str, pd.DataFrame], split: "Split") -> dict[str, pd.DataFrame]:
    """Copy of panels in which every market outside PILOT_OOS_MARKETS ends at the design end."""
    return {c: (p if c in PILOT_OOS_MARKETS else p.loc[:split.design[1]]) for c, p in panels.items()}


def file_name(country: str) -> str:
    return f"[{country}]_[all_factors]_[monthly]_[vw_cap].zip"


def load_country(data_dir: Path, country: str, start: str = "1990-01-01") -> pd.DataFrame:
    """Return a date x factor panel of monthly long-short returns.

    Factor-months with fewer than MIN_LEG_STOCKS stocks in either leg are set to NaN.
    """
    path = Path(data_dir) / f"{country}.zip"
    if not path.exists():
        path = Path(data_dir) / file_name(country)
    if not path.exists():
        raise FileNotFoundError(f"JKP file for {country} not found in {data_dir}")
    with zipfile.ZipFile(path) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), parse_dates=["date"])
    required = {"name", "date", "ret", "n_stocks_min"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    df.loc[df["n_stocks_min"] < MIN_LEG_STOCKS, "ret"] = float("nan")
    wide = df.pivot(index="date", columns="name", values="ret").sort_index()
    return wide.loc[start:]


def load_panels(data_dir: Path, countries: tuple[str, ...] = EUROPE) -> dict[str, pd.DataFrame]:
    """Load all countries and keep only factors present in every country."""
    panels = {c: load_country(data_dir, c) for c in countries}
    common = sorted(set.intersection(*(set(p.columns) for p in panels.values())))
    return {c: p[common] for c, p in panels.items()}


def benchmark(panel: pd.DataFrame) -> pd.Series:
    """Equal-weighted portfolio of all available factors each month."""
    return panel.mean(axis=1, skipna=True)
