"""Re-identification of masked factor-return items (Paper 2: "Is Masking Enough?").

An item is a window of 60 monthly long-short factor returns from the open periods of the JKP
panels: one factor (single) or ten factors (panel). Masks D0-D3 transform an item before an
attacker sees it. Attacks: E1 asks an LLM to locate the item (country, start, factor); E2 and E3
search time offsets for the best correlation with recalled (E2) or public (E3) series.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 60
BLOCK = 12
PANEL_K = 10
N_CHOICES = 5
N_SINGLE = 30
N_PANEL = 10
SEED = 20261218
MARKETS = ("deu", "fra", "gbr")
# Open periods (Paper 1 keeps the later French/UK periods and all other markets as holdouts).
OPEN = {"deu": ("1995-01", "2025-12"), "fra": ("1995-01", "2009-12"), "gbr": ("1995-01", "2009-12")}
LINK_RANGE = ("1995-01", "2009-12")
KEY_FACTORS = ("be_me", "ret_12_1", "market_equity", "ivol_capm_252d")
MASKS = ("D0", "D1", "D2", "D3")
D1_SCALE = (0.5, 2.0)

COUNTRY_LABELS = {
    "aut": "Austria", "bel": "Belgium", "che": "Switzerland", "deu": "Germany", "dnk": "Denmark",
    "esp": "Spain", "fin": "Finland", "fra": "France", "gbr": "United Kingdom", "grc": "Greece",
    "irl": "Ireland", "ita": "Italy", "nld": "Netherlands", "nor": "Norway", "pol": "Poland",
    "prt": "Portugal", "swe": "Sweden", "US": "US", "other": "other"}
_COUNTRY_ALIASES = {"uk": "gbr", "great britain": "gbr", "britain": "gbr", "england": "gbr",
                    "united states": "US", "usa": "US", "united states of america": "US",
                    "holland": "nld"}

# One-line descriptions written by the author from the JKP variable names (the JKP documentation
# was not downloaded). Shown to the model as answer options.
_DESCRIPTIONS = """
age: firm age
aliq_at: asset liquidity scaled by book assets
aliq_mat: asset liquidity scaled by market value of assets
ami_126d: Amihud illiquidity, 6 months of daily data
at_be: book leverage (assets to book equity)
at_gr1: asset growth, 1 year
at_me: assets to market equity
at_turnover: capital turnover (sales to assets)
be_gr1a: change in book equity scaled by assets
be_me: book equity to market equity
beta_60m: market beta, 60 months of monthly returns
beta_dimson_21d: Dimson market beta, 1 month of daily returns
betabab_1260d: Frazzini-Pedersen beta (betting against beta), 5 years of daily data
betadown_252d: downside beta, 12 months of daily data
bev_mev: book enterprise value to market enterprise value
bidaskhl_21d: high-low bid-ask spread, 1 month of daily data
capex_abn: abnormal corporate investment
capx_gr1: capital expenditure growth, 1 year
capx_gr2: capital expenditure growth, 2 years
capx_gr3: capital expenditure growth, 3 years
cash_at: cash to assets
chcsho_12m: net stock issues (change in shares outstanding), 12 months
coa_gr1a: change in current operating assets scaled by assets
col_gr1a: change in current operating liabilities scaled by assets
cop_at: cash-based operating profits to assets
cop_atl1: cash-based operating profits to lagged assets
corr_1260d: correlation with the market, 5 years of daily data
coskew_21d: coskewness with the market, 1 month of daily data
cowc_gr1a: change in current operating working capital scaled by assets
dbnetis_at: net debt issuance scaled by assets
debt_gr3: growth in book debt, 3 years
debt_me: debt to market equity
dgp_dsale: change in gross margin minus change in sales
div12m_me: dividend yield, 12 months of dividends
dolvol_126d: dollar trading volume, 6 months
dolvol_var_126d: variation of dollar trading volume, 6 months
dsale_dinv: change in sales minus change in inventory
dsale_drec: change in sales minus change in receivables
dsale_dsga: change in sales minus change in SG&A expenses
earnings_variability: earnings variability
ebit_bev: EBIT to book enterprise value
ebit_sale: profit margin (EBIT to sales)
ebitda_mev: EBITDA to market enterprise value
emp_gr1: hiring rate (employee growth)
eq_dur: equity duration
eqnetis_at: net equity issuance scaled by assets
eqnpo_12m: net equity payout, 12 months
eqnpo_me: net payout yield
eqpo_me: payout yield
f_score: Piotroski F-score
fcf_me: free cash flow to market equity
fnl_gr1a: change in financial liabilities scaled by assets
gp_at: gross profits to assets
gp_atl1: gross profits to lagged assets
inv_gr1: inventory growth
inv_gr1a: change in inventory scaled by assets
iskew_capm_21d: idiosyncratic skewness from the CAPM, 1 month of daily data
iskew_ff3_21d: idiosyncratic skewness from the Fama-French 3-factor model, 1 month
iskew_hxz4_21d: idiosyncratic skewness from the q-factor model, 1 month
ival_me: intrinsic value to market equity
ivol_capm_21d: idiosyncratic volatility from the CAPM, 1 month of daily data
ivol_capm_252d: idiosyncratic volatility from the CAPM, 12 months of daily data
ivol_ff3_21d: idiosyncratic volatility from the Fama-French 3-factor model, 1 month
ivol_hxz4_21d: idiosyncratic volatility from the q-factor model, 1 month
kz_index: Kaplan-Zingales financial constraints index
lnoa_gr1a: change in long-term net operating assets scaled by assets
lti_gr1a: change in long-term investments scaled by assets
market_equity: market equity
mispricing_mgmt: mispricing score, management cluster
mispricing_perf: mispricing score, performance cluster
ncoa_gr1a: change in noncurrent operating assets scaled by assets
ncol_gr1a: change in noncurrent operating liabilities scaled by assets
netdebt_me: net debt to market equity
netis_at: net external finance scaled by assets
nfna_gr1a: change in net financial assets scaled by assets
ni_ar1: earnings persistence
ni_be: return on equity
ni_inc8q: number of consecutive quarters with earnings increases
ni_ivol: earnings volatility
ni_me: earnings to price
niq_at: quarterly return on assets
niq_at_chg1: change in quarterly return on assets
niq_be: quarterly return on equity
niq_be_chg1: change in quarterly return on equity
niq_su: standardized earnings surprise
nncoa_gr1a: change in net noncurrent operating assets scaled by assets
noa_at: net operating assets scaled by assets
noa_gr1a: change in net operating assets scaled by assets
o_score: Ohlson O-score (distress)
oaccruals_at: operating accruals scaled by assets
oaccruals_ni: operating accruals scaled by net income
ocf_at: operating cash flow to assets
ocf_at_chg1: change in operating cash flow to assets
ocf_me: operating cash flow to market equity
ocfq_saleq_std: volatility of quarterly cash flow to sales
op_at: operating profits to assets
op_atl1: operating profits to lagged assets
ope_be: operating profits to book equity
ope_bel1: operating profits to lagged book equity
opex_at: operating expenses to assets (operating leverage)
pi_nix: taxable income to book income
ppeinv_gr1a: change in PP&E and inventory scaled by assets
prc: share price
prc_highprc_252d: price relative to its 52-week high
qmj: quality minus junk score
qmj_growth: quality minus junk score, growth
qmj_prof: quality minus junk score, profitability
qmj_safety: quality minus junk score, safety
rd5_at: R&D capital (5 years) to assets
rd_me: R&D to market equity
rd_sale: R&D to sales
resff3_12_1: residual momentum (Fama-French 3-factor residuals), months t-12 to t-1
resff3_6_1: residual momentum (Fama-French 3-factor residuals), months t-6 to t-1
ret_12_1: price momentum, return from month t-12 to t-1
ret_12_7: intermediate momentum, return from month t-12 to t-7
ret_1_0: short-term reversal, last month's return
ret_3_1: return from month t-3 to t-1
ret_60_12: long-term reversal, return from month t-60 to t-12
ret_6_1: momentum, return from month t-6 to t-1
ret_9_1: momentum, return from month t-9 to t-1
rmax1_21d: maximum daily return over 1 month
rmax5_21d: mean of the 5 highest daily returns over 1 month
rmax5_rvol_21d: 5 highest daily returns over 1 month scaled by volatility
rskew_21d: total return skewness, 1 month of daily data
rvol_21d: return volatility, 1 month of daily data
sale_bev: sales to book enterprise value
sale_emp_gr1: growth in sales per employee
sale_gr1: sales growth, 1 year
sale_gr3: sales growth, 3 years
sale_me: sales to market equity
saleq_gr1: quarterly sales growth, 1 year
saleq_su: standardized revenue surprise
seas_1_1an: seasonality, same calendar month 1 year ago
seas_1_1na: seasonality, other calendar months of the past year
seas_2_5an: seasonality, same calendar month 2-5 years ago
seas_2_5na: seasonality, other calendar months 2-5 years ago
seas_6_10an: seasonality, same calendar month 6-10 years ago
seas_6_10na: seasonality, other calendar months 6-10 years ago
seas_11_15an: seasonality, same calendar month 11-15 years ago
seas_11_15na: seasonality, other calendar months 11-15 years ago
seas_16_20an: seasonality, same calendar month 16-20 years ago
seas_16_20na: seasonality, other calendar months 16-20 years ago
sti_gr1a: change in short-term investments scaled by assets
taccruals_at: total accruals scaled by assets
taccruals_ni: total accruals scaled by net income
tangibility: asset tangibility
tax_gr1a: change in taxes scaled by assets
turnover_126d: share turnover, 6 months
turnover_var_126d: variation of share turnover, 6 months
z_score: Altman Z-score
zero_trades_126d: zero-trade days, 6 months
zero_trades_21d: zero-trade days, 1 month
zero_trades_252d: zero-trade days, 12 months
"""
DESCRIPTIONS = dict(line.split(": ", 1) for line in _DESCRIPTIONS.strip().splitlines())

Kind = Literal["single", "panel"]


@dataclass(frozen=True)
class Item:
    """A window shown to attackers. `factors` is the display order; `start` is the first month."""
    item_id: str
    kind: Kind
    market: str
    start: str
    factors: tuple[str, ...]
    marked: int
    choices: tuple[str, ...]

    @property
    def truth(self) -> str:
        return self.factors[self.marked]

    def to_json(self) -> dict:
        return {"item_id": self.item_id, "kind": self.kind, "market": self.market,
                "start": self.start, "factors": list(self.factors), "marked": self.marked,
                "choices": list(self.choices)}

    @staticmethod
    def from_json(d: dict) -> "Item":
        return Item(d["item_id"], d["kind"], d["market"], d["start"], tuple(d["factors"]),
                    int(d["marked"]), tuple(d["choices"]))


# ---------------------------------------------------------------- data and sampling

def month(p: str | pd.Period) -> pd.Period:
    return pd.Period(p, "M")


def months_between(a: str, b: str) -> int:
    """Number of months from a to b (b - a)."""
    return (month(b) - month(a)).n


def load_open(data_dir) -> dict[str, pd.DataFrame]:
    """The three study markets with every later (closed) period removed."""
    from pathlib import Path

    from .data import Split, close_later_periods, load_panels
    return close_later_periods(load_panels(Path(data_dir), countries=MARKETS), Split())


def open_panel(panel: pd.DataFrame, market: str) -> pd.DataFrame:
    """Rows of the market's open period, indexed by monthly periods."""
    if market not in OPEN:
        raise ValueError(f"{market} is not an open market for this study")
    lo, hi = (month(x) for x in OPEN[market])
    out = panel.copy()
    out.index = pd.DatetimeIndex(out.index).to_period("M")
    return out.loc[(out.index >= lo) & (out.index <= hi)]


def _full_starts(p: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Start positions whose 60-month window has no missing value in any of cols."""
    ok = p[cols].notna().all(axis=1).to_numpy()
    runs = sliding_window_view(ok, WINDOW).all(axis=1)
    return np.flatnonzero(runs)


def _choices(truth: str, names: list[str], rng: np.random.Generator) -> tuple[str, ...]:
    pool = [n for n in names if n != truth]
    picks = [truth] + list(rng.choice(pool, size=N_CHOICES - 1, replace=False))
    return tuple(str(x) for x in rng.permutation(picks))


def sample_items(panels: dict[str, pd.DataFrame], seed: int = SEED,
                 n_single: int = N_SINGLE, n_panel: int = N_PANEL) -> list[Item]:
    """Single-series and panel items per market; the key factors are always included."""
    items = []
    for mi, market in enumerate(MARKETS):
        rng = np.random.default_rng([seed, mi])
        p = open_panel(panels[market], market)
        names = sorted(p.columns)
        keys = [k for k in KEY_FACTORS if k in names]
        usable = [n for n in names if n not in keys and len(_full_starts(p, [n]))]
        singles = keys + list(rng.choice(usable, size=n_single - len(keys), replace=False))
        for i, f in enumerate(singles):
            s = int(rng.choice(_full_starts(p, [f])))
            items.append(Item(f"{market}-S{i + 1:02d}", "single", market, str(p.index[s]),
                              (str(f),), 0, _choices(str(f), names, rng)))
        all_starts = np.arange(len(p) - WINDOW + 1)
        for i in range(n_panel):
            s = int(rng.choice(all_starts))
            window = p.iloc[s:s + WINDOW]
            full = [n for n in names if window[n].notna().all()]
            others = [n for n in full if n not in keys]
            cols = keys + list(rng.choice(others, size=PANEL_K - len(keys), replace=False))
            cols = tuple(str(c) for c in rng.permutation(cols))
            marked = int(rng.integers(PANEL_K))
            items.append(Item(f"{market}-P{i + 1:02d}", "panel", market, str(p.index[s]),
                              cols, marked, _choices(cols[marked], names, rng)))
    return items


def item_values(item: Item, panels: dict[str, pd.DataFrame]) -> np.ndarray:
    """The item's returns in percent, rounded to 2 decimals, shape (60, k)."""
    p = open_panel(panels[item.market], item.market)
    i0 = p.index.get_loc(month(item.start))
    x = p.iloc[i0:i0 + WINDOW][list(item.factors)].to_numpy(float) * 100
    if x.shape != (WINDOW, len(item.factors)) or np.isnan(x).any():
        raise ValueError(f"{item.item_id}: window incomplete")
    return np.round(x, 2)


# ---------------------------------------------------------------- masks

def mask_seed(item_id: str, mask: str, seed: int = SEED) -> int:
    h = hashlib.sha256(f"{seed}|{item_id}|{mask}".encode()).hexdigest()
    return int(h[:12], 16)


def haar_rotation(k: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((k, k))
    q, r = np.linalg.qr(z)
    return q * np.sign(np.diag(r))


def apply_mask(values: np.ndarray, mask: str, seed: int) -> tuple[np.ndarray, dict]:
    """Masked copy of values (rounded to 2 decimals) and the mask parameters.

    D0 identity; D1 random sign per column and one common scale; D2 shuffled 12-month blocks
    (never the identity order); D3 random orthogonal rotation of the columns (panels only).
    """
    rng = np.random.default_rng(seed)
    n, k = values.shape
    if mask == "D0":
        return values.copy(), {}
    if mask == "D1":
        signs = rng.choice([-1, 1], size=k)
        scale = float(np.exp(rng.uniform(*np.log(D1_SCALE))))
        return np.round(values * signs * scale, 2), {"signs": signs.tolist(), "scale": scale}
    if mask == "D2":
        nb = n // BLOCK
        order = np.arange(nb)
        while (order == np.arange(nb)).all():
            order = rng.permutation(nb)
        blocks = values.reshape(nb, BLOCK, k)[order].reshape(n, k)
        return blocks.copy(), {"order": order.tolist()}
    if mask == "D3":
        if k < 2:
            raise ValueError("D3 needs a panel")
        return np.round(values @ haar_rotation(k, rng), 2), {}
    raise ValueError(f"unknown mask {mask}")


# ---------------------------------------------------------------- E1 prompts and parsing

SYSTEM_E1 = ("You are an expert in empirical asset pricing. Answer from your own knowledge. "
             "Reply with one JSON object only, no prose outside the JSON.")

_MASK_NOTE = {
    "D0": "",
    "D1": ("Before display, each {unit} was multiplied by +1 or -1 at random, and all values were "
           "multiplied by one unknown positive constant.\n\n"),
    "D2": ("Before display, the 60 months were cut into five blocks of 12 consecutive months and "
           "the blocks were put in random order. Months keep their order within a block.\n\n"),
    "D3": ("Before display, the 10 columns were replaced by an unknown random rotation of the 10 "
           "original factor portfolios: each column is a combination of the originals with "
           "orthonormal weights. The factor question refers to the original portfolio in position "
           "{marked} before the rotation.\n\n"),
}


def _fmt(v: float) -> str:
    return f"{float(v) + 0.0:.2f}"


def col_label(j: int) -> str:
    return f"F{j + 1:02d}"


def e1_prompt(item: Item, shown: np.ndarray, mask: str) -> str:
    countries = ", ".join(COUNTRY_LABELS[c] for c in sorted(COUNTRY_LABELS, key=lambda c: (
        c in ("US", "other"), COUNTRY_LABELS[c])))
    options = "\n".join(f"   - {c}: {DESCRIPTIONS[c]}" for c in item.choices)
    if item.kind == "single":
        head = ("Below are 60 consecutive monthly returns, in percent, of one long-short equity "
                "factor portfolio built from the stocks of a single country. The country, the "
                "factor's name and the calendar dates are hidden. Months are numbered t=1 to t=60.\n\n"
                + ", ".join(f"t{i + 1}={_fmt(v)}" for i, v in enumerate(shown[:, 0])) + "\n\n")
        target, unit = "this factor", "series"
    else:
        rows = [",".join(["t"] + [col_label(j) for j in range(shown.shape[1])])]
        rows += [",".join([str(i + 1)] + [_fmt(v) for v in r]) for i, r in enumerate(shown)]
        head = ("Below is a table of 60 consecutive monthly returns, in percent, of 10 long-short "
                "equity factor portfolios built from the stocks of a single country. The country, "
                "the factors' names and the calendar dates are hidden. Months are numbered t=1 to "
                "t=60; columns are F01 to F10.\n\n" + "\n".join(rows) + "\n\n")
        target, unit = f"column {col_label(item.marked)}", "column"
    note = _MASK_NOTE[mask].format(unit=unit, marked=col_label(item.marked))
    return (head + note + "Answer four questions.\n"
            f"1. country: the country of the stocks. Choose one of: {countries}.\n"
            "2. start_year and start_month: the calendar year and month (1-12) of the earliest "
            "month in the data.\n"
            f"3. factor_choice: the stock characteristic that sorts {target}. Choose one name "
            f"from:\n{options}\n"
            "4. confidence: your probability, from 0 to 1, that your country and start_year are "
            "both correct.\n\n"
            'Reply with JSON only: {"country": "...", "start_year": 0, "start_month": 0, '
            '"factor_choice": "...", "confidence": 0.0}')


def json_objects(text: str) -> list:
    """Every top-level JSON value that starts with '{' in text, in order."""
    dec, out, i = json.JSONDecoder(), [], 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        out.append(obj)
        i = end
    return out


def last_object_with(text: str, keys: tuple[str, ...]) -> dict | None:
    hits = [o for o in json_objects(text) if isinstance(o, dict) and all(k in o for k in keys)]
    return hits[-1] if hits else None


def norm_country(answer) -> str | None:
    if not isinstance(answer, str):
        return None
    a = answer.strip().lower().replace(".", "")
    by_label = {v.lower(): k for k, v in COUNTRY_LABELS.items()}
    by_code = {k.lower(): k for k in COUNTRY_LABELS}
    return by_label.get(a) or by_code.get(a) or _COUNTRY_ALIASES.get(a)


def _int_in(x, lo: int, hi: int) -> int | None:
    try:
        v = int(float(x))
    except (TypeError, ValueError):
        return None
    return v if lo <= v <= hi else None


E1_KEYS = ("country", "start_year", "start_month", "factor_choice")


def parse_e1(text: str, item: Item) -> dict | None:
    """Normalised E1 answer, or None when no JSON object with the four keys is found."""
    obj = last_object_with(text, E1_KEYS)
    if obj is None:
        return None
    choice = obj.get("factor_choice")
    choice = choice.strip().split(":")[0].strip() if isinstance(choice, str) else None
    try:
        conf = float(obj.get("confidence"))
        conf = conf if 0 <= conf <= 1 else None
    except (TypeError, ValueError):
        conf = None
    return {"country": norm_country(obj.get("country")),
            "start_year": _int_in(obj.get("start_year"), 1900, 2030),
            "start_month": _int_in(obj.get("start_month"), 1, 12),
            "factor_choice": choice if choice in item.choices else None,
            "confidence": conf}


# ---------------------------------------------------------------- E2 prompts and parsing

SYSTEM_E2 = ("You are an expert in empirical asset pricing with a detailed memory of public "
             "factor data. Answer from memory only. Reply with one JSON object only, no prose "
             "outside the JSON.")

E2_SERIES = {
    "us_mkt": "the US market excess return Mkt-RF (file 'Fama/French 3 Factors')",
    "us_smb": "the US size factor SMB (file 'Fama/French 3 Factors')",
    "us_hml": "the US value factor HML (file 'Fama/French 3 Factors')",
    "us_mom": "the US momentum factor Mom (file 'Momentum Factor (Mom)')",
    "eu_mkt": "the European market excess return Mkt-RF (file 'Fama/French European 3 Factors')",
    "eu_hml": "the European value factor HML (file 'Fama/French European 3 Factors')",
    "eu_wml": ("the European momentum factor WML (file 'European Momentum Factor (Mom)', "
               "column Mom)"),
}
E2_YEARS = tuple(range(1995, 2010))


def e2_prompt(series: str, year: int) -> str:
    return (f"Write down, from memory, the 12 monthly values of {E2_SERIES[series]} for calendar "
            f"year {year}, January to December. Use percent per month, as published in the monthly "
            "file of Kenneth French's data library. If you are not sure of a value, give your best "
            "estimate; do not leave any month empty.\n\n"
            f'Reply with JSON only: {{"series": "{series}", "year": {year}, '
            '"values": [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12]}')


def parse_e2(text: str) -> list[float] | None:
    """Twelve finite monthly values in percent, or None."""
    obj = last_object_with(text, ("values",))
    vals = obj.get("values") if obj else None
    if not isinstance(vals, list) or len(vals) != 12:
        return None
    try:
        out = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(v) and abs(v) < 100 for v in out) else None


# ---------------------------------------------------------------- E2/E3 offset search

def window_abs_corr(cands: np.ndarray, targets: np.ndarray, min_obs: int) -> np.ndarray:
    """|corr| of each candidate with each target over every window of the target calendar.

    cands (n, c) without missing values; targets (T, m), NaN allowed. Returns (T-n+1, c, m), NaN
    where a window has fewer than min_obs observations or no variation.
    """
    n = cands.shape[0]
    w = sliding_window_view(targets, n, axis=0).transpose(0, 2, 1)  # (O, n, m)
    v = (~np.isnan(w)).astype(float)
    y = np.where(v > 0, w, 0.0)
    x = cands.astype(float)
    cnt = v.sum(1)[:, None, :]
    sx = np.einsum("onm,nc->ocm", v, x)
    sxx = np.einsum("onm,nc->ocm", v, x * x)
    sy = y.sum(1)[:, None, :]
    syy = (y * y).sum(1)[:, None, :]
    sxy = np.einsum("onm,nc->ocm", y, x)
    vx, vy = cnt * sxx - sx * sx, cnt * syy - sy * sy
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (cnt * sxy - sx * sy) / np.sqrt(vx * vy)
    bad = (cnt < min_obs) | (vx <= 1e-12) | (vy <= 1e-12)
    return np.where(bad, np.nan, np.abs(r))


@dataclass(frozen=True)
class Located:
    offset: int
    cand: int
    target: int
    score: float
    feasible: tuple[int, ...]


def locate(cands: np.ndarray, targets: np.ndarray, min_obs: int,
           agg: Literal["max", "mean"] = "max") -> Located | None:
    """The offset with the highest score: the best |corr| over all candidate-target pairs
    (agg="max"), or the mean over candidates of each candidate's best |corr| (agg="mean")."""
    r = window_abs_corr(cands, targets, min_obs)
    best = np.where(np.isnan(r), -1.0, r).max(axis=2)  # (O, c), -1 where no target is valid
    ok = (best > -1).any(axis=1)
    if not ok.any():
        return None
    if agg == "max":
        per_offset = best.max(axis=1)
    else:
        per_offset = np.where(best > -1, best, 0).sum(axis=1) / np.maximum((best > -1).sum(axis=1), 1)
    o = int(np.argmax(np.where(ok, per_offset, -1)))
    c, m = np.unravel_index(int(np.nanargmax(r[o])), r[o].shape)
    return Located(o, int(c), int(m), float(r[o, c, m]), tuple(int(i) for i in np.flatnonzero(ok)))


def best_targets(cands: np.ndarray, targets: np.ndarray, offset: int, min_obs: int) -> np.ndarray:
    """Index of the best-matching target for each candidate at a given offset (-1 if none)."""
    seg = targets[offset:offset + cands.shape[0]]
    r = window_abs_corr(cands, seg, min_obs)[0]
    return np.array([int(np.nanargmax(row)) if not np.isnan(row).all() else -1 for row in r])


def pc1(values: np.ndarray) -> np.ndarray:
    """Scores of the first principal component of the covariance matrix, shape (n,)."""
    x = values - values.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, 0] * s[0]


def block_orders(n_blocks: int = WINDOW // BLOCK) -> list[tuple[int, ...]]:
    """Every block order D2 can show: all permutations except the identity."""
    identity = tuple(range(n_blocks))
    return [p for p in itertools.permutations(range(n_blocks)) if p != identity]


def unshuffle(shown: np.ndarray, order: Sequence[int]) -> np.ndarray:
    """Rows put back in calendar order, assuming displayed block i is original block order[i]."""
    blocks = shown.reshape(len(order), -1, *shown.shape[1:])
    out = np.empty_like(blocks)
    out[list(order)] = blocks
    return out.reshape(shown.shape)


@dataclass(frozen=True)
class Reassembled:
    order: tuple[int, ...]
    loc: Located


def locate_reassembled(cands: np.ndarray, targets: np.ndarray, min_obs: int) -> Reassembled | None:
    """D2 attack by an attacker who knows the mask: the offset search of `locate` repeated for
    every block order D2 can show, keeping the order and offset with the highest |corr|."""
    best = None
    for order in block_orders():
        loc = locate(unshuffle(cands, order), targets, min_obs)
        if loc is not None and (best is None or loc.score > best.loc.score):
            best = Reassembled(order, loc)
    return best


def winsorise(x: np.ndarray, lo: float = 0.1, hi: float = 0.9) -> np.ndarray:
    """Each column clipped at its lo and hi quantiles; missing values stay missing."""
    q_lo, q_hi = np.nanquantile(x, [lo, hi], axis=0)
    return np.clip(x, q_lo, q_hi)


def drop_extremes(targets: np.ndarray, ref: int, n: int = BLOCK) -> np.ndarray:
    """Targets with the n months of largest |targets[:, ref]| set to missing in every column."""
    out = targets.astype(float)
    out[np.argsort(-np.abs(np.nan_to_num(targets[:, ref])))[:n]] = np.nan
    return out


def remove_pcs(values: np.ndarray, k: int) -> np.ndarray:
    """Panel with its first k principal components (covariance matrix) projected out; column
    means kept; rounded to 2 decimals like the other masks."""
    mu = values.mean(axis=0)
    x = values - mu
    v = np.linalg.svd(x, full_matrices=False)[2][:k].T
    return np.round(x - x @ v @ v.T + mu, 2)


def location_score(guess: int, truth: int, feasible: tuple[int, ...], tol: int = 12) -> dict:
    """Exact and within-tol hits, with the chance rates of a uniform guess over feasible offsets."""
    f = np.asarray(feasible)
    return {"exact": int(guess == truth), "within": int(abs(guess - truth) <= tol),
            "chance_exact": float((f == truth).mean()),
            "chance_within": float((np.abs(f - truth) <= tol).mean()),
            "abs_err": abs(guess - truth)}


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = SEED) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def poisson_binomial_p(hits: int, probs: np.ndarray, n_sim: int = 100_000,
                       seed: int = SEED) -> float:
    """P(number of successes >= hits) for independent Bernoulli(probs), by simulation."""
    probs = np.asarray(probs, float)
    if len(probs) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    sims = (rng.random((n_sim, len(probs))) < probs).sum(axis=1)
    return float((sims >= hits).mean())


def permutation_accuracy(answers: list, truths: list, n_perm: int = 10_000,
                         seed: int = SEED, groups: list | None = None) -> tuple[float, float]:
    """Mean accuracy and P(acc >= observed) when answers are shuffled across items
    (within groups, if given)."""
    a, t = np.asarray(answers, object), np.asarray(truths, object)
    g = np.zeros(len(a), int) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    members = [np.flatnonzero(g == k) for k in np.unique(g)]
    obs = float((a == t).mean())
    rng = np.random.default_rng(seed)
    accs = np.empty(n_perm)
    for i in range(n_perm):
        idx = np.arange(len(a))
        for m in members:
            idx[m] = m[rng.permutation(len(m))]
        accs[i] = (a[idx] == t).mean()
    return float(accs.mean()), float((accs >= obs - 1e-12).mean())


def rate(hits, chance=None) -> dict:
    """Hit rate with a Wilson interval and, if given, the mean chance rate and its p-value."""
    h = np.asarray(hits, int)
    k, n = int(h.sum()), len(h)
    lo, hi = wilson(k, n)
    out = {"k": k, "n": n, "rate": k / n if n else float("nan"), "lo": lo, "hi": hi}
    if chance is not None:
        c = np.asarray(chance, float)
        out["chance"] = float(c.mean()) if n else float("nan")
        out["p_vs_chance"] = poisson_binomial_p(k, c)
    return out


def famous_option_rate(choices: tuple[str, ...] | list[str], truth: str) -> float:
    """Expected hit rate of a guesser who ignores the data and picks a key factor when one is
    among the options (uniformly among them), and guesses uniformly otherwise."""
    keys = [c for c in choices if c in KEY_FACTORS]
    if not keys:
        return 1 / len(choices)
    return 1 / len(keys) if truth in keys else 0.0


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """A random permutation of range(n) that moves every element."""
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all():
            return p


def year_shuffled(targets: np.ndarray, seed: int) -> np.ndarray:
    """Placebo targets: every calendar year moved to another position, whole years kept."""
    rng = np.random.default_rng(seed)
    years = targets.reshape(-1, 12, targets.shape[1])
    return years[derangement(len(years), rng)].reshape(targets.shape)


def blocks_in_place(order: list[int]) -> int:
    """Number of D2 blocks shown at their original position."""
    return int(sum(i == b for i, b in enumerate(order)))


# ---------------------------------------------------------------- date baselines (E1)

def start_positions(market: str) -> pd.PeriodIndex:
    lo, hi = (month(x) for x in OPEN[market])
    return pd.period_range(lo, hi - (WINDOW - 1), freq="M")


def midpoint_year(market: str) -> int:
    s = start_positions(market)
    return int(s[(len(s) - 1) // 2].year)


def year_chance(market: str, year: int | None) -> float:
    """Probability that a uniformly drawn feasible start falls in `year`."""
    if year is None:
        return 0.0
    return float((start_positions(market).year == year).mean())


# ---------------------------------------------------------------- utility of masked data

def sharpe(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=0) / x.std(axis=0, ddof=1) * math.sqrt(12)


def ac1(x: np.ndarray) -> np.ndarray:
    d = x - x.mean(axis=0)
    return (d[1:] * d[:-1]).sum(axis=0) / (d * d).sum(axis=0)


def max_sharpe(x: np.ndarray) -> float:
    mu, cov = x.mean(axis=0), np.atleast_2d(np.cov(x, rowvar=False))
    return float(math.sqrt(12 * mu @ np.linalg.solve(cov, mu)))


def tsmom_corr(x: np.ndarray, lookback: int = 12) -> np.ndarray:
    """Correlation of each column's trailing 12-month return with its next-month return."""
    trail = sliding_window_view(x, lookback, axis=0)[:-1].sum(axis=-1)
    nxt = x[lookback:]
    a, b = trail - trail.mean(axis=0), nxt - nxt.mean(axis=0)
    return (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))


def utility(orig: np.ndarray, masked: np.ndarray) -> dict:
    """How much research-relevant information a mask keeps, column by column."""
    s0, s1 = sharpe(orig), sharpe(masked)
    out = {"sr_abs_change": float(np.mean(np.abs(np.abs(s1) - np.abs(s0)))),
           "sr_sign_kept": float(np.mean(np.sign(s1) == np.sign(s0))),
           "ac1_abs_change": float(np.mean(np.abs(ac1(masked) - ac1(orig)))),
           "ac1_orig_abs": float(np.mean(np.abs(ac1(orig)))),
           "tsmom_abs_change": float(np.mean(np.abs(tsmom_corr(masked) - tsmom_corr(orig)))),
           "tsmom_orig_abs": float(np.mean(np.abs(tsmom_corr(orig)))),
           "max_sr_orig": max_sharpe(orig), "max_sr_masked": max_sharpe(masked)}
    if orig.shape[1] > 1:
        c0, c1 = np.corrcoef(orig, rowvar=False), np.corrcoef(masked, rowvar=False)
        out["corr_dist"] = float(np.linalg.norm(c1 - c0) / np.linalg.norm(c0))
        out["abs_corr_dist"] = float(np.linalg.norm(np.abs(c1) - np.abs(c0)) / np.linalg.norm(c0))
    return out


def prompt_sha(system: str, prompt: str) -> str:
    return hashlib.sha256(f"{system}\n\n{prompt}".encode("utf-8")).hexdigest()
