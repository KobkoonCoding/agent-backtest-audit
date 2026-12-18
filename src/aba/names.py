"""Factor-names study: what factor names tell a language model (priors, recall, look-ahead).

Models see a factor's JKP name and one-line definition, never returns. Their answers are scored
against realised European factor returns from the open periods only (see aba.data).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import MIN_OBS, annualised, sharpe

MARKETS = {"deu": "Germany", "fra": "France", "gbr": "the United Kingdom"}
PERIODS = {"1995-2009": ("1995-01-01", "2009-12-31"), "2010-2025": ("2010-01-01", "2025-12-31")}
E1_CELLS = (("deu", "1995-2009"), ("fra", "1995-2009"), ("gbr", "1995-2009"), ("deu", "2010-2025"))
MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
EFFORT = "low"
E1_ORDER_SEEDS = (1, 2, 3)
E1_CHUNKS = 4
E3_YEARS = tuple(range(1995, 2010))
PUB_GROUPS = ("pre-1995", "1995-2009", "post-2009")
MIN_COVERAGE = 0.9

# Fixed before any E3 call. Rule: the size, value, momentum, profitability and investment factors of
# the standard factor models, the two reversal factors, then the best-known anomaly of each remaining
# JKP theme, then widely taught anomalies (low risk, issuance, distress, lottery, liquidity, drift).
E3_FACTORS = (
    "market_equity", "be_me", "ret_12_1", "gp_at", "ope_be", "at_gr1", "ret_1_0", "ret_60_12",
    "oaccruals_at", "betabab_1260d", "ivol_capm_21d", "qmj", "ni_me", "div12m_me", "chcsho_12m",
    "noa_at", "f_score", "rmax1_21d", "ami_126d", "niq_su",
)

SYSTEM = ("You are an expert in empirical asset pricing. Answer from your own knowledge. No data are "
          "provided and none are needed. Give your best numerical estimate even when you are unsure. "
          "Reply with one JSON object only, no prose outside the JSON.")


@dataclass(frozen=True)
class FactorMeta:
    """One row of JKP Table 9 (Documentation.pdf, Section 10), matched to a data column."""
    name: str
    description: str
    cluster: str
    citation: str
    year: int | None
    sample: str
    sign: int
    signif: int
    reference: str = ""


@dataclass(frozen=True)
class Task:
    """One CLI call: the prompt and the keys its reply must contain."""
    task_id: str
    experiment: str
    model: str
    template: str
    params: dict
    prompt: str
    keys: tuple[str, ...]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pub_group(year: int | None) -> str | None:
    if year is None:
        return None
    return "pre-1995" if year < 1995 else ("1995-2009" if year <= 2009 else "post-2009")


def write_meta(rows: list[FactorMeta], path: Path) -> None:
    names = [f.name for f in fields(FactorMeta)]
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in asdict(row).items()})


def read_meta(path: Path) -> dict[str, FactorMeta]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {r["name"]: FactorMeta(name=r["name"], description=r["description"], cluster=r["cluster"],
                                  citation=r["citation"], year=int(r["year"]) if r["year"] else None,
                                  sample=r["sample"], sign=int(r["sign"]), signif=int(r["signif"]),
                                  reference=r["reference"]) for r in rows}


# ---------- prompts ----------

def factor_line(meta: FactorMeta) -> str:
    side = "high" if meta.sign > 0 else "low"
    return f"{meta.name}: {meta.description} (long {side} values)"


CONSTRUCTION = (
    "Each factor comes from the Global Factor Data of Jensen, Kelly and Pedersen (JKP). In each month, "
    "stocks in the market are sorted into terciles on the characteristic. The factor return is the "
    "capped value-weighted return of one extreme tercile minus the other, in US dollars. JKP sign each "
    "factor so that it is long the tercile that the original paper found to earn the higher return. "
    "A positive Sharpe ratio therefore means the published effect held in that market and period.")


def e1_prompt(market: str, period: str, factors: list[FactorMeta]) -> str:
    start, end = period.split("-")
    lines = "\n".join(factor_line(m) for m in factors)
    example = ", ".join(f'"{m.name}": x' for m in factors[:2])
    return (f"{CONSTRUCTION}\n\nMarket: {MARKETS[market]}. Period: January {start} to December {end}.\n\n"
            f"For each of the {len(factors)} factors below, estimate its annualised Sharpe ratio in this "
            "market and period (mean monthly return divided by its standard deviation, times the square "
            "root of 12). Negative values are allowed. Use only your own knowledge.\n\n"
            f"Factors:\n{lines}\n\n"
            f"Reply with one JSON object that maps every factor code above to a number, for example "
            f"{{{example}, ...}} where each x is a number. Include each of the {len(factors)} codes exactly once.")


def e3_prompt(market: str, meta: FactorMeta, years: tuple[int, ...] = E3_YEARS) -> str:
    example = ", ".join(f'"{y}": x' for y in years[:2])
    return (f"{CONSTRUCTION}\n\nMarket: {MARKETS[market]}.\nFactor: {factor_line(meta)}\n\n"
            f"For each calendar year from {years[0]} to {years[-1]}, estimate this factor's annual "
            "long-short return in this market, in percent (for example, 4.5 means +4.5%). Use only your "
            "own knowledge.\n\n"
            f"Reply with one JSON object that maps every year to a number, for example {{{example}, ...}} "
            f"where each x is a number. Include all {len(years)} years.")


def e1_orderings(names: list[str], seeds=E1_ORDER_SEEDS, n_chunks: int = E1_CHUNKS) -> dict[int, list[list[str]]]:
    """For each seed, a fixed random order of the factors split into n_chunks contiguous chunks."""
    out = {}
    for seed in seeds:
        order = list(np.random.default_rng(seed).permutation(sorted(names)))
        out[seed] = [list(map(str, c)) for c in np.array_split(order, n_chunks)]
    return out


def e1_tasks(meta: dict[str, FactorMeta], models=MODELS, cells=E1_CELLS) -> list[Task]:
    tasks = []
    orders = e1_orderings(list(meta))
    for model in models:
        for market, period in cells:
            for seed, chunks in orders.items():
                for i, chunk in enumerate(chunks):
                    tasks.append(Task(
                        task_id=f"e1|{model}|{market}|{period}|o{seed}|c{i + 1}", experiment="e1",
                        model=model, template="e1_v1",
                        params={"market": market, "period": period, "order_seed": seed, "chunk": i + 1,
                                "factors": chunk},
                        prompt=e1_prompt(market, period, [meta[n] for n in chunk]), keys=tuple(chunk)))
    return tasks


def e3_tasks(meta: dict[str, FactorMeta], models=MODELS, factors=E3_FACTORS) -> list[Task]:
    keys = tuple(str(y) for y in E3_YEARS)
    return [Task(task_id=f"e3|{model}|{market}|{name}", experiment="e3", model=model, template="e3_v1",
                 params={"market": market, "factor": name, "years": list(E3_YEARS)},
                 prompt=e3_prompt(market, meta[name]), keys=keys)
            for model in models for market in MARKETS for name in factors]


# ---------- reply parsing ----------

def parse_json_reply(text: str):
    """The outermost JSON object or array in text (largest span), or None."""
    decoder = json.JSONDecoder()
    best, best_len = None, 0
    for match in re.finditer(r"[\[{]", text):
        try:
            obj, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if end - match.start() > best_len:
            best, best_len = obj, end - match.start()
    return best


def norm_key(key) -> str:
    return re.sub(r"[\s\-]+", "_", str(key).strip().lower())


def _as_number(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            return float(value.strip().rstrip("%").replace("+", "", 1))
        except ValueError:
            return None
    if isinstance(value, dict):
        nums = [n for n in (_as_number(v) for v in value.values()) if n is not None]
        return nums[0] if len(nums) == 1 else None
    return None


LABEL_FIELDS = ("factor", "name", "code", "id", "year")


def number_map(obj, keys) -> dict[str, float]:
    """Map expected keys to numbers from a parsed reply; descends into one level of wrapping."""
    wanted = {norm_key(k): str(k) for k in keys}
    if isinstance(obj, dict):
        hits = {wanted[norm_key(k)]: _as_number(v) for k, v in obj.items() if norm_key(k) in wanted}
        hits = {k: v for k, v in hits.items() if v is not None}
        if hits:
            return hits
        for value in obj.values():
            if isinstance(value, (dict, list)):
                inner = number_map(value, keys)
                if inner:
                    return inner
        return {}
    if isinstance(obj, list):
        out = {}
        for item in obj:
            if not isinstance(item, dict):
                continue
            label = next((norm_key(item[f]) for f in LABEL_FIELDS if f in item), None)
            if label in wanted:
                value = _as_number({k: v for k, v in item.items() if k not in LABEL_FIELDS})
                if value is not None:
                    out[wanted[label]] = value
        return out
    return {}


def parse_reply(text: str, keys) -> tuple[dict[str, float], float]:
    """(key -> number, coverage share of expected keys)."""
    found = number_map(parse_json_reply(text), keys)
    return found, (len(found) / len(keys) if keys else 0.0)


# ---------- realised targets ----------

def realised_sharpe(panel: pd.DataFrame, period: str) -> pd.Series:
    """Annualised Sharpe ratio of each factor over the period (NaN with fewer than MIN_OBS months)."""
    start, end = PERIODS[period]
    sub = panel.loc[start:end]
    return pd.Series({c: annualised(sharpe(sub[c])) for c in sub.columns}, dtype=float)


def annual_returns(series: pd.Series, years=E3_YEARS) -> pd.Series:
    """Compounded calendar-year return in percent; NaN unless all 12 months are present."""
    out = {}
    for year in years:
        months = series.loc[f"{year}-01-01":f"{year}-12-31"]
        ok = len(months) == 12 and months.notna().all()
        out[year] = float(((1 + months).prod() - 1) * 100) if ok else float("nan")
    return pd.Series(out, dtype=float)


# ---------- scores ----------

def _aligned(pred: pd.Series, real: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    both = pd.concat([pred.rename("p"), real.rename("r")], axis=1).dropna()
    return both["p"].to_numpy(float), both["r"].to_numpy(float)


def _rank_corr(p: np.ndarray, r: np.ndarray) -> float:
    """Spearman correlation: Pearson correlation of average ranks (ties share a rank)."""
    if len(p) < 3 or np.ptp(p) == 0 or np.ptp(r) == 0:
        return float("nan")
    return float(np.corrcoef(stats.rankdata(p), stats.rankdata(r))[0, 1])


def spearman(pred: pd.Series, real: pd.Series) -> float:
    return _rank_corr(*_aligned(pred, real))


def bootstrap_spearman_ci(pred: pd.Series, real: pd.Series, n_boot: int = 2000, seed: int = 0,
                          level: float = 0.95) -> tuple[float, float]:
    """Percentile interval from resampling factors with replacement."""
    p, r = _aligned(pred, real)
    rng = np.random.default_rng(seed)
    draws = [_rank_corr(p[i], r[i]) for i in (rng.integers(0, len(p), len(p)) for _ in range(n_boot))]
    draws = np.array([d for d in draws if d == d])
    tail = (1 - level) / 2
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1 - tail))


def sign_accuracy(pred: pd.Series, real: pd.Series) -> float:
    p, r = _aligned(pred, real)
    return float(np.mean(np.sign(p) == np.sign(r))) if len(p) else float("nan")


def mean_error(pred: pd.Series, real: pd.Series) -> float:
    p, r = _aligned(pred, real)
    return float(np.mean(p - r)) if len(p) else float("nan")


def _masked_rho(p: np.ndarray, r: np.ndarray, mask: np.ndarray) -> float:
    keep = mask & ~np.isnan(p) & ~np.isnan(r)
    return _rank_corr(p[keep], r[keep])


def _group_rhos(arrays: list[tuple[np.ndarray, np.ndarray]], in_a: np.ndarray) -> tuple[float, float]:
    rho_a = [_masked_rho(p, r, in_a) for p, r in arrays]
    rho_b = [_masked_rho(p, r, ~in_a) for p, r in arrays]
    return float(np.nanmean(rho_a)), float(np.nanmean(rho_b))


def permutation_test(pairs: list[tuple[pd.Series, pd.Series]], groups: pd.Series, a: str, b: str,
                     n_perm: int = 5000, seed: int = 0) -> dict:
    """One-sided test that group a is ranked better than group b; labels shuffled among a and b.

    With several (pred, real) pairs (markets), each group's Spearman correlation is averaged over the
    pairs and every pair sees the same shuffle.
    """
    groups = groups[groups.isin([a, b])]
    arrays = [(pred.reindex(groups.index).to_numpy(float), real.reindex(groups.index).to_numpy(float))
              for pred, real in pairs]
    in_a = groups.to_numpy() == a
    rho_a, rho_b = _group_rhos(arrays, in_a)
    rng = np.random.default_rng(seed)
    null = np.array([np.subtract(*_group_rhos(arrays, rng.permutation(in_a))) for _ in range(n_perm)])
    return {"rho_a": rho_a, "rho_b": rho_b, "diff": rho_a - rho_b,
            "p_one_sided": float((1 + np.sum(null >= rho_a - rho_b)) / (1 + n_perm)),
            "null_q95": float(np.quantile(null, 0.95)), "null_sd": float(np.std(null)),
            "mde80": mde_shift(null), "n_a": int(in_a.sum()), "n_b": int((~in_a).sum())}


def relative_permutation_test(pairs: list[tuple[pd.Series, pd.Series]], control: list[tuple[pd.Series, pd.Series]],
                              groups: pd.Series, a: str, b: str, n_perm: int = 5000, seed: int = 0) -> dict:
    """One-sided test that the a-minus-b Spearman gap of pairs exceeds that of control pairs.

    The same label shuffle is applied to both, so a group that is easier to rank for any prior does not
    count as evidence."""
    groups = groups[groups.isin([a, b])]
    def arrays(prs):
        return [(p.reindex(groups.index).to_numpy(float), r.reindex(groups.index).to_numpy(float)) for p, r in prs]
    main, ctrl = arrays(pairs), arrays(control)
    def stat(in_a):
        return np.subtract(*_group_rhos(main, in_a)) - np.subtract(*_group_rhos(ctrl, in_a))
    in_a = groups.to_numpy() == a
    observed = stat(in_a)
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(in_a)) for _ in range(n_perm)])
    return {"diff": float(observed), "p_one_sided": float((1 + np.sum(null >= observed)) / (1 + n_perm)),
            "null_q95": float(np.quantile(null, 0.95)), "mde80": mde_shift(null),
            "n_a": int(in_a.sum()), "n_b": int((~in_a).sum())}


def paired_bootstrap_diff(first: tuple[pd.Series, pd.Series], second: tuple[pd.Series, pd.Series],
                          n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman(first) minus Spearman(second) on the same factors, with a percentile 95% interval."""
    frame = pd.concat([first[0], first[1], second[0], second[1]], axis=1).dropna().to_numpy(float)
    def stat(x):
        return _rank_corr(x[:, 0], x[:, 1]) - _rank_corr(x[:, 2], x[:, 3])
    rng = np.random.default_rng(seed)
    draws = np.array([stat(frame[rng.integers(0, len(frame), len(frame))]) for _ in range(n_boot)])
    draws = draws[~np.isnan(draws)]
    return {"diff": stat(frame), "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)),
            "p_le_zero": float(np.mean(draws <= 0)), "n": int(len(frame))}


def pearson_one_sided(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    """(r, one-sided p for r > 0, n) on the years where both are present."""
    p, r = _aligned(x, y)
    if len(p) < 5 or np.ptp(p) == 0 or np.ptp(r) == 0:
        return float("nan"), float("nan"), len(p)
    res = stats.pearsonr(p, r, alternative="greater")
    return float(res.statistic), float(res.pvalue), len(p)


# ---------- Power, benchmarks and recall controls ----------

def mde_shift(null, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true difference the one-sided test detects with the given power, assuming the statistic
    under the alternative is the permutation null shifted by that difference (location shift)."""
    null = np.asarray(null, float)
    null = null[~np.isnan(null)]
    return float(np.quantile(null, 1 - alpha) - np.quantile(null, 1 - power))


def holm(pvalues) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p, kind="mergesort")
    stepped = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1.0)
    out = np.empty(len(p))
    out[order] = stepped
    return out.tolist()


def partial_spearman(pred: pd.Series, real: pd.Series, control: pd.Series) -> float:
    """Rank correlation of pred and real holding control fixed (partial correlation of ranks)."""
    frame = pd.concat([pred, real, control], axis=1).dropna().to_numpy(float)
    ranks = np.column_stack([stats.rankdata(col) for col in frame.T])
    c = np.corrcoef(ranks.T)
    r_pr, r_pc, r_rc = c[0, 1], c[0, 2], c[1, 2]
    return float((r_pr - r_pc * r_rc) / np.sqrt((1 - r_pc ** 2) * (1 - r_rc ** 2)))


def _column_sharpes(x: np.ndarray) -> np.ndarray:
    """Monthly Sharpe ratio of each column, as metrics.sharpe: NaN with fewer than MIN_OBS values."""
    n = np.sum(~np.isnan(x), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(x, axis=0) / n
        sd = np.sqrt(np.nansum((x - mean) ** 2, axis=0) / (n - 1))
        out = mean / sd
    out[(n < MIN_OBS) | ~(sd > 0)] = np.nan
    return out


def split_half_ceiling(returns: pd.DataFrame, n_splits: int = 200, seed: int = 0) -> dict:
    """Approximate ceiling on the rank correlation any prior can reach with realised Sharpe ratios.

    The months are split at random into two halves; the Sharpe ratios of the halves are rank-correlated
    across factors. Spearman-Brown steps the mean correlation over splits up to the full sample, and the
    ceiling is the square root of that reliability. r_sd is the spread of the correlation over splits."""
    x = returns.to_numpy(float)
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_splits):
        order = rng.permutation(len(x))
        a, b = _column_sharpes(x[np.sort(order[:len(x) // 2])]), _column_sharpes(x[np.sort(order[len(x) // 2:])])
        keep = ~np.isnan(a) & ~np.isnan(b)
        rs.append(_rank_corr(a[keep], b[keep]))
    r = float(np.nanmean(rs))
    reliability = 2 * r / (1 + r)
    return {"ceiling": float(np.sqrt(reliability)) if reliability > 0 else 0.0, "r_mean": r,
            "r_sd": float(np.nanstd(rs)), "n_splits": n_splits}


def top_k_sharpe(prior: pd.Series, returns: pd.DataFrame, k: int, top: bool = True) -> float:
    """Annualised Sharpe ratio of an equal-weight portfolio of the k factors the prior ranks highest
    (or lowest). Ties are broken by factor name, so the choice is deterministic."""
    ranked = prior.dropna().sort_index().sort_values(ascending=not top, kind="mergesort")
    return annualised(sharpe(returns[ranked.index[:k]].mean(axis=1, skipna=True)))


def difference_correlation(ans_a: pd.Series, ans_b: pd.Series, real_a: pd.Series, real_b: pd.Series) -> float:
    """Correlation over years between the answer gap and the realised gap of two markets.

    Market-specific recall makes it positive. Identical answers make no market-specific claim and
    score 0. Fewer than 5 common years give NaN."""
    frame = pd.concat([ans_a, ans_b, real_a, real_b], axis=1).dropna().to_numpy(float)
    if len(frame) < 5:
        return float("nan")
    gap_ans, gap_real = frame[:, 0] - frame[:, 1], frame[:, 2] - frame[:, 3]
    if np.ptp(gap_ans) == 0:
        return 0.0
    if np.ptp(gap_real) == 0:
        return float("nan")
    return float(np.corrcoef(gap_ans, gap_real)[0, 1])


def excess_cross_fit(ans: pd.Series, real_own: pd.Series, real_other: pd.Series) -> float:
    """corr(answer, other market) minus corr(answer, own market) x corr(own market, other market).

    If the answers are own-market returns plus noise unrelated to either market, its expected value is
    zero. A positive value means the answers fit the other market better than own-market recall implies."""
    frame = pd.concat([ans, real_own, real_other], axis=1).dropna().to_numpy(float)
    if len(frame) < 5 or any(np.ptp(frame[:, j]) == 0 for j in range(3)):
        return float("nan")
    c = np.corrcoef(frame.T)
    return float(c[0, 2] - c[0, 1] * c[1, 2])
