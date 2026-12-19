"""Performance statistics and multiple-testing corrections."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kurtosis, norm, skew

EULER = 0.5772156649
MIN_OBS = 24
CLUSTER_CUT = 0.5  # correlation distance sqrt((1 - rho) / 2) = 0.5 at rho = 0.5


def sharpe(x: pd.Series) -> float:
    """Monthly Sharpe ratio (mean / std); NaN if fewer than MIN_OBS observations."""
    x = pd.Series(x).dropna()
    if len(x) < MIN_OBS or x.std() == 0:
        return float("nan")
    return float(x.mean() / x.std())


def annualised(sr_monthly: float) -> float:
    return sr_monthly * np.sqrt(12)


def t_stat(x: pd.Series) -> float:
    x = pd.Series(x).dropna()
    return sharpe(x) * np.sqrt(len(x)) if len(x) >= MIN_OBS else float("nan")


def max_drawdown(x: pd.Series) -> float:
    wealth = (1 + pd.Series(x).fillna(0)).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def effective_trials(trial_returns: pd.DataFrame) -> float:
    """Participation ratio of the eigenvalues of the trial correlation matrix.

    Pairwise correlations over months where both trials have data (at least MIN_OBS).
    Returns NaN with fewer than 2 usable trials.
    """
    usable = trial_returns.loc[:, trial_returns.count() >= MIN_OBS]
    if usable.shape[1] < 2:
        return float("nan")
    corr = np.nan_to_num(usable.corr(min_periods=MIN_OBS).values)
    lam = np.clip(np.linalg.eigvalsh(corr), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def cluster_representatives(trial_returns: pd.DataFrame, cut: float = CLUSTER_CUT) -> list:
    """One representative trial (the medoid) per cluster of correlated trials.

    Average-linkage hierarchical clustering on the correlation distance sqrt((1 - rho) / 2), cut at
    `cut` (in the spirit of Lopez de Prado and Lewis, 2019). Correlations as in effective_trials:
    pairs with fewer than MIN_OBS common months count as uncorrelated.
    """
    usable = trial_returns.loc[:, trial_returns.count() >= MIN_OBS]
    cols = list(usable.columns)
    if len(cols) < 2:
        return cols
    corr = np.nan_to_num(usable.corr(min_periods=MIN_OBS).values)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    labels = fcluster(linkage(squareform(dist, checks=False), "average"), t=cut, criterion="distance")
    reps = []
    for label in dict.fromkeys(labels):
        members = np.flatnonzero(labels == label)
        reps.append(cols[members[np.argmin(dist[np.ix_(members, members)].sum(axis=1))]])
    return reps


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial share k/n (95% by default)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def expected_max_sr(n_trials: float, var_sr: float) -> float:
    """Expected maximum Sharpe ratio under the null (Bailey and Lopez de Prado, 2014)."""
    if n_trials <= 1:
        return 0.0
    sr0 = np.sqrt(var_sr) * ((1 - EULER) * norm.ppf(1 - 1 / n_trials)
                             + EULER * norm.ppf(1 - 1 / (n_trials * np.e)))
    return float(max(sr0, 0.0))  # floor: a clustered search is never easier than one trial


def deflated_sharpe(x: pd.Series, n_trials: float, var_sr: float) -> float:
    """Deflated Sharpe ratio (probability that the true SR exceeds the expected max under null)."""
    x = pd.Series(x).dropna()
    sr = sharpe(x)
    if np.isnan(sr):
        return float("nan")
    sr0 = expected_max_sr(n_trials, var_sr)
    denom = np.sqrt(max(1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) / 4 * sr ** 2, 1e-12))
    return float(norm.cdf((sr - sr0) * np.sqrt(len(x) - 1) / denom))


def net_of_costs(r: pd.Series, turn: pd.Series, cost_per_unit: float) -> pd.Series:
    """Subtract proportional costs on between-factor turnover."""
    return r - cost_per_unit * turn.reindex(r.index).fillna(0.0)
