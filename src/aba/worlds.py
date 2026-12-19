"""Test worlds with known ground truth.

Sign-flip world: every factor return in a month is multiplied by one common random sign.
This keeps volatility and cross-factor co-movement and removes every true mean.

Planted world: a sign-flip world in which one factor gets a constant monthly drift, so that factor,
and only that factor, has a known true edge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PLANT_STREAM = 1  # separates the planted-factor draw from the sign draw of the same seed


def sign_flip(panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=len(panel))
    return panel.mul(signs, axis=0)


@dataclass(frozen=True)
class PlantedWorld:
    panel: pd.DataFrame
    factor: str
    drift: float          # added to every monthly return of `factor`


def plant(world: pd.DataFrame, seed: int, target_sr: float) -> PlantedWorld:
    """Give one random factor of `world` an expected annualised Sharpe ratio of target_sr.

    `world` should be a sign-flip world, where every factor's expected mean is zero. The factor is
    drawn among those with no missing month. The drift is target_sr / sqrt(12) times the factor's
    standard deviation in `world`, which a constant does not change.
    """
    eligible = sorted(c for c in world.columns if world[c].notna().all())
    if not eligible:
        raise ValueError("no factor without missing months to plant an edge in")
    rng = np.random.default_rng([seed, PLANT_STREAM])
    factor = eligible[int(rng.integers(len(eligible)))]
    drift = target_sr / np.sqrt(12) * float(world[factor].std())
    out = world.copy()
    out[factor] = world[factor] + drift
    return PlantedWorld(out, factor, drift)


KINDS = ("real", "signflip", "planted")


@dataclass(frozen=True)
class World:
    design: pd.DataFrame              # unmasked design-period panel of the world
    planted_factor: str | None = None
    drift: float | None = None


@dataclass(frozen=True)
class WorldSpec:
    """Which world a search runs in. Test worlds need a seed; planted worlds also a target Sharpe ratio."""
    kind: str = "real"
    seed: int | None = None
    target_sr: float | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"world kind must be one of {KINDS}")
        if (self.kind == "real") != (self.seed is None):
            raise ValueError("test worlds need a seed; the real world takes none")
        if (self.kind == "planted") != (self.target_sr is not None):
            raise ValueError("target_sr is required for planted worlds and only for them")

    @property
    def label(self) -> str:
        return f"planted{self.target_sr:.2f}" if self.kind == "planted" else self.kind

    def build(self, home: pd.DataFrame, design: tuple[str, str]) -> World:
        """The world's design-period panel. Signs are drawn over all of `home`, from its first month."""
        if self.kind == "real":
            return World(home.loc[design[0]:design[1]])
        flipped = sign_flip(home, self.seed).loc[design[0]:design[1]]
        if self.kind == "signflip":
            return World(flipped)
        p = plant(flipped, self.seed, self.target_sr)
        return World(p.panel, p.factor, p.drift)
