"""Test worlds with known ground truth.

Sign-flip world: every factor return in a month is multiplied by one common random sign.
This keeps volatility and cross-factor co-movement and removes every true mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sign_flip(panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=len(panel))
    return panel.mul(signs, axis=0)
