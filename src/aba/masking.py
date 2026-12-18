"""Masking: hide factor names and calendar dates from agents.

Factor names become stable random IDs (F001...). Dates become month indices t=1..T.
The mapping is kept by the harness and never shown to agents.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Mask:
    to_id: dict[str, str]
    to_name: dict[str, str]

    def ids(self) -> list[str]:
        return sorted(self.to_name)


def make_mask(factor_names: list[str], seed: int) -> Mask:
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(sorted(factor_names)))
    to_id = {name: f"F{i + 1:03d}" for i, name in enumerate(order)}
    return Mask(to_id=to_id, to_name={v: k for k, v in to_id.items()})


def masked_panel(panel: pd.DataFrame, mask: Mask) -> pd.DataFrame:
    """Rename columns to IDs and replace the date index by a month index."""
    out = panel.rename(columns=mask.to_id)
    out = out.reset_index(drop=True)
    out.index = pd.RangeIndex(1, len(out) + 1, name="t")
    return out[sorted(out.columns)]
