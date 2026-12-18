"""Figures for the factor-names study from the files p3_analyse.py writes.

Usage: python -P scripts/p3_figures.py --out results/p3-names-2026-12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.names import PUB_GROUPS, pub_group, read_meta  # noqa: E402

CELLS = ("DEU 1995-2009", "FRA 1995-2009", "GBR 1995-2009", "DEU 2010-2025")
SERIES = ("#257de0", "#f47230", "#00b894")   # validated default slots 1-3, light surface
NEUTRAL, INK, MUTED = "#9c9c9c", "#1f1f1f", "#6b6b6b"
GROUP_STYLE = {g: (c, m) for g, c, m in zip(PUB_GROUPS, SERIES, ("o", "s", "^"))} | {None: (NEUTRAL, "x")}
CELL_KEY = {"DEU 1995-2009": ("deu", "1995-2009"), "FRA 1995-2009": ("fra", "1995-2009"),
            "GBR 1995-2009": ("gbr", "1995-2009"), "DEU 2010-2025": ("deu", "2010-2025")}


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def figure_priors(out: Path) -> None:
    meta = read_meta(out / "factor_meta.csv")
    preds = pd.read_csv(out / "e1_predictions.csv")
    real = pd.read_csv(out / "e1_realised.csv", index_col=0)
    res = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    avg = preds.groupby(["market", "period", "factor"])["pred"].mean()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), sharex=True, sharey=True)
    for ax, cell in zip(axes.flat, CELLS):
        market, period = CELL_KEY[cell]
        x = avg.loc[(market, period)]
        y = real[cell].reindex(x.index)
        for g, (color, marker) in GROUP_STYLE.items():
            idx = [n for n in x.index if pub_group(meta[n].year) == g]
            ax.scatter(x[idx], y[idx], s=22, c=color, marker=marker, linewidths=0.8 if marker == "x" else 0.4,
                       edgecolors="white" if marker != "x" else None,
                       label=g or "no reference", zorder=3)
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        rho = res["e1"][cell]["Model average"]["rho"]
        ax.set_title(f"{cell}   (Spearman {rho:.2f})", fontsize=9, color=INK)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Predicted Sharpe ratio (average of three models)", fontsize=8, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("Realised Sharpe ratio", fontsize=8, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, [f"published {lab}" if lab != "no reference" else lab for lab in labels],
               loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig1-priors.pdf")
    fig.savefig(out / "fig1-priors.png", dpi=150)


def figure_recall(out: Path) -> None:
    scores = pd.read_csv(out / "e3_scores.csv")
    models = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
    kinds = (("r", "Own factor and market"), ("r_cross_market", "Same factor, other markets"),
             ("r_cross_factor", "Other factors, same market"))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, model in enumerate(models):
        sub = scores[scores.model == model]
        for j, ((col, label), color) in enumerate(zip(kinds, SERIES)):
            pos = i * 4 + j
            vals = sub[col].dropna().to_numpy()
            ax.scatter(pos + rng.uniform(-0.25, 0.25, len(vals)), vals, s=10, c=color, alpha=0.75,
                       linewidths=0, label=label if i == 0 else None, zorder=3)
            ax.plot([pos - 0.35, pos + 0.35], [np.median(vals)] * 2, color=INK, linewidth=2, zorder=4)
    ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
    ax.set_xticks([i * 4 + 1 for i in range(len(models))], ["Haiku", "Sonnet", "Opus"])
    ax.set_ylabel("Correlation of recalled with realised\nannual returns, 1995-2009", fontsize=8, color=INK)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig2-recall.pdf")
    fig.savefig(out / "fig2-recall.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    figure_priors(args.out)
    figure_recall(args.out)


if __name__ == "__main__":
    main()
