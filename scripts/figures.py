"""Pilot figure: best design-period IR against best holdout IR (Germany), and null-world best IRs.

Usage: python -P scripts/figures.py results/pilot-llm-2026-12 results/baseline-random-2026-12 out.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import load  # noqa: E402

GREY, BLUE, ORANGE, AQUA = "#9c9c9c", "#257de0", "#f47230", "#00b894"
# Opus is drawn hollow: two Opus searches share Sonnet's strategy and would otherwise hide it.
AGENTS = (("claude-haiku-5-5", "Claude Haiku 5.5", BLUE, "o"),
          ("claude-sonnet-5-5", "Claude Sonnet 5.5", ORANGE, "s"),
          ("claude-opus-5-5", "Claude Opus 5.5", AQUA, "D"))
HOLLOW = {"claude-opus-5-5"}


def marker_style(key: str, col: str) -> dict:
    if key in HOLLOW:
        return {"s": 120, "facecolors": "none", "edgecolors": col, "linewidths": 2}
    return {"s": 60, "color": col, "edgecolors": "white", "linewidths": 1.5}


def main() -> None:
    llm, rnd = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    llm = llm[llm.agent.isin([a for a, *_ in AGENTS])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))

    r = rnd[(rnd.world == "real") & (rnd.market == "deu")]
    ax1.scatter(r.best_design_ir, r.best_holdout_ir, s=14, color=GREY, alpha=0.6,
                label=f"Random search (n={len(r)})", edgecolors="none")
    for key, name, col, mk in AGENTS:
        g = llm[(llm.world == "real") & (llm.market == "deu") & (llm.agent == key)]
        ax1.scatter(g.best_design_ir, g.best_holdout_ir, marker=mk, label=f"{name} (n={len(g)})",
                    zorder=4 if key in HOLLOW else 3, **marker_style(key, col))
    lo = min(ax1.get_xlim()[0], ax1.get_ylim()[0])
    hi = max(ax1.get_xlim()[1], ax1.get_ylim()[1])
    ax1.plot([lo, hi], [lo, hi], color="#666666", lw=0.8, ls="--", zorder=1)
    ax1.axhline(0, color="#cccccc", lw=0.8, zorder=0)
    ax1.set_xlabel("Best trial: design IR, 1995–2009")
    ax1.set_ylabel("Same trial: holdout IR, 2015–2025")
    ax1.set_title("(a) Germany, real data", fontsize=10, loc="left")
    ax1.legend(fontsize=7.5, frameon=False, loc="upper left")

    groups = [("Random", rnd[rnd.world == "signflip"], GREY, "o", "random")] + [
        (name.replace("Claude ", ""), llm[(llm.world == "signflip") & (llm.agent == key)], col, mk, key)
        for key, name, col, mk in AGENTS]
    jitter = np.random.default_rng(0)
    for i, (name, g, col, mk, key) in enumerate(groups):
        y = g.best_design_ir.dropna().values
        many = len(y) >= 20
        x = i + jitter.uniform(-0.22 if many else -0.06, 0.22 if many else 0.06, len(y))
        style = {"s": 12, "color": col, "alpha": 0.5, "edgecolors": "none"} if many else marker_style(key, col)
        ax2.scatter(x, y, marker=mk, **style)
        if many:
            ax2.plot([i - 0.3, i + 0.3], [np.median(y)] * 2, color="#191919", lw=1.5)
            ax2.text(i + 0.32, np.median(y), "median", fontsize=7, va="center", color="#666666")
    ax2.set_xticks(range(len(groups)), [f"{n}\n(n={len(g)})" for n, g, *_ in groups], fontsize=8)
    ax2.set_ylabel("Best trial: design IR (no true edge)")
    ax2.set_title("(b) Sign-flip worlds, DEU/FRA/GBR", fontsize=10, loc="left")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(sys.argv[3])
    fig.savefig(Path(sys.argv[3]).with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
