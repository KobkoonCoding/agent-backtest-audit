"""Masking-study figures (PDF) from the result JSON files.

Figure 1: memory-only attack (E1) against chance and baselines.
Figure 2: date attacks on panel items under each mask, with chance rates.
Usage: python -P scripts/p2_figures.py --out results/p2-masking-2026-12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from p2_tables import MODELS, SHORT, e1_slice  # noqa: E402

COLORS = {"claude-haiku-5-5": "#257de0", "claude-sonnet-5-5": "#f47230",
          "claude-opus-5-5": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def dot(ax, y, r, color, chance=None):
    ax.plot([100 * r["lo"], 100 * r["hi"]], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.plot(100 * r["rate"], y, "o", ms=6, color=color, mec="white", mew=1.5)
    if chance is not None:
        ax.plot(100 * chance, y, "|", ms=11, mew=2, color=INK)


def figure1(e1, path: Path) -> None:
    panels = (("country", "Country right", "perm_baseline"),
              ("year_exact", "Start year exactly right", "chance"),
              ("factor", "Factor chosen right (1 of 5)", "famous_option_baseline"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    labels, ys = [], []
    for i, m in enumerate(MODELS):
        for j, kind in enumerate(("single", "panel")):
            ys.append(-(i * 2.6 + j))
            labels.append(f"{SHORT[m]}, {kind}")
    for ax, (field, title, base) in zip(axes, panels):
        k = 0
        for m in MODELS:
            for kind in ("single", "panel"):
                s = e1_slice(e1, "e1", m, "D0", kind)
                dot(ax, ys[k], s[field], COLORS[m], s[field].get(base))
                k += 1
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of items")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels)
    fig.text(0.01, 0.01, "Dots: share right with 95% Wilson interval. Black tick: baseline "
             "(answer-matched, chance given the guessed year, famous-option guess).",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def figure2(e2, e3, re_, path: Path) -> None:
    rows = [("E3 public data", "public", lambda mask: pick(e3["extension"], mask, agg="max"))]
    rows += [(f"E2 recall, {SHORT[m]}", m, lambda mask, m=m: pick(e2["attack"], mask, model=m))
             for m in reversed(MODELS)]
    columns = (("D0", "D0"), ("D1", "D1"), ("D2", "D2"), ("D2*", "D2, orders\nsearched"),
               ("D3", "D3"))
    fig, axes = plt.subplots(1, len(columns), figsize=(7.2, 2.4), sharey=True, sharex=True)
    for ax, (mask, title) in zip(axes, columns):
        for y, (_, source, get) in enumerate(rows):
            if mask == "D2*":
                r = next(x for x in re_["attack"] if (x["source"], x["kind"]) == (source, "panel"))
            else:
                r = get(mask)
            if r is not None:
                dot(ax, y, r["within"], "#257de0", r["within"]["chance"])
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlim(0, 100)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("% within 12 mo.")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([n for n, _, _ in rows])
    fig.text(0.01, 0.01, "Panels inside 1995-2009. Dots: share within 12 months, 95% Wilson "
             "interval. Black tick: chance.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def pick(rows, mask, **kw):
    for r in rows:
        if (r["mask"], r["kind"], r["variant"]) == (mask, "panel", "all") and all(
                r.get(k) == v for k, v in kw.items()):
            return r
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    load = lambda n: json.loads((args.out / n).read_text(encoding="utf-8"))  # noqa: E731
    figure1(load("e1.json"), args.out / "p2-figure1.pdf")
    figure2(load("e2.json"), load("e3.json"), load("reassembly.json"), args.out / "p2-figure2.pdf")
    print("wrote p2-figure1.pdf, p2-figure2.pdf")


if __name__ == "__main__":
    main()
