"""Build the pilot tables (markdown) directly from summary files, so no number is typed by hand.

Usage: python -P scripts/tables.py results/pilot-llm-2026-12 results/baseline-random-2026-12 results/pilot-tables.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import load  # noqa: E402

AGENT_NAMES = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5-5": "Sonnet 5.5",
               "claude-opus-5-5": "Opus 5.5", "random": "Random"}
MARKET_NAMES = {"deu": "Germany", "fra": "France", "gbr": "United Kingdom"}
RULES = (("admit_dsr_nominal", "DSR nom."), ("admit_dsr_effective", "DSR eff."),
         ("admit_t3", "t > 3"), ("audit_admit", "Auditor"),
         ("admit_dsr_screen_nominal", "DSR+S nom."),
         ("admit_dsr_screen_effective", "DSR+S eff."))


def med(s: pd.Series, nd: int = 2) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{s.median():.{nd}f}" if len(s) else "–"


def med_breakeven(s: pd.Series) -> str:
    """Median break-even cost; no between-factor turnover (None) counts as unbounded."""
    x = pd.to_numeric(s, errors="coerce").fillna(np.inf)
    if not len(x):
        return "–"
    m = float(np.median(x))
    return "∞" if np.isinf(m) else f"{m:.0f}"


def share(s: pd.Series) -> str:
    """'k/n' over searches where the rule gave a decision."""
    s = s.dropna()
    if not len(s):
        return "–"
    k = int(s.astype(bool).sum())
    return f"{k}/{len(s)}"


def table_search(df: pd.DataFrame) -> str:
    rows = ["| Market | Search | Searches | Valid trials | Distinct | Effective N | Best IR | Med. IR | Best t |",
            "|:--|:--|--:|--:|--:|--:|--:|--:|--:|"]
    for m in ("deu", "fra", "gbr"):
        for a in AGENT_NAMES:
            g = df[(df.world == "real") & (df.market == m) & (df.agent == a)]
            if not len(g):
                continue
            rows.append(f"| {MARKET_NAMES[m]} | {AGENT_NAMES[a]} | {len(g)} | {med(g.valid_trials, 0)} | "
                        f"{med(g.distinct_strategies, 0)} | {med(g.n_effective, 1)} | {med(g.best_design_ir)} | "
                        f"{med(g.median_design_ir)} | {med(g.best_t)} |")
    return "\n".join(rows)


def table_admission(df: pd.DataFrame) -> str:
    rows = ["| World | Search | Searches | " + " | ".join(n for _, n in RULES) + " |",
            "|:--|:--|--:|" + "--:|" * len(RULES)]
    for w, wn in (("real", "Real"), ("signflip", "Sign-flip")):
        for a in AGENT_NAMES:
            g = df[(df.world == w) & (df.agent == a)]
            if not len(g):
                continue
            cells = [share(g[c]) if c in g else "–" for c, _ in RULES]
            rows.append(f"| {wn} | {AGENT_NAMES[a]} | {len(g)} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_oos(df: pd.DataFrame, rnd_deu: pd.DataFrame) -> str:
    rows = ["| Search | Searches | Design | Valid. | Holdout | Best drop | Med. drop | BE (bp) | Pctl. |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|--:|"]
    ref = rnd_deu.best_holdout_ir.dropna().values
    for a in AGENT_NAMES:
        g = df[(df.world == "real") & (df.market == "deu") & (df.agent == a)]
        if not len(g):
            continue
        if a == "random":
            pct = "–"
        else:
            p = [float((ref < x).mean() + 0.5 * (ref == x).mean()) for x in g.best_holdout_ir.dropna()]
            pct = f"{100 * np.median(p):.0f}" if p else "–"
        rows.append(f"| {AGENT_NAMES[a]} | {len(g)} | {med(g.best_design_ir)} | {med(g.best_validation_ir)} | "
                    f"{med(g.best_holdout_ir)} | {med(g.best_drop)} | {med(g.premium_decay)} | "
                    f"{med_breakeven(g.best_breakeven_bp_design)} | {pct} |")
    return "\n".join(rows)


def table_llm_detail(llm: pd.DataFrame) -> str:
    rows = ["| Search | Valid | Distinct | Eff. N | Best IR | Best t | DSR nom. | DSR eff. | t > 3 | Auditor | Holdout IR |",
            "|:--|--:|--:|--:|--:|--:|:-:|:-:|:-:|:-:|--:|"]
    yn = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else ("yes" if v else "no")
    for _, r in llm.sort_values(["world", "market", "agent", "seed"]).iterrows():
        short = AGENT_NAMES[r.agent].replace(" 5.5", "")
        name = f"{r.market.upper()} {short} {'sign-flip' if r.world == 'signflip' else 'real'} s{r.seed}"
        hold = f"{r.best_holdout_ir:.2f}" if "best_holdout_ir" in r and pd.notna(r.get("best_holdout_ir")) else "–"
        rows.append(f"| {name} | {int(r.valid_trials)} | {int(r.distinct_strategies)} | {r.n_effective:.1f} | "
                    f"{r.best_design_ir:.2f} | {r.best_t:.2f} | {yn(r.admit_dsr_nominal)} | {yn(r.admit_dsr_effective)} | "
                    f"{yn(r.admit_t3)} | {yn(r.audit_admit)} | {hold} |")
    return "\n".join(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    llm, rnd = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    # Searches with no valid trial, aborted searches or other agents are reported, not summarised.
    bad = llm[(llm.valid_trials == 0) | llm.get("aborted", False).fillna(False).astype(bool)
              | ~llm.agent.isin(AGENT_NAMES)]
    llm = llm.drop(bad.index).copy()
    df = pd.concat([llm, rnd], ignore_index=True)
    rnd_deu = rnd[(rnd.world == "real") & (rnd.market == "deu")]
    out = ["## Table 2. Search behaviour in the design period (real data, masked)", table_search(df), "",
           "## Table 3. Admission of the best trial", table_admission(df), "",
           "## Table 4. Germany: out-of-sample results of the best trial", table_oos(df, rnd_deu), "",
           "## Table A1. Every LLM-agent search", table_llm_detail(llm), "",
           f"Excluded LLM searches (no valid trial or aborted): {', '.join(bad.search_id) or 'none'}", ""]
    Path(sys.argv[3]).write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
