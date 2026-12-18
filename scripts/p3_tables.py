"""Markdown tables and the prompt appendix for the factor-names study, generated from analysis.json (see p3_analyse.py)."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pandas as pd

from aba.names import E3_FACTORS, MARKETS, MODELS, PUB_GROUPS, SYSTEM

CELLS = ("DEU 1995-2009", "FRA 1995-2009", "GBR 1995-2009", "DEU 2010-2025")
MODEL_ROWS = ("Haiku", "Sonnet", "Opus", "Model average")
SHORT = {"claude-haiku-5-5": "Haiku", "claude-sonnet-5-5": "Sonnet", "claude-opus-5-5": "Opus"}


def f2(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.2f}"


def signed(x) -> str:
    return "n/a" if x is None or x != x else f"{x:+.2f}"


def p3(x) -> str:
    return "n/a" if x is None or x != x else ("<0.001" if x < 0.001 else f"{x:.3f}")


WRAP_UNITS = 260   # wider than pandoc's --columns=250, so pandoc wraps the table to the text width


def table(header: list[str], rows: list[list[str]], widths: list[int] | None = None, left: int = 1) -> str:
    """Pipe table. With widths (relative), the separator line is long enough that pandoc fits the
    table to the page and wraps cells; without, columns take their natural width."""
    if widths:
        dashes = [max(3, round(WRAP_UNITS * w / sum(widths))) for w in widths]
    else:
        dashes = [3] * len(header)
    align = ["-" * d if i < left else "-" * (d - 1) + ":" for i, d in enumerate(dashes)]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def t1_groups(res: dict) -> str:
    rows = []
    for g in (*PUB_GROUPS, "no reference", "all"):
        cells = [res["realised_by_group"][f"{c}|{g}"] for c in CELLS]
        rows.append([g, str(cells[0]["n"])] + [f"{f2(x['mean'])} ({x['share_pos']:.0%})" for x in cells])
    return table(["Publication year", "Factors", *CELLS], rows)


def t2_rank(res: dict) -> str:
    rows = []
    for name in (*MODEL_ROWS, "Older is better", "History (DEU 1995-2009)"):
        row = [name]
        for c in CELLS:
            s = res["e1"][c].get(name)
            row.append(f"{f2(s['rho'])} [{f2(s['lo'])}, {f2(s['hi'])}]" if s else "")
        rows.append(row)
    rows.append(["Equal prior"] + ["no ranking"] * len(CELLS))
    return table(["Prior", *CELLS], rows)


def t3_sign(res: dict) -> str:
    rows = []
    for name in (*MODEL_ROWS, "Equal prior", "History (DEU 1995-2009)"):
        row = [name]
        for c in CELLS:
            s = res["e1"][c].get(name)
            if not s:
                row.append("")
            elif name == "Equal prior":
                row.append(f"{f2(s['sign_acc'])} / n/a")
            else:
                row.append(f"{f2(s['sign_acc'])} / {signed(s['mean_err'])}")
        rows.append(row)
    return table(["Prior", *CELLS], rows)


def t4_h1(res: dict) -> str:
    rows = []
    for name in (*MODEL_ROWS, "Other markets (realised)"):
        r = res["h1"][name]
        pooled, rel = r["Pooled"], r.get("Pooled minus control")
        rows.append([name] + [f"{signed(r[c]['diff'])} ({p3(r[c]['p_one_sided'])})" for c in CELLS[:3]]
                    + [f2(pooled["rho_a"]), f2(pooled["rho_b"]), f"{signed(pooled['diff'])} ({p3(pooled['p_one_sided'])})",
                       f2(pooled["null_q95"]),
                       f"{signed(rel['diff'])} ({p3(rel['p_one_sided'])})" if rel else ""])
    return table(["Prior", "DEU gap (p)", "FRA gap (p)", "GBR gap (p)", "Pooled rho post-2009", "Pooled rho earlier",
                  "Pooled gap (p)", "Pooled null 95th pct.", "Pooled minus control (p)"], rows,
                 widths=[16, 13, 13, 13, 10, 10, 13, 10, 13])


def t5_h2(res: dict) -> str:
    rows = []
    for g in PUB_GROUPS:
        for model in MODEL_ROWS:
            r = res["h2"][g][model]
            early = res["group_rhos"][f"{model}|DEU 1995-2009|{g}"]
            late = res["group_rhos"][f"{model}|DEU 2010-2025|{g}"]
            rows.append([g, model, str(r["n"]), f2(early), f2(late), f"{signed(r['diff'])} [{f2(r['lo'])}, {f2(r['hi'])}]",
                         p3(r["p_le_zero"])])
    return table(["Published", "Model", "n", "rho 1995-2009", "rho 2010-2025", "Fall [95% CI]",
                  "Share of draws <= 0"], rows, widths=[11, 15, 5, 11, 11, 20, 11], left=2)


def t6_period(res: dict) -> str:
    rows = []
    for name in (*MODEL_ROWS, "Realised"):
        r = res["period_awareness"][name]
        rel = res["e1_ordering_reliability"].get(name)
        rows.append([name, f2(r["spearman"]), f2(r["pearson"]), signed(r["mean_change"]),
                     f"{r['share_changed']:.0%}" if "share_changed" in r else "", f2(rel) if rel is not None else ""])
    return table(["Predictions", "Spearman 1995-2009 vs 2010-2025", "Pearson", "Mean change",
                  "Share changed", "Order reliability"], rows, widths=[16, 18, 10, 10, 10, 11])


def t7_e3(res: dict) -> str:
    rows = []
    for model in ("Haiku", "Sonnet", "Opus"):
        r = res["e3"][model]
        rows.append([model, str(r["n"]), f2(r["mean_r"]), f2(r["mean_r_cross_market"]), f2(r["mean_r_cross_factor"]),
                     f"{r['n_sig']} ({r['expected_sig']:.0f})", p3(r["binom_p"]),
                     f"{r['share_sig_cross_market']:.0%} / {r['share_sig_cross_factor']:.0%}",
                     f"{p3(r['wilcoxon_p_vs_market'])} / {p3(r['wilcoxon_p_vs_factor'])}"])
    return table(["Model", "Factor-markets", "Mean r own", "Mean r other market", "Mean r other factor",
                  "Significant own (expected)", "Binomial p", "Significant share: other market / factor",
                  "Wilcoxon p: own > market / factor"], rows, widths=[9, 10, 9, 10, 10, 11, 9, 14, 14])


def ta1_factors(meta) -> str:
    rows = [[f"`{n}`", meta[n].description, meta[n].cluster, meta[n].citation or "none in JKP Table 9"]
            for n in E3_FACTORS]
    return table(["JKP name", "Description", "JKP theme", "Original reference"], rows, widths=[16, 30, 16, 30], left=4)


def ta2_e3(e3_rows: pd.DataFrame) -> str:
    cols = [(m, mk) for m in MODELS for mk in MARKETS]
    rows = []
    for f in E3_FACTORS:
        row = [f"`{f}`"]
        for m, mk in cols:
            hit = e3_rows[(e3_rows.model == m) & (e3_rows.market == mk) & (e3_rows.factor == f)]
            if hit.empty:
                row.append("")
                continue
            r, p = hit.iloc[0]["r"], hit.iloc[0]["p"]
            row.append(f2(r) + ("*" if p < 0.05 else ""))
        rows.append(row)
    return table(["Factor"] + [f"{SHORT[m]} {mk.upper()}" for m, mk in cols], rows, widths=[16] + [9] * len(cols))


def block(text: str, width: int = 92) -> str:
    """Verbatim block; long lines are wrapped for the page (the ledger holds the exact prompt)."""
    lines = [part for line in text.splitlines() for part in (textwrap.wrap(line, width) or [""])]
    return "```\n" + "\n".join(lines) + "\n```"


def prompts_md(e1t, e3t) -> str:
    e1 = next(t for t in e1t if t.task_id.endswith("|deu|1995-2009|o1|c1"))
    e3 = next(t for t in e3t if t.params["market"] == "deu" and t.params["factor"] == "be_me")
    return "\n\n".join(["## System prompt (all calls)", block(SYSTEM),
                        "## E1 prompt (Germany, 1995-2009, ordering 1, chunk 1 of 4)", block(e1.prompt),
                        "## E3 prompt (Germany, `be_me`)", block(e3.prompt)]) + "\n"


def write_outputs(res: dict, meta, e3_rows: pd.DataFrame, e1t, e3t, out: Path) -> None:
    parts = {"Table 1": t1_groups(res), "Table 2": t2_rank(res), "Table 3": t3_sign(res), "Table 4": t4_h1(res),
             "Table 5": t5_h2(res), "Table 6": t6_period(res), "Table 7": t7_e3(res),
             "Table A1": ta1_factors(meta), "Table A2": ta2_e3(e3_rows)}
    text = "\n\n".join(f"## {k}.\n\n{v}" for k, v in parts.items()) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    (out / "prompts.md").write_text(prompts_md(e1t, e3t), encoding="utf-8")
