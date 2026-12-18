"""Markdown tables and the prompt appendix for the factor-names study, from analysis.json and analysis_v2.json."""
from __future__ import annotations

from pathlib import Path

from aba.names import CONSTRUCTION, E3_FACTORS, PUB_GROUPS, SYSTEM
from p3_tables import CELLS, MODEL_ROWS, block, f2, p3, signed, table

OTHER = "Other markets (realised)"
GROUP_LABEL = {"pre-1995": "Before 1995", "1995-2009": "1995-2009", "post-2009": "After 2009"}
E1_PROMPT_LINES_SHOWN = 3
PROMPT_WIDTH = 84   # characters per displayed line; narrower than v1 so the verbatim block fits the text width


def ci(s: dict) -> str:
    return f"{f2(s['rho'])} [{f2(s['lo'])}, {f2(s['hi'])}]"


def p_pair(r: dict) -> str:
    """gap (p; Holm p) or gap (p)."""
    holm = f"; {p3(r['p_holm'])}" if "p_holm" in r else ""
    return f"{signed(r['diff'])} ({p3(r['p_one_sided'])}{holm})"


def t1_rank(v1: dict, v2: dict) -> str:
    bench = v2["e1_benchmarks"]
    rows = [[name] + [ci(v1["e1"][c][name]) for c in CELLS] for name in MODEL_ROWS]
    rows.append(["Older is better"] + [ci(v1["e1"][c]["Older is better"]) for c in CELLS])
    rows.append(["Long side only"] + [ci(bench[c]["Long side only"]) for c in CELLS])
    rows.append(["History: Germany 1995-2009"] + [""] * 3 + [ci(v1["e1"][CELLS[3]]["History (DEU 1995-2009)"])])
    rows.append(["History: three markets 1995-2009"] + [""] * 3 + [ci(bench[CELLS[3]]["History (three markets 1995-2009)"])])
    rows.append(["Other markets, same period"] + [ci(bench[c][OTHER]) for c in CELLS[:3]] + ["closed"])
    rows.append(["Noise ceiling"] + [f2(bench[c]["Noise ceiling"]["ceiling"]) for c in CELLS])
    return table(["Prior", *CELLS], rows, widths=[24, 19, 19, 19, 19])


def t2_portfolios(v2: dict) -> str:
    k = v2["top_k"]
    rows = []
    for c in CELLS:
        r = v2["portfolios"][c]
        rows.append([c, f2(r["all"]), f2(r["top"]), f2(r["bottom"]),
                     f2(r["top_history"]) if "top_history" in r else ""])
    return table(["Market-period", f"All {v2['portfolios'][CELLS[0]]['n_all']} factors", f"Top {k} by model average",
                  f"Bottom {k} by model average", f"Top {k} by history (Germany 1995-2009)"], rows,
                 widths=[18, 14, 16, 16, 20])


def t3_e3(v1: dict, v2: dict) -> str:
    rows = []
    for m in ("Haiku", "Sonnet", "Opus"):
        a, b = v1["e3"][m], v2["e3_controls"][m]
        rows.append([m, str(a["n"]), f2(a["mean_r"]), f2(a["mean_r_cross_market"]),
                     f"{f2(a['mean_r_cross_factor'])} ({p3(a['wilcoxon_p_vs_factor'])})",
                     f2(v1["e3_similarity_across_markets"][m]),
                     f"{signed(b['excess_mean'])} ({p3(b['excess_wilcoxon_p'])})",
                     f"{signed(b['gap_mean'])} ({p3(b['gap_wilcoxon_p'])}; {p3(b['gap_p_holm'])})"])
    return table(["Model", "Factor-markets", "Mean r own", "Mean r other market", "Mean r other factor (p)",
                  "Answers across markets", "Excess fit to other market (p)", "Market-gap r (p; Holm)"], rows,
                 widths=[10, 10, 9, 10, 13, 11, 14, 13])


def t4_groups(v1: dict, v2: dict) -> str:
    pg = v2["publication_groups"]
    counts = v1["data"]["group_counts"]
    rows = []
    for name in (*MODEL_ROWS, OTHER):
        rows.append([name] + [f2(pg["rhos"][f"{name}|Pooled|{g}"]) for g in PUB_GROUPS]
                    + [p_pair(pg["tests"][key][name]) for key in ("post-2009 minus 1995-2009", "post-2009 minus pre-1995")])
    rows.append(["Noise ceiling"] + [f2(pg["ceiling"][f"Pooled|{g}"]["ceiling"]) for g in PUB_GROUPS] + ["", ""])
    header = ["Prior"] + [f"{GROUP_LABEL[g]} ({counts[g]})" for g in PUB_GROUPS] + \
             ["After 2009 minus 1995-2009 (p; Holm)", "After 2009 minus before 1995 (p; Holm)"]
    return table(header, rows, widths=[20, 11, 11, 11, 18, 18])


def t5_v1_contrast(v2: dict) -> str:
    la = v2["lookahead_v1"]
    rows = []
    for name in (*MODEL_ROWS, OTHER):
        full, drop = la["all"][name], la["drop"][name]
        rows.append([name, p_pair(full["gap"]),
                     p_pair(full["minus_control"]) if full["minus_control"] else "",
                     p_pair(drop["gap"]), p_pair(drop["minus_control"]) if drop["minus_control"] else ""])
    return table(["Prior", "Gap (p; Holm)", "Gap minus control (p; Holm)",
                  "Without BAB, QMJ: gap (p; Holm)", "Without BAB, QMJ: minus control (p; Holm)"], rows,
                 widths=[18, 17, 18, 18, 19])


def ta1_markets(v2: dict) -> str:
    pg = v2["publication_groups"]
    rows = [[name] + [f2(pg["rhos"][f"{name}|{c}|{g}"]) for c in CELLS[:3] for g in PUB_GROUPS]
            for name in (*MODEL_ROWS, OTHER)]
    rows.append(["Noise ceiling"] + [f2(pg["ceiling"][f"{c}|{g}"]["ceiling"]) for c in CELLS[:3] for g in PUB_GROUPS])
    short = {"pre-1995": "<1995", "1995-2009": "95-09", "post-2009": ">2009"}
    header = ["Prior"] + [f"{c.split()[0]} {short[g]}" for c in CELLS[:3] for g in PUB_GROUPS]
    return table(header, rows, widths=[20] + [8] * 9)


def elide_factor_list(prompt: str, shown: int = E1_PROMPT_LINES_SHOWN) -> str:
    lines = prompt.split("\n")
    start = lines.index("Factors:") + 1
    end = lines.index("", start)
    hidden = end - start - shown
    return "\n".join(lines[:start + shown] + [f"[{hidden} further factor lines in the same format]"] + lines[end:])


def prompts_v2(e1t, e3t) -> str:
    e1 = next(t for t in e1t if t.task_id.endswith("|deu|1995-2009|o1|c1"))
    e3 = next(t for t in e3t if t.params["market"] == "deu" and t.params["factor"] == "be_me")
    return "\n\n".join(["## System prompt (all calls)", block(SYSTEM, PROMPT_WIDTH),
                        "## E1 prompt (Germany, 1995-2009, ordering 1, chunk 1 of 4; factor list shortened)",
                        block(elide_factor_list(e1.prompt), PROMPT_WIDTH),
                        "## E3 prompt (Germany, `be_me`)",
                        block(e3.prompt.replace(CONSTRUCTION, "[First paragraph as in the E1 prompt.]"), PROMPT_WIDTH),
                        "## E3 factors (JKP codes)",
                        ", ".join(f"`{f}`" for f in E3_FACTORS[:-1]) + f" and `{E3_FACTORS[-1]}`."]) + "\n"


def write_outputs_v2(v2: dict, v1: dict, e1t, e3t, out: Path) -> None:
    parts = {"Table 1": t1_rank(v1, v2), "Table 2": t2_portfolios(v2), "Table 3": t3_e3(v1, v2),
             "Table 4": t4_groups(v1, v2), "Table 5": t5_v1_contrast(v2), "Table A1": ta1_markets(v2)}
    (out / "tables_v2.md").write_text("\n\n".join(f"## {k}.\n\n{v}" for k, v in parts.items()) + "\n", encoding="utf-8")
    (out / "prompts_v2.md").write_text(prompts_v2(e1t, e3t), encoding="utf-8")
