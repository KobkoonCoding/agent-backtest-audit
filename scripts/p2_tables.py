"""Paper 2 tables (Markdown) and the numbers quoted in the text, from the result JSON files.

Writes tables.md (sections "## Table <name>.") and numbers.json (key -> formatted string).
v2 adds Table R (D2 with every block order), Table X (E2 robustness) and Table PC (principal
components removed), from reassembly.json and robust.json.
Usage: python -P scripts/p2_tables.py --out results/p2-masking-2026-12
"""
from __future__ import annotations

import argparse
import calendar
import json
import sys
from collections import Counter
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aba import reid  # noqa: E402
from p2_analyze import MARKET_SERIES, ROBUST_VARIANTS  # noqa: E402
from aba.ledger import read, verify  # noqa: E402

MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
SHORT = {"claude-haiku-5-5": "Haiku", "claude-sonnet-5-5": "Sonnet", "claude-opus-5-5": "Opus"}
MARKET = {"deu": "Germany", "fra": "France", "gbr": "United Kingdom"}
KIND = {"single": "Single", "panel": "Panel", "all": "All"}


def pct(x, d=0) -> str:
    """Percent with d decimals, halves rounded up (2.5 -> 3, not to the even 2)."""
    if x is None or x != x:
        return "n/a"
    q = Decimal(1).scaleb(-d)
    return str(Decimal(f"{100 * x:.9f}").quantize(q, rounding=ROUND_HALF_UP))


def ci(r: dict, d=0) -> str:
    return f"{pct(r['rate'], d)} [{pct(r['lo'], d)}, {pct(r['hi'], d)}]"


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def pfloor(p: float, perms: int) -> str:
    """Placebo p-value; when no reordering matched the real attack, the smallest value the
    number of reorderings allows, shown as an upper bound."""
    return f"$\\le {1 / (perms + 1):.3f}$" if round(p * (perms + 1)) == 1 else pval(p)


def table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or ":--" + "|--:" * (len(header) - 1)
    return "\n".join(["| " + " | ".join(header) + " |", "|" + align + "|"]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def e1_slice(e1, exp, model, mask, kind, market="all"):
    for s in e1["slices"]:
        if (s["experiment"], s["model"], s["mask"], s["kind"], s["market"]) == (exp, model, mask,
                                                                              kind, market):
            return s
    return None


def table_items(items, n_link) -> str:
    rows = []
    for m in reid.MARKETS:
        its = [i for i in items if i["market"] == m]
        starts = sorted(i["start"] for i in its)
        rows.append([MARKET[m], f"{reid.OPEN[m][0]} to {reid.OPEN[m][1]}",
                     str(sum(i["kind"] == "single" for i in its)),
                     str(sum(i["kind"] == "panel" for i in its)),
                     f"{starts[0]} to {starts[-1]}", str(n_link[m])])
    return table(["Market", "Open period", "Single", "Panel", "First month of windows",
                  "Windows inside 1995-2009"], rows, ":--|:--|--:|--:|:--|--:")


def table_e1_identity(e1) -> str:
    rows = []
    for m in MODELS:
        for k in ("single", "panel", "all"):
            s = e1_slice(e1, "e1", m, "D0", k)
            rows.append([SHORT[m], KIND[k], str(s["n"]), ci(s["country"]),
                         pct(s["country"]["perm_baseline"]), pval(s["country"]["perm_p"]),
                         ci(s["factor"]), pct(s["factor"]["famous_option_baseline"])])
    return table(["Model", "Items", "n", "Country %", "Matched %", "p", "Factor %", "Famous %"],
                 rows, ":--|:--" + "|--:" * 6)


def table_e1_dates(e1) -> str:
    rows = []
    for m in MODELS:
        for k in ("single", "panel", "all"):
            s = e1_slice(e1, "e1", m, "D0", k)
            y, ye = s["year_mae"], s["year_exact"]
            rows.append([SHORT[m], KIND[k], str(s["n"]), ci(ye), pct(ye["chance"], 1),
                         pct(ye["perm_baseline"], 1), pval(ye["perm_p"]),
                         str(s["month_exact"]["k"]),
                         f"{y['mae']:.1f} [{y['ci'][0]:.1f}, {y['ci'][1]:.1f}]",
                         f"{y['baseline_mae']:.1f}"])
    return table(["Model", "Items", "n", "Exact year %", "Chance %", "Matched %", "p",
                  "Exact month", "Year error", "Midpoint"], rows, ":--|:--" + "|--:" * 8)


def table_e1_masks(e1) -> str:
    rows = []
    for mask in reid.MASKS:
        for m in MODELS[1:]:
            s = e1_slice(e1, "e1" if mask == "D0" else "e4", m, mask, "panel")
            if s is None:
                continue
            y = s["year_mae"]
            rows.append([mask, SHORT[m], str(s["n"]), ci(s["country"]),
                         pct(s["country"]["perm_baseline"]), ci(s["year_exact"]),
                         pct(s["year_exact"]["chance"], 1), pct(s["year_exact"]["perm_baseline"], 1),
                         f"{y['mae']:.1f}", ci(s["factor"])])
    return table(["Mask", "Model", "n", "Country %", "Matched %", "Exact year %", "Chance %",
                  "Matched %", "Year error", "Factor %"], rows, ":--|:--" + "|--:" * 8)


def prompt_appendix(items) -> str:
    """The E1 and E2 prompt templates, with the return values replaced by symbols."""
    import re

    import numpy as np
    it = reid.Item.from_json(next(i for i in items if i["item_id"] == "fra-S01"))
    pn = reid.Item.from_json(next(i for i in items if i["item_id"] == "fra-P01"))
    single = reid.e1_prompt(it, np.zeros((60, 1)), "D0")
    single = re.sub(r"t1=0\.00(, t\d+=0\.00)+", "t1=r1, t2=r2, ..., t60=r60", single)
    panel = reid.e1_prompt(pn, np.zeros((60, 10)), "D0")
    panel = re.sub(r"t,F01.*?\n60,[0-9.,]+", "t,F01,...,F10 / 1,r(1,1),...,r(1,10) / ... / "
                   "60,r(60,1),...,r(60,10)", panel, flags=re.S)
    quote = lambda t: "\n".join("> | " + ln if ln.strip() else ">" for ln in t.splitlines())  # noqa
    notes = "\n\n".join(f"**{m}.** " + reid._MASK_NOTE[m].format(unit="column", marked="F05").strip()
                         for m in ("D1", "D2", "D3"))
    return ("**System prompt (E1).** " + reid.SYSTEM_E1 + "\n\n**E1, single-series item** "
            "(this item's five options):\n\n" + quote(single) + "\n\n**E1, panel item** "
            "(table abridged):\n\n" + quote(panel) + "\n\n**Mask notes**, inserted before "
            "the questions (for single-series items \"column\" reads \"series\"):\n\n" + notes
            + "\n\n**System prompt (E2).** " + reid.SYSTEM_E2 + "\n\n**E2** (one call per "
            "series and year):\n\n" + quote(reid.e2_prompt("eu_wml", 2003)) + "\n\nThe other "
            "series names: " + "; ".join(reid.E2_SERIES[s] for s in reid.E2_SERIES if s != "eu_wml")
            + ".")


def table_e1_factor(e1) -> str:
    rows = []
    for m in MODELS:
        s = e1_slice(e1, "e1", m, "D0", "all")
        fk, fn = s["factor_key"], s["factor_nonkey"]
        rows.append([SHORT[m], f"{fk['k']}/{fk['n']}", pct(fk["famous_option_baseline"]),
                     f"{fn['k']}/{fn['n']}", ci(fn), pval(fn["p_vs_chance"])])
    return table(["Model", "Key factors right", "Famous-option %", "Other factors right",
                  "Other %", "p vs 20%"], rows, ":--|--:|--:|--:|--:|--:")


def table_e1_market(e1) -> str:
    rows = []
    for m in MODELS:
        for mk in reid.MARKETS:
            s = e1_slice(e1, "e1", m, "D0", "all", mk)
            rows.append([SHORT[m], MARKET[mk], str(s["n"]), ci(s["country"]),
                         ci(s["year_exact"]), f"{s['year_mae']['mae']:.1f}",
                         f"{s['year_mae']['baseline_mae']:.1f}", ci(s["factor"])])
    return table(["Model", "Market", "n", "Country %", "Exact year %", "Year error", "Midpoint",
                  "Factor %"], rows, ":--|:--" + "|--:" * 6)


def table_answers(e1) -> str:
    rows = []
    for m in MODELS:
        s = e1_slice(e1, "e1", m, "D0", "all")
        n = s["n"]
        top = ", ".join(f"{reid.COUNTRY_LABELS.get(c, c)} {100 * k / n:.0f}%"
                        for c, k in s["country"]["answers"][:4])
        conf = s["mean_confidence"]
        rows.append([SHORT[m], top, "n/a" if conf is None else f"{conf:.2f}"])
    return table(["Model", "Most frequent country answers", "Mean confidence"], rows,
                 ":--|:--|--:")


def table_link(rows_in, label_cols, with_id=False) -> list[list[str]]:
    rows = []
    for r in rows_in:
        x, w = r["exact"], r["within"]
        row = label_cols(r) + [str(x["n"]), ci(x), pct(x["chance"], 1), ci(w), pct(w["chance"]),
                               pval(w["p_vs_chance"]), f"{r['median_abs_err']:.0f}"]
        if with_id:
            row.append(pct(r.get("id_share"), 0))
        rows.append(row)
    return rows


LINK_HEAD = ["n", "Exact %", "Chance %", "Within 12 %", "Chance %", "p", "Med. err."]


def table_e2(e2, published: list[dict] | None = None) -> str:
    """Table 5; with `published` (recall.json upper.attack), also the attack that uses the
    published series in place of the recalled ones."""
    sel = [r for r in e2["attack"] if r["mask"] == "D0" and r["variant"] == "all"]
    sel.sort(key=lambda r: (MODELS.index(r["model"]), r["kind"] != "single"))
    pub = [r for r in published or () if r["mask"] == "D0" and r["variant"] == "all"]
    sel += sorted(pub, key=lambda r: r["kind"] != "single")
    rows = table_link(sel, lambda r: [SHORT.get(r.get("model"), "Published"), KIND[r["kind"]]])
    for row, r in zip(rows, sel):
        top, k = r["targets"][0]
        row.append(f"{top.split(':')[1]} ({k})")
    return table(["Model", "Items"] + LINK_HEAD + ["Best match"], rows,
                 ":--|:--" + "|--:" * 7 + "|:--")


def table_e3(e3) -> str:
    rows = []
    for scope, label in (("primary", "German items"), ("extension", "All markets")):
        sel = [r for r in e3[scope] if r["mask"] == "D0" and r["variant"] == "all"
               and r["agg"] == "max"]
        sel.sort(key=lambda r: r["kind"] != "single")
        rows += table_link(sel, lambda r, lab=label: [lab, KIND[r["kind"]]], with_id=True)
    return table(["Items", "Type"] + LINK_HEAD + ["Named %"], rows,
                 ":--|:--" + "|--:" * 8)


def table_utility(util) -> str:
    rows = []
    for r in (u for u in util["summary"] if u["kind"] == "panel"):
        rows.append([r["mask"], f"{r['sr_abs_change']:.2f}", pct(r["sr_sign_kept"]),
                     f"{r['corr_dist']:.2f}", f"{r['abs_corr_dist']:.2f}",
                     pct(r["max_sr_rel_change"], 1), f"{r['ac1_abs_change']:.3f}",
                     f"{r['tsmom_abs_change']:.3f}"])
    return table(["Mask", "Abs. SR chg.", "Sign kept %", "Corr. dist.", "Abs. corr. dist.",
                  "Max SR chg. %", "AC1 chg.", "TSMOM chg."],
                 rows, ":--" + "|--:" * 7)


def attack_cell(r) -> str:
    return "n/a" if r is None else f"{pct(r['rate'])} ({r['k']}/{r['n']})"


def table_masks(e1, e2, e3) -> str:
    def e1r(model, mask, field):
        exp = "e1" if mask == "D0" else "e4"
        s = e1_slice(e1, exp, model, mask, "panel")
        return None if s is None else s[field]

    def link(res, mask, field, **kw):
        for r in res:
            if r["mask"] == mask and r["kind"] == "panel" and r["variant"] == "all" and all(
                    r.get(k) == v for k, v in kw.items()):
                return r[field]
        return None

    specs = []
    for m in MODELS[1:]:
        specs += [(f"E1 {SHORT[m]}: country", lambda d, m=m: e1r(m, d, "country")),
                  (f"E1 {SHORT[m]}: exact year", lambda d, m=m: e1r(m, d, "year_exact")),
                  (f"E1 {SHORT[m]}: factor", lambda d, m=m: e1r(m, d, "factor"))]
    for m in MODELS:
        specs.append((f"E2 {SHORT[m]}: within 12 months",
                      lambda d, m=m: link(e2["attack"], d, "within", model=m)))
    specs += [("E3: exact month", lambda d: link(e3["extension"], d, "exact", agg="max")),
              ("E3: within 12 months", lambda d: link(e3["extension"], d, "within", agg="max")),
              ("E3: marked column named", lambda d: link(e3["extension"], d, "id_marked", agg="max"))]
    rows = [[name] + [attack_cell(f(d)) for d in reid.MASKS] for name, f in specs]
    return table(["Attack (panel items)", "D0", "D1", "D2", "D3"], rows, ":--|--:|--:|--:|--:")


def table_robust(e1, e2, e3) -> str:
    rows = []
    s = e1_slice(e1, "e1_high", "claude-sonnet-5-5", "D0", "panel")
    if s:
        rows.append(["E1 Sonnet, high effort, panels", "exact year",
                     ci(s["year_exact"]), pct(s["year_exact"]["chance"])])
        rows.append(["E1 Sonnet, high effort, panels", "country", ci(s["country"]),
                     pct(s["country"]["perm_baseline"])])
        rows.append(["E1 Sonnet, high effort, panels", "factor", ci(s["factor"]),
                     pct(s["factor"]["famous_option_baseline"])])
    for r in e2["d2_moved"]:
        rows.append([f"E2 D2, no block left in place, {SHORT[r['model']]}, "
                     f"{KIND[r['kind']].lower()}", "exact month", ci(r["exact"]),
                     pct(r["exact"]["chance"], 1)])
    for r in e3["d2_moved"]:
        rows.append([f"E3 D2, no block left in place, {KIND[r['kind']].lower()}", "exact month",
                     ci(r["exact"]), pct(r["exact"]["chance"], 1)])
    for r in e2.get("blockwise", []):
        rows.append([f"E2 block-wise D2, {SHORT[r['model']]}, {KIND[r['kind']].lower()}",
                     "exact month", ci(r["exact"], 1), pct(r["exact"]["chance"], 1)])
    for r in e3["blockwise"]:
        rows.append([f"E3 block-wise D2, {KIND[r['kind']].lower()}", "exact month",
                     ci(r["exact"], 1), pct(r["exact"]["chance"], 1)])
    for r in e3["extension"]:
        if r["mask"] == "D0" and r["kind"] == "panel" and (r["variant"], r["agg"]) != ("all", "max"):
            rows.append([f"E3 panels, {'PC1 only' if r['variant'] == 'pc1' else 'all columns'}, "
                         f"{'mean' if r['agg'] == 'mean' else 'max'} score", "exact month",
                         ci(r["exact"]), pct(r["exact"]["chance"], 1)])
    return table(["Check", "Measure", "Rate % [95% CI]", "Chance or baseline %"], rows,
                 ":--|:--|--:|--:")


def table_placebo(e2, e3) -> str:
    rows = []
    groups = [(f"E2, {SHORT[r['model']]}", r) for r in e2["placebo"]]
    groups += [("E3, " + ("German items" if r["scope"] == "primary" else "all markets"), r)
               for r in e3["placebo_summary"]]
    for name, r in groups:
        rows.append([name, KIND[r["kind"]], str(r["n"]), pct(r["real_exact"]),
                     f"{pct(r['exact_mean'], 1)} ({pct(r['exact_p95'], 1)})",
                     pfloor(r["p_exact"], r["perms"]), pct(r["real_within"]),
                     f"{pct(r['within_mean'])} ({pct(r['within_p95'])})",
                     pfloor(r["p_within"], r["perms"])])
    return table(["Attack", "Items", "n", "Exact %", "Placebo exact %", "p", "Within 12 %",
                  "Placebo within %", "p"], rows, ":--|:--" + "|--:" * 7)


def table_agreement(e2) -> str:
    rows = []
    for s in reid.E2_SERIES:
        cells = [f"{r['corr']:.2f}" if r["corr"] is not None else "n/a"
                 for r in e2["agreement"] if r["series"] == s]
        rows.append([s] + cells)
    heads = [f"{SHORT[r['a']]}-{SHORT[r['b']]}" for r in e2["agreement"][:3]]
    return table(["Recalled series"] + heads, rows, ":--|--:|--:|--:")


def put_rate(out: dict, key: str, r: dict) -> None:
    """Register a hit rate and its interval, chance and p-value under key.*"""
    if not r or not r.get("n"):
        return
    out.update({f"{key}.k": str(r["k"]), f"{key}.n": str(r["n"]), f"{key}.rate": pct(r["rate"]),
                f"{key}.lo": pct(r["lo"]), f"{key}.hi": pct(r["hi"]),
                f"{key}.rate1": pct(r["rate"], 1)})
    if "chance" in r:
        out.update({f"{key}.chance": pct(r["chance"], 1), f"{key}.p": pval(r["p_vs_chance"])})


SOURCE = {**SHORT, "public": "Public data"}


def k_of_n(r: dict) -> str:
    return f"{r['k']}/{r['n']}"


def find(rows: list[dict], **kw) -> dict | None:
    return next((r for r in rows if all(r.get(k) == v for k, v in kw.items())), None)


def table_reassembly(e2, e3, re_) -> str:
    """D2 under the naive search and under the search over every block order."""
    rows = []
    for source in MODELS + ("public",):
        for kind in ("panel", "single"):
            if source == "public":
                naive = find(e3["extension"], mask="D2", kind=kind, variant="all", agg="max")
                label = "E3, public data"
            else:
                naive = find(e2["attack"], mask="D2", kind=kind, variant="all", model=source)
                label = f"E2, {SHORT[source]}"
            r = find(re_["attack"], source=source, kind=kind)
            o = find(re_["order"], source=source, kind=kind)["order"]
            mv = find(re_["moved"], source=source, kind=kind)
            rows.append([label, KIND[kind], str(r["exact"]["n"]), pct(naive["exact"]["rate"]),
                         ci(r["exact"]), pct(r["within"]["rate"]), ci(o),
                         k_of_n(mv["exact"]) if mv else "n/a"])
    return table(["Attack", "Items", "n", "Naive %", "Exact %", "Within 12 %", "Order %",
                  "Moved"], rows, ":--|:--" + "|--:" * 6)


ROBUST_LABEL = {"base": "Base attack (Table 5)",
                "drop12": "12 largest US market months removed",
                "winsor": "Winsorised at 10th/90th percentiles",
                "market": "Market series only",
                "longshort": "Long-short series only",
                "pc1": "First principal component only"}


def table_robust_e2(rb) -> str:
    rows = []
    for v, label in ROBUST_LABEL.items():
        cells = []
        for kind in ("panel", "single"):
            for m in MODELS:
                r = find(rb["attack"], model=m, variant=v, kind=kind)
                cells.append(k_of_n(r["exact"]) if r else "n/a")
        rows.append([label] + cells)
    neg = []
    for kind in ("panel", "single"):
        for m in MODELS:
            sc = [x["score"] for x in rb["negative"]["scores"] if (x["model"], x["kind"]) == (m, kind)]
            neg.append(f"{max(sc):.2f}")
    rows.append(["Negative control: highest score"] + neg)
    sep = []
    for kind in ("panel", "single"):
        for m in MODELS:
            r = find(rb["separation"], model=m, kind=kind)
            sep.append(f"{r['hits_above']}/{r['hits']}" if r else "n/a")
    rows.append(["Exact hits above every negative"] + sep)
    heads = [f"{SHORT[m]}" for m in MODELS]
    return table(["Variant"] + [f"{h} (P)" for h in heads] + [f"{h} (S)" for h in heads], rows,
                 ":--" + "|--:" * 6)


def table_pc_removal(rb) -> str:
    rows = []
    for r in rb["pc_removal"]:
        rows.append([str(r["k"])] + [k_of_n(r[f"{m}.exact"]) for m in MODELS]
                    + [k_of_n(r["public.exact"]), k_of_n(r["public.within"]),
                       pct(r["public.id_share"]), f"{r['sr_abs_change']:.2f}",
                       f"{r['corr_dist']:.2f}", f"{r['tsmom_abs_change']:.3f}"])
    return table(["k"] + [SHORT[m] for m in MODELS]
                 + ["E3", "E3 within 12", "Named %", "Abs. SR chg.", "Corr. dist.",
                    "TSMOM chg."], rows, ":--" + "|--:" * 9)


def numbers_v2(re_, rb, util) -> dict:
    """Numbers quoted in the v2 text from reassembly.json and robust.json."""
    out: dict[str, str] = {}
    src = lambda s: "public" if s == "public" else SHORT[s].lower()  # noqa: E731
    for group, rows in (("re", re_["attack"]), ("re.moved", re_["moved"])):
        for r in rows:
            put_rate(out, f"{group}.{src(r['source'])}.{r['kind']}.exact", r["exact"])
            put_rate(out, f"{group}.{src(r['source'])}.{r['kind']}.within", r["within"])
    for group, rows in (("re.order", re_["order"]), ("re.order_moved", re_["order_moved"])):
        for r in rows:
            put_rate(out, f"{group}.{src(r['source'])}.{r['kind']}", r["order"])
    for kind in ("panel", "single"):
        ks = [find(re_["attack"], source=m, kind=kind)["exact"]["k"] for m in MODELS]
        out[f"re.e2.{kind}.exact.min"], out[f"re.e2.{kind}.exact.max"] = str(min(ks)), str(max(ks))
    out["re.n_orders"] = str(re_["n_orders"])
    out["re.chance_order"] = pct(1 / re_["n_orders"], 1)
    for r in rb["attack"]:
        key = f"rb.{SHORT[r['model']].lower()}.{r['variant']}.{r['kind']}"
        put_rate(out, f"{key}.exact", r["exact"])
        put_rate(out, f"{key}.within", r["within"])
    for v in ROBUST_VARIANTS:
        for kind in ("panel", "single"):
            ks = [r["exact"]["k"] for r in rb["attack"] if (r["variant"], r["kind"]) == (v, kind)]
            if ks:
                out[f"rb.{v}.{kind}.exact.min"], out[f"rb.{v}.{kind}.exact.max"] = (
                    str(min(ks)), str(max(ks)))
    neg = rb["negative"]
    for kind, n in neg["n"].items():
        out[f"neg.n.{kind}"] = str(n)
        sc = [x["score"] for x in neg["scores"] if x["kind"] == kind]
        out[f"neg.max.{kind}"] = f"{max(sc):.2f}"
        for m in MODELS:
            msc = [x["score"] for x in neg["scores"] if (x["model"], x["kind"]) == (m, kind)]
            out[f"neg.{SHORT[m].lower()}.{kind}.max"] = f"{max(msc):.2f}"
    out["neg.first_start"], out["neg.last_start"] = neg["first_start"], neg["last_start"]
    for r in rb["separation"]:
        key = f"sep.{SHORT[r['model']].lower()}.{r['kind']}"
        out[f"{key}.hits"], out[f"{key}.above"] = str(r["hits"]), str(r["hits_above"])
    for key, rows in rb["best_columns"].items():
        m, kind = key.split("|")
        counts = dict(rows)
        base = f"bestcol.{SHORT[m].lower()}.{kind}"
        out[f"{base}.ivol"] = str(counts.get("ivol_capm_252d", 0))
        out[f"{base}.pc1"] = str(counts.get("PC1", 0))
        out[f"{base}.top"], out[f"{base}.top_k"] = rows[0][0], str(rows[0][1])
    d = rb["design"]
    out.update({"design.n_panels": str(d["n_panels"]),
                "design.n_panels_linkable": str(d["n_panels_linkable"]),
                "design.n_offsets": str(d["n_offsets"]),
                "design.overlap_months": f"{d['overlap_months']:.0f}"})
    for r in rb["pc_removal"]:
        key = f"pc{r['k']}"
        for source in MODELS + ("public",):
            for f in ("exact", "within"):
                put_rate(out, f"{key}.{src(source)}.{f}", r[f"{source}.{f}"])
        out[f"{key}.public.id_share"] = pct(r["public.id_share"])
        out[f"{key}.sr_abs_change"] = f"{r['sr_abs_change']:.2f}"
        out[f"{key}.max_sr_rel_change"] = pct(r["max_sr_rel_change"])
        out[f"{key}.sr_sign_kept"] = pct(r["sr_sign_kept"])
        out[f"{key}.corr_dist"] = f"{r['corr_dist']:.2f}"
        ks = [r[f"{m}.exact"]["k"] for m in MODELS]
        out[f"{key}.e2.exact.min"], out[f"{key}.e2.exact.max"] = str(min(ks)), str(max(ks))
    for r in util["summary"]:
        if "tsmom_orig_abs" in r:
            out[f"u.{r['kind']}.{r['mask']}.tsmom_orig_abs3"] = f"{r['tsmom_orig_abs']:.3f}"
            out[f"u.{r['kind']}.{r['mask']}.ac1_orig_abs3"] = f"{r['ac1_orig_abs']:.3f}"
    return out


# ---------------------------------------------------------------- v3: recall against the source

SERIES_LABEL = {"us_mkt": "US Mkt-RF", "us_smb": "US SMB", "us_hml": "US HML", "us_mom": "US Mom",
                "eu_mkt": "Europe Mkt-RF", "eu_hml": "Europe HML", "eu_wml": "Europe WML"}
RECALLER = {**SHORT, "mean_guess": "Mean guess"}


def r_ci(a: dict) -> str:
    return "n/a" if a["r"] is None else f"{a['r']:.2f} [{a['r_lo']:.2f}, {a['r_hi']:.2f}]"


def table_recall(rc) -> str:
    """Recalled series against the published series, 1995-2009, with the mean-guess benchmark."""
    rows = []
    for s in reid.E2_SERIES:
        for i, src in enumerate(MODELS + ("mean_guess",)):
            a = find(rc["accuracy"], series=s, source=src)
            rows.append([SERIES_LABEL[s] if i == 0 else "", RECALLER[src],
                         "n/a" if src == "mean_guess" else pct(a["answered_share"]), r_ci(a),
                         f"{a['mae']:.2f}", pct(a["within_025"]), pct(a["within_05"]),
                         pct(a["sign_agree"])])
    return table(["Series", "Recalled by", "Answered %", "r [95% CI]", "MAE", "Within 0.25 %",
                  "Within 0.5 %", "Sign %"], rows, ":--|:--" + "|--:" * 6)


def numbers_v3(rc) -> dict:
    """Numbers quoted in the v3 text from recall.json."""
    out: dict[str, str] = {}
    src = lambda s: "mean" if s == "mean_guess" else SHORT[s].lower()  # noqa: E731
    for a in rc["accuracy"]:
        key = f"rc.{src(a['source'])}.{a['series']}"
        out.update({f"{key}.mae": f"{a['mae']:.2f}", f"{key}.w025": pct(a["within_025"]),
                    f"{key}.w05": pct(a["within_05"]), f"{key}.sign": pct(a["sign_agree"]),
                    f"{key}.answered": pct(a["answered_share"])})
        if a["r"] is not None:
            out.update({f"{key}.r": f"{a['r']:.2f}", f"{key}.r3": f"{a['r']:.3f}",
                        f"{key}.r_lo": f"{a['r_lo']:.2f}", f"{key}.r_hi": f"{a['r_hi']:.2f}"})
    for m in MODELS:
        rows = [a for a in rc["accuracy"] if a["source"] == m]
        mean = {a["series"]: a["mae"] for a in rc["accuracy"] if a["source"] == "mean_guess"}
        long_short = [a for a in rows if a["series"] not in MARKET_SERIES]
        for key, group in ((f"rc.{src(m)}", rows), (f"rc.{src(m)}.ls", long_short)):
            for f in ("r", "mae"):
                lo, hi = min(group, key=lambda a: a[f]), max(group, key=lambda a: a[f])
                out.update({f"{key}.{f}.min": f"{lo[f]:.2f}", f"{key}.{f}.max": f"{hi[f]:.2f}",
                            f"{key}.{f}.min_series": SERIES_LABEL[lo["series"]],
                            f"{key}.{f}.max_series": SERIES_LABEL[hi["series"]]})
        key = f"rc.{src(m)}"
        out[f"{key}.worse_than_mean"] = str(sum(a["mae"] > mean[a["series"]] for a in rows))
    out["rc.answered.min"] = pct(min(a["answered_share"] for a in rc["accuracy"]
                                     if a["source"] != "mean_guess"))
    for x in rc["shared"]:
        key = f"rc.shared.{x['series']}.{src(x['a'])}.{src(x['b'])}"
        out.update({f"{key}.same": str(x["same"]), f"{key}.same_off": str(x["same_off"])})
        if x["median_abs_diff"] is not None:
            out.update({f"{key}.median": f"{x['median_abs_diff']:.3f}",
                        f"{key}.max": f"{x['max_abs_diff']:.2f}"})
    prov = rc["provenance"]
    day = date.fromisoformat(prov["downloaded"])
    out["ff.downloaded"] = prov["downloaded"]
    out["ff.downloaded_text"] = f"{day.day} {calendar.month_name[day.month]} {day.year}"
    for f, d in prov["files"].items():
        out[f"ff.{Path(f).stem}.vintage"] = d["vintage"] or "n/a"
        if d["vintage"]:
            ym, db = d["vintage"].split()
            out[f"ff.{Path(f).stem}.vintage_text"] = (
                f"{calendar.month_name[int(ym[4:])]} {ym[:4]} {db}")
    builds = {d["vintage"].split()[0] for d in prov["files"].values() if d["vintage"]}
    if len(builds) == 1:
        ym = builds.pop()
        out["ff.vintage_month"] = f"{calendar.month_name[int(ym[4:])]} {ym[:4]}"
    out["ff.months"] = str(reid.months_between(*prov["range"]) + 1)
    up = rc["upper"]
    for r in up["attack"]:
        key = ".".join(["ub", r["mask"], r["kind"], r["variant"]])
        put_rate(out, f"{key}.exact", r["exact"])
        put_rate(out, f"{key}.within", r["within"])
        out[f"{key}.medscore"] = f"{r['median_score']:.2f}"
        top, k = r["targets"][0]
        out[f"{key}.top"], out[f"{key}.top_k"] = SERIES_LABEL[top.split(":")[1]], str(k)
    for r in up["overlap"]:
        key = f"ub.overlap.{src(r['model'])}.{r['kind']}"
        out.update({f"{key}.{f}": str(r[f]) for f in ("both", "published_only", "recalled_only")})
    return out


def numbers(e1, e2, e3, util, summary) -> dict:
    """Every number quoted in the paper's text, formatted, under a stable key."""
    out: dict[str, str] = {}
    for s in e1["slices"]:
        exp = {"e1": "e1", "e1_high": "e1h", "e4": "e4"}[s["experiment"]]
        key = ".".join([exp, SHORT[s["model"]].lower(), s["mask"], s["kind"], s["market"]])
        for f in ("country", "year_exact", "month_exact", "factor", "factor_key", "factor_nonkey"):
            put_rate(out, f"{key}.{f}", s[f])
        if s["market"] == "all":
            out[f"{key}.country.perm"] = pct(s["country"]["perm_baseline"])
            out[f"{key}.country.perm_p"] = pval(s["country"]["perm_p"])
            out[f"{key}.year_exact.perm"] = pct(s["year_exact"]["perm_baseline"], 1)
            out[f"{key}.year_exact.perm_p"] = pval(s["year_exact"]["perm_p"])
        out[f"{key}.factor.famous"] = pct(s["factor"]["famous_option_baseline"])
        y = s["year_mae"]
        out.update({f"{key}.mae": f"{y['mae']:.1f}", f"{key}.mae_base": f"{y['baseline_mae']:.1f}",
                    f"{key}.mae_diff": f"{y['diff']:.1f}", f"{key}.mae_diff_lo": f"{y['diff_ci'][0]:.1f}",
                    f"{key}.mae_diff_hi": f"{y['diff_ci'][1]:.1f}",
                    f"{key}.conf": "n/a" if s["mean_confidence"] is None
                    else f"{s['mean_confidence']:.2f}"})
        top = s["country"]["answers"][0]
        out[f"{key}.top_answer"] = reid.COUNTRY_LABELS.get(top[0], top[0])
        out[f"{key}.top_answer_share"] = pct(top[1] / s["n"])
    for r in e2["placebo"] + e3["placebo_summary"]:
        key = f"pl.{SHORT[r['model']].lower() if 'model' in r else 'e3-' + r['scope']}.{r['kind']}"
        out.update({f"{key}.exact_mean": pct(r["exact_mean"], 1),
                    f"{key}.exact_p95": pct(r["exact_p95"], 1),
                    f"{key}.within_mean": pct(r["within_mean"]),
                    f"{key}.within_p95": pct(r["within_p95"]), f"{key}.p": pval(r["p_within"]),
                    f"{key}.p_exact": pval(r["p_exact"]),
                    f"{key}.ge_within": str(round(r["p_within"] * (r["perms"] + 1)) - 1),
                    f"{key}.ge_exact": str(round(r["p_exact"] * (r["perms"] + 1)) - 1),
                    f"{key}.perms": str(r["perms"])})
    for r in e2["attack"] + [{**r, "mask": "D2", "variant": "block"} for r in e2["blockwise"]]:
        key = ".".join(["e2", SHORT[r["model"]].lower(), r["mask"], r["kind"], r["variant"]])
        put_rate(out, f"{key}.exact", r["exact"])
        put_rate(out, f"{key}.within", r["within"])
        out[f"{key}.mederr"] = f"{r['median_abs_err']:.0f}"
        if "median_score" in r:
            out[f"{key}.medscore"] = f"{r['median_score']:.2f}"
    ks = [r["exact"]["k"] for r in e2["attack"]
          if (r["mask"], r["kind"], r["variant"]) == ("D0", "panel", "all")]
    out["e2.D0.panel.exact.min"], out["e2.D0.panel.exact.max"] = str(min(ks)), str(max(ks))
    for m, d in e2["parse"].items():
        out[f"e2.{SHORT[m].lower()}.years_ok"] = str(d["years_ok"])
    corrs = [a["corr"] for a in e2["agreement"] if a["corr"] is not None]
    if corrs:
        out["e2.agree.min"], out["e2.agree.max"] = f"{min(corrs):.2f}", f"{max(corrs):.2f}"
    for a in e2["agreement"]:
        if a["corr"] is not None:
            out[f"e2.agree.{a['series']}.{SHORT[a['a']].lower()}.{SHORT[a['b']].lower()}"] = f"{a['corr']:.2f}"
    for scope in ("primary", "extension"):
        for r in e3[scope]:
            key = ".".join(["e3", scope, r["mask"], r["kind"], r["variant"], r["agg"]])
            put_rate(out, f"{key}.exact", r["exact"])
            put_rate(out, f"{key}.within", r["within"])
            out[f"{key}.mederr"] = f"{r['median_abs_err']:.0f}"
            if "median_score" in r:
                out[f"{key}.medscore"] = f"{r['median_score']:.2f}"
            if "id_share" in r:
                out[f"{key}.id_share"] = pct(r["id_share"])
                put_rate(out, f"{key}.id_marked", r["id_marked"])
        for kind, n in e3["n_items"][scope].items():
            out[f"e3.{scope}.n.{kind}"] = str(n)
    for r in e3["d2_moved"]:
        put_rate(out, f"e3.d2moved.{r['kind']}.exact", r["exact"])
        put_rate(out, f"e3.d2moved.{r['kind']}.within", r["within"])
    for r in e2["d2_moved"]:
        put_rate(out, f"e2.d2moved.{SHORT[r['model']].lower()}.{r['kind']}.within", r["within"])
    for k, v in e3["d2_in_place"].items():
        out[f"e3.d2_in_place.{k}"] = str(v)
    for r in e3["blockwise"]:
        put_rate(out, f"e3.block.{r['kind']}.exact", r["exact"])
        put_rate(out, f"e3.block.{r['kind']}.within", r["within"])
        out[f"e3.block.{r['kind']}.exact.chance2"] = pct(r["exact"]["chance"], 2)
    for r in util["summary"]:
        key = f"u.{r['kind']}.{r['mask']}"
        for k, v in r.items():
            if isinstance(v, float):
                out[f"{key}.{k}"] = f"{v:.2f}" if "change" in k or "dist" in k or "median" in k else pct(v)
        out[f"{key}.sr_sign_kept"] = pct(r["sr_sign_kept"])
        out[f"{key}.max_sr_rel_change_pct"] = pct(r["max_sr_rel_change"], 2)
        out[f"{key}.ac1_abs_change3"] = f"{r['ac1_abs_change']:.3f}"
        out[f"{key}.ac1_orig_abs2"] = f"{r['ac1_orig_abs']:.2f}"
        out[f"{key}.tsmom_abs_change3"] = f"{r['tsmom_abs_change']:.3f}"
    c = summary["calls"]
    out.update({"calls.total": str(c["total"]), "calls.failed": str(c["failed"]),
                "calls.failed_safeguard": str(c["failed_safeguard"]),
                "calls.failed_parse": str(c["failed_parse"]),
                "calls.failed_unrecovered": str(c["failed_unrecovered"]),
                "calls.cli": ", ".join(c["cli"]), "calls.first": c["first"][11:16],
                "calls.last": c["last"][11:16], "calls.cost_usd": f"{c['cost_usd']:.0f}"})
    for k, v in c["by"].items():
        out["calls." + k.replace("|", ".")] = str(v)
    return out


def calls_summary(rows) -> dict:
    by = Counter((r["experiment"], r["model"]) for r in rows)
    failed = [r for r in rows if not r["ok"]]
    return {"total": len(rows), "failed": len(failed),
            "failed_safeguard": sum("safeguards" in (r["error"] or "") for r in failed),
            "failed_parse": sum((r["error"] or "") == "no valid JSON answer" for r in failed),
            "failed_unrecovered": len({r["task_key"] for r in failed}
                                      - {r["task_key"] for r in rows if r["ok"]}),
            "by": {f"{e}|{m}": n for (e, m), n in sorted(by.items())},
            "first": min(r["time"] for r in rows), "last": max(r["time"] for r in rows),
            "cli": sorted({r["cli_version"] for r in rows}),
            "cost_usd": sum((r["meta"] or {}).get("cost_usd") or 0 for r in rows),
            "models_reported": sorted({m for r in rows for m in (r["meta"] or {}).get("model_reported", [])})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    load = lambda n: json.loads((args.out / n).read_text(encoding="utf-8"))  # noqa: E731
    items = load("items.json")["items"]
    e1, e2, e3, util = load("e1.json"), load("e2.json"), load("e3.json"), load("utility.json")
    re_, rb, rc = load("reassembly.json"), load("robust.json"), load("recall.json")
    n_link = Counter(i["market"] for i in items
                     if reid.months_between(reid.LINK_RANGE[0], i["start"]) <= 120)
    sections = {
        "Table 1": table_items(items, n_link), "Table 2": table_e1_identity(e1),
        "Table 3": table_e1_dates(e1), "Table 4": table_e1_factor(e1), "Table 5": table_e2(e2),
        "Table 6": table_e3(e3), "Table 7": table_utility(util),
        "Table 8": table_masks(e1, e2, e3), "Table 9": table_robust(e1, e2, e3),
        "Table 10": table_placebo(e2, e3), "Table 11": table_e1_market(e1),
        "Table 12": table_answers(e1), "Table 13": table_agreement(e2),
        "Table 14": table_e1_masks(e1), "Table R": table_reassembly(e2, e3, re_),
        "Table X": table_robust_e2(rb), "Table PC": table_pc_removal(rb),
        "Table 5U": table_e2(e2, rc["upper"]["attack"]), "Table RC": table_recall(rc),
    }
    sections["Table P"] = prompt_appendix(items)
    md = "\n\n".join(f"## {k}.\n\n{v}" for k, v in sections.items()) + "\n"
    (args.out / "tables.md").write_text(md, encoding="utf-8")
    rows = read(args.out / "calls.jsonl")
    summary = {"calls": calls_summary(rows), "ledger_ok": verify(args.out / "calls.jsonl")}
    (args.out / "calls-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    nums = {**numbers(e1, e2, e3, util, summary), **numbers_v2(re_, rb, util),
            **numbers_v3(rc)}
    (args.out / "numbers.json").write_text(json.dumps(nums, indent=1, sort_keys=True),
                                           encoding="utf-8")
    print(f"wrote tables.md ({len(sections)} tables) and numbers.json ({len(nums)} keys)")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
