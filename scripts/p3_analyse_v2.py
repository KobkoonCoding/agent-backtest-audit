"""Factor-names study: benchmarks, recall controls and the exploratory publication-year analysis.

Usage:
  python -P scripts/p3_analyse_v2.py --data-dir <jkp_eu> --out results/p3-names-2026-12
  python -P scripts/p3_analyse_v2.py --out results/p3-names-2026-12 --tables-only
Reads factor_meta.csv, calls.jsonl and analysis.json; makes no LLM calls. Writes analysis_v2.json,
tables_v2.md and prompts_v2.md, and leaves every v1 output unchanged. Fixed seeds: reruns reproduce
every number.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aba.data import Split, close_later_periods, load_panels  # noqa: E402
from aba.metrics import annualised, sharpe  # noqa: E402
from aba.names import (E1_CELLS, E3_FACTORS, MARKETS, MODELS, PERIODS, PUB_GROUPS, FactorMeta,  # noqa: E402
                       annual_returns, difference_correlation, e1_tasks, e3_tasks, excess_cross_fit, holm,
                       paired_bootstrap_diff, partial_spearman, permutation_test, pub_group, read_meta,
                       realised_sharpe, spearman, split_half_ceiling, top_k_sharpe)
from p3_analyse import (CELL_LABEL, N_BOOT, N_PERM, OTHER_MARKETS, SHORT, averaged_predictions,  # noqa: E402
                        current_records, e1_frame, e3_frame, h1_tests, score, span)
from p3_tables_v2 import write_outputs_v2  # noqa: E402

SINGLE = ("Haiku", "Sonnet", "Opus")
PRIORS = (*MODELS, "avg")
EARLY = tuple(c for c in E1_CELLS if c[1] == "1995-2009")
DEU_EARLY, DEU_LATE = ("deu", "1995-2009"), ("deu", "2010-2025")
DROP_CHECK = ("betabab_1260d", "qmj", "qmj_growth", "qmj_prof", "qmj_safety")
CONTRASTS = {"post-2009 minus 1995-2009": ("post-2009", "1995-2009", 301),
             "post-2009 minus pre-1995": ("post-2009", "pre-1995", 302)}
TOP_K = 30
HISTORY_DEU = "History (DEU 1995-2009)"
HISTORY_ALL = "History (three markets 1995-2009)"


@dataclass(frozen=True)
class Inputs:
    """Everything the v2 statistics read: metadata, open-period returns and the logged answers."""
    meta: dict[str, FactorMeta]
    groups: pd.Series            # factor -> publication group (None without a reference)
    side: pd.Series              # factor -> +1 long high values, -1 long low values
    returns: dict[tuple, pd.DataFrame]   # E1 cell -> monthly returns in that period
    realised: dict[tuple, pd.Series]     # E1 cell -> annualised Sharpe ratio
    preds: dict[tuple, pd.Series]        # (model or "avg", market, period) -> mean prediction
    e3: pd.DataFrame
    annual: dict[tuple, pd.Series]       # (factor, market) -> annual return in percent


def load_inputs(data_dir: Path, out: Path) -> Inputs:
    meta = read_meta(out / "factor_meta.csv")
    names = sorted(meta)
    panels = close_later_periods(load_panels(data_dir, countries=tuple(MARKETS)), Split())
    returns = {(m, p): panels[m][names].loc[PERIODS[p][0]:PERIODS[p][1]] for m, p in E1_CELLS}
    records = current_records(out / "calls.jsonl", e1_tasks(meta) + e3_tasks(meta))
    return Inputs(meta=meta, groups=pd.Series({n: pub_group(meta[n].year) for n in names}),
                  side=pd.Series({n: float(meta[n].sign) for n in names}), returns=returns,
                  realised={c: realised_sharpe(panels[c[0]][names], c[1]) for c in E1_CELLS},
                  preds=averaged_predictions(e1_frame(records)), e3=e3_frame(records),
                  annual={(f, m): annual_returns(panels[m][f]) for f in E3_FACTORS for m in MARKETS})


def other_markets_prior(realised, cell) -> pd.Series:
    """Mean realised Sharpe ratio of the same factor in the other two markets, same period."""
    return pd.concat([realised[o] for o in EARLY if o != cell], axis=1).mean(axis=1)


def pooled_history(realised) -> pd.Series:
    return pd.concat([realised[c] for c in EARLY], axis=1).mean(axis=1)


def e1_benchmarks(x: Inputs) -> dict:
    out = {}
    for i, cell in enumerate(E1_CELLS):
        real = x.realised[cell]
        kept = real.dropna().index
        row = {"Long side only": score(x.side, real, ci_seed=i),
               "Noise ceiling": split_half_ceiling(x.returns[cell]),
               "share_positive": float((real.dropna() > 0).mean()), "sd_real": float(real.std()),
               "partial_given_side": {SHORT[m]: partial_spearman(x.preds[(m, *cell)], real, x.side) for m in PRIORS},
               "sd_pred": {SHORT[m]: float(x.preds[(m, *cell)].reindex(kept).std()) for m in PRIORS}}
        if cell in EARLY:
            row[OTHER_MARKETS] = score(other_markets_prior(x.realised, cell), real, ci_seed=i)
        else:
            row[HISTORY_ALL] = score(pooled_history(x.realised), real, ci_seed=i)
        out[CELL_LABEL[cell]] = row
    return out


def history_tests(x: Inputs) -> dict:
    """Paired bootstrap: a prior's Spearman correlation in Germany 2010-2025 minus a history prior's."""
    real = x.realised[DEU_LATE]
    history = {HISTORY_DEU: x.realised[DEU_EARLY], HISTORY_ALL: pooled_history(x.realised)}
    return {SHORT[m]: {h: paired_bootstrap_diff((x.preds[(m, *DEU_LATE)], real), (prior, real), n_boot=N_BOOT, seed=11)
                       for h, prior in history.items()} for m in PRIORS}


def portfolios(x: Inputs) -> dict:
    out = {}
    for cell in E1_CELLS:
        ret, avg = x.returns[cell], x.preds[("avg", *cell)]
        row = {"all": annualised(sharpe(ret.mean(axis=1, skipna=True))), "n_all": int(ret.shape[1]),
               "top": top_k_sharpe(avg, ret, TOP_K), "bottom": top_k_sharpe(avg, ret, TOP_K, top=False)}
        if cell == DEU_LATE:
            row["top_history"] = top_k_sharpe(x.realised[DEU_EARLY], ret, TOP_K)
        out[CELL_LABEL[cell]] = row
    return out


def period_change(x: Inputs) -> dict:
    """Spearman correlation of the change in a model's German prediction with the change in realised."""
    d_real = x.realised[DEU_LATE] - x.realised[DEU_EARLY]
    return {SHORT[m]: spearman(x.preds[(m, *DEU_LATE)] - x.preds[(m, *DEU_EARLY)], d_real) for m in PRIORS}


def prior_similarity(x: Inputs) -> dict:
    """Mean Spearman correlation of a prior's 1995-2009 predictions between two markets; the same for
    realised Sharpe ratios."""
    pairs = list(combinations(EARLY, 2))
    out = {SHORT[m]: float(np.mean([spearman(x.preds[(m, *a)], x.preds[(m, *b)]) for a, b in pairs])) for m in PRIORS}
    out["Realised"] = float(np.mean([spearman(x.realised[a], x.realised[b]) for a, b in pairs]))
    return out


def h1_priors_v2(x: Inputs) -> dict[str, dict[tuple, pd.Series]]:
    priors = {SHORT[m]: {c: x.preds[(m, *c)] for c in EARLY} for m in PRIORS}
    priors[OTHER_MARKETS] = {c: other_markets_prior(x.realised, c) for c in EARLY}
    return priors


def publication_groups(x: Inputs) -> dict:
    """Within-group Spearman correlations for the three groups, the noise ceiling of each group, and
    permutation tests of post-2009 against each older group (pooled over the three markets)."""
    priors = h1_priors_v2(x)
    members = {g: x.groups[x.groups == g].index for g in PUB_GROUPS}
    rhos, ceiling = {}, {}
    for label, prior in priors.items():
        for c in EARLY:
            for g, idx in members.items():
                rhos[f"{label}|{CELL_LABEL[c]}|{g}"] = spearman(prior[c].reindex(idx), x.realised[c].reindex(idx))
        for g in PUB_GROUPS:
            rhos[f"{label}|Pooled|{g}"] = float(np.mean([rhos[f"{label}|{CELL_LABEL[c]}|{g}"] for c in EARLY]))
    for g, idx in members.items():
        for c in EARLY:
            ceiling[f"{CELL_LABEL[c]}|{g}"] = split_half_ceiling(x.returns[c][list(idx)])
        ceiling[f"Pooled|{g}"] = {"ceiling": float(np.mean([ceiling[f"{CELL_LABEL[c]}|{g}"]["ceiling"] for c in EARLY]))}
    tests = {}
    dated = x.groups.dropna()
    for key, (a, b, seed) in CONTRASTS.items():
        tests[key] = {label: permutation_test([(prior[c], x.realised[c]) for c in EARLY], dated, a, b,
                                              n_perm=N_PERM, seed=seed) for label, prior in priors.items()}
        for m, p in zip(SINGLE, holm([tests[key][m]["p_one_sided"] for m in SINGLE])):
            tests[key][m]["p_holm"] = p
    return {"rhos": rhos, "ceiling": ceiling, "tests": tests}


def lookahead_v1_contrast(x: Inputs) -> dict:
    """The v1 test (post-2009 against all older factors) and its control chosen after the results,
    on all factors and without the low-beta and quality-minus-junk factors, with Holm p-values."""
    out = {}
    for name, groups in (("all", x.groups), ("drop", x.groups.where(~x.groups.index.isin(DROP_CHECK)))):
        res = h1_tests(x.preds, x.realised, groups)
        rows = {label: {"gap": r["Pooled"], "minus_control": r.get("Pooled minus control")} for label, r in res.items()}
        for key in ("gap", "minus_control"):
            for m, p in zip(SINGLE, holm([rows[m][key]["p_one_sided"] for m in SINGLE])):
                rows[m][key]["p_holm"] = p
        out[name] = rows
    return out


def sample_end(meta: FactorMeta) -> int:
    return int(re.findall(r"\d{4}", meta.sample)[-1])


def composition(x: Inputs) -> dict:
    themes = sorted({m.cluster for m in x.meta.values()})
    out = {}
    for g in PUB_GROUPS:
        members = [x.meta[n] for n in x.groups[x.groups == g].index]
        counts = Counter(m.cluster for m in members)
        out[g] = {"n": len(members), "themes": {t: counts[t] for t in themes},
                  "median_sample_end": float(np.median([sample_end(m) for m in members])),
                  "share_long_high": float(np.mean([m.sign > 0 for m in members]))}
    return out


def _pearson(a: pd.Series, b: pd.Series) -> float:
    both = pd.concat([a, b], axis=1).dropna().to_numpy(float)
    return float(np.corrcoef(both.T)[0, 1]) if len(both) >= 5 else float("nan")


def e3_controls(x: Inputs) -> dict:
    pairs = list(combinations(MARKETS, 2))
    realised_r = [_pearson(x.annual[(f, a)], x.annual[(f, b)]) for f in E3_FACTORS for a, b in pairs]
    out = {"realised_cross_market_r": float(np.nanmean(realised_r)),
           "realised_cross_market_n": int(np.sum(~np.isnan(realised_r)))}
    for model, g in x.e3.groupby("model"):
        ans = {(f, m): h.set_index("year")["answer"] for (f, m), h in g.groupby(["factor", "market"])}
        excess = np.array([np.nanmean([excess_cross_fit(ans[(f, m)], x.annual[(f, m)], x.annual[(f, o)])
                                       for o in MARKETS if o != m]) if x.annual[(f, m)].notna().sum() >= 5
                           else np.nan for f in E3_FACTORS for m in MARKETS])
        gaps = np.array([difference_correlation(ans[(f, a)], ans[(f, b)], x.annual[(f, a)], x.annual[(f, b)])
                         for f in E3_FACTORS for a, b in pairs])
        excess, gaps = excess[~np.isnan(excess)], gaps[~np.isnan(gaps)]
        identical = sum(np.ptp((ans[(f, a)] - ans[(f, b)]).dropna().to_numpy()) == 0
                        for f in E3_FACTORS for a, b in pairs)
        out[SHORT[model]] = {
            "excess_mean": float(excess.mean()), "excess_n": int(len(excess)),
            "excess_wilcoxon_p": float(stats.wilcoxon(excess, alternative="greater").pvalue),
            "gap_mean": float(gaps.mean()), "gap_n": int(len(gaps)), "gap_share_pos": float((gaps > 0).mean()),
            "gap_wilcoxon_p": float(stats.wilcoxon(gaps, alternative="greater").pvalue),
            "identical_pairs": int(identical)}
    for m, p in zip(SINGLE, holm([out[m]["gap_wilcoxon_p"] for m in SINGLE])):
        out[m]["gap_p_holm"] = p
    return out


def headline_v2(r: dict, v1: dict) -> dict:
    cells = list(r["e1_benchmarks"])
    early = [CELL_LABEL[c] for c in EARLY]
    bench = r["e1_benchmarks"]
    pub = r["publication_groups"]["tests"]
    la = r["lookahead_v1"]
    return {
        "other_markets_rho": span(bench[c][OTHER_MARKETS]["rho"] for c in early),
        "ceiling": span(bench[c]["Noise ceiling"]["ceiling"] for c in cells),
        "ceiling_r_sd": span(bench[c]["Noise ceiling"]["r_sd"] for c in cells),
        "long_side_rho": span(bench[c]["Long side only"]["rho"] for c in cells),
        "partial_avg": span(bench[c]["partial_given_side"]["Model average"] for c in cells),
        "partial_single": span(bench[c]["partial_given_side"][m] for c in cells for m in SINGLE),
        "share_positive": span(bench[c]["share_positive"] for c in cells),
        "sd_pred": span(bench[c]["sd_pred"][m] for c in cells for m in SINGLE),
        "sd_real": span(bench[c]["sd_real"] for c in cells),
        "avg_rho_over_ceiling": span(v1["e1"][c]["Model average"]["rho"] / bench[c]["Noise ceiling"]["ceiling"]
                                     for c in cells),
        "portfolio_top": span(r["portfolios"][c]["top"] for c in cells),
        "portfolio_all": span(r["portfolios"][c]["all"] for c in cells),
        "portfolio_bottom": span(r["portfolios"][c]["bottom"] for c in cells),
        "period_change": span(r["period_change"][m] for m in SINGLE),
        "prior_similarity": span(r["prior_similarity"][m] for m in SINGLE),
        "pub_post_minus_mid": span(pub["post-2009 minus 1995-2009"][m]["diff"] for m in SINGLE),
        "pub_post_minus_pre": span(pub["post-2009 minus pre-1995"][m]["diff"] for m in SINGLE),
        "pub_post_minus_pre_p": span(pub["post-2009 minus pre-1995"][m]["p_one_sided"] for m in SINGLE),
        "pub_post_minus_mid_p": span(pub["post-2009 minus 1995-2009"][m]["p_one_sided"] for m in SINGLE),
        "mde80_v1_gap": span(la["all"][m]["gap"]["mde80"] for m in (*SINGLE, "Model average")),
        "mde80_post_minus_pre": span(pub["post-2009 minus pre-1995"][m]["mde80"] for m in (*SINGLE, "Model average")),
        "mde80_post_minus_mid": span(pub["post-2009 minus 1995-2009"][m]["mde80"] for m in (*SINGLE, "Model average")),
        "v1_gap_holm": span(la["all"][m]["gap"]["p_holm"] for m in SINGLE),
        "rel_all": span(la["all"][m]["minus_control"]["diff"] for m in SINGLE),
        "rel_all_holm": span(la["all"][m]["minus_control"]["p_holm"] for m in SINGLE),
        "rel_drop": span(la["drop"][m]["minus_control"]["diff"] for m in SINGLE),
        "rel_drop_p": span(la["drop"][m]["minus_control"]["p_one_sided"] for m in SINGLE),
        "rel_drop_holm": span(la["drop"][m]["minus_control"]["p_holm"] for m in SINGLE),
        "e3_excess": span(r["e3_controls"][m]["excess_mean"] for m in SINGLE),
        "e3_excess_p": span(r["e3_controls"][m]["excess_wilcoxon_p"] for m in SINGLE),
        "e3_gap": span(r["e3_controls"][m]["gap_mean"] for m in SINGLE),
        "e3_gap_p": span(r["e3_controls"][m]["gap_wilcoxon_p"] for m in SINGLE),
        "e3_gap_n": span(r["e3_controls"][m]["gap_n"] for m in SINGLE),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tables-only", action="store_true",
                    help="rewrite tables_v2.md and prompts_v2.md from an existing analysis_v2.json")
    args = ap.parse_args()
    v1 = json.loads((args.out / "analysis.json").read_text(encoding="utf-8"))
    meta = read_meta(args.out / "factor_meta.csv")
    if args.tables_only:
        result = json.loads((args.out / "analysis_v2.json").read_text(encoding="utf-8"))
        write_outputs_v2(result, v1, e1_tasks(meta), e3_tasks(meta), args.out)
        return
    if args.data_dir is None:
        ap.error("--data-dir is required unless --tables-only is given")
    x = load_inputs(args.data_dir, args.out)
    result = {"e1_benchmarks": e1_benchmarks(x), "history_tests": history_tests(x), "portfolios": portfolios(x),
              "top_k": TOP_K, "period_change": period_change(x), "prior_similarity": prior_similarity(x), "publication_groups": publication_groups(x),
              "lookahead_v1": lookahead_v1_contrast(x), "drop_check": list(DROP_CHECK),
              "composition": composition(x), "e3_controls": e3_controls(x)}
    result["headline"] = headline_v2(result, v1)
    (args.out / "analysis_v2.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_outputs_v2(result, v1, e1_tasks(meta), e3_tasks(meta), args.out)
    print(json.dumps(result["headline"], indent=1))


if __name__ == "__main__":
    main()
