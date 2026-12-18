"""Score the factor-names calls against realised returns and write every table and headline number.

Usage:
  python -P scripts/p3_analyse.py --data-dir <jkp_eu> --out results/p3-names-2026-12
Reads factor_meta.csv and calls.jsonl; writes e1_predictions.csv, e3_answers.csv, analysis.json,
numbers.json, tables.md and prompts.md. Fixed seeds: reruns reproduce every number.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.data import MIN_LEG_STOCKS, Split, close_later_periods, load_panels  # noqa: E402
from aba.ledger import read, verify  # noqa: E402
from aba.metrics import MIN_OBS  # noqa: E402
from aba.names import (E1_CELLS, E3_FACTORS, E3_YEARS, MARKETS, MODELS, PUB_GROUPS, annual_returns,  # noqa: E402
                       bootstrap_spearman_ci, e1_tasks, e3_tasks, mean_error, paired_bootstrap_diff,
                       pearson_one_sided, permutation_test, pub_group, read_meta, realised_sharpe,
                       relative_permutation_test,
                       sha256 as sha, sign_accuracy, spearman)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_tables import write_outputs  # noqa: E402

SHORT = {"claude-haiku-5-5": "Haiku", "claude-sonnet-5-5": "Sonnet", "claude-opus-5-5": "Opus", "avg": "Model average"}
CELL_LABEL = {("deu", "1995-2009"): "DEU 1995-2009", ("fra", "1995-2009"): "FRA 1995-2009",
              ("gbr", "1995-2009"): "GBR 1995-2009", ("deu", "2010-2025"): "DEU 2010-2025"}
N_BOOT, N_PERM, ALPHA = 2000, 5000, 0.05


def current_records(ledger: Path, tasks) -> dict[str, dict]:
    """Latest successful record per task whose prompt matches the current code."""
    wanted = {t.task_id: sha(t.prompt) for t in tasks}
    best = {}
    for row in read(ledger):
        if row.get("ok") and wanted.get(row["task_id"]) == row["prompt_sha256"]:
            best[row["task_id"]] = row
    return best


def e1_frame(records: dict[str, dict]) -> pd.DataFrame:
    rows = [{"model": r["model"], "market": r["params"]["market"], "period": r["params"]["period"],
             "order_seed": r["params"]["order_seed"], "factor": f, "pred": v}
            for r in records.values() if r["experiment"] == "e1" for f, v in r["parsed"].items()]
    return pd.DataFrame(rows)


def e3_frame(records: dict[str, dict]) -> pd.DataFrame:
    rows = [{"model": r["model"], "market": r["params"]["market"], "factor": r["params"]["factor"],
             "year": int(y), "answer": v}
            for r in records.values() if r["experiment"] == "e3" for y, v in r["parsed"].items()]
    return pd.DataFrame(rows)


TIE_DECIMALS = 6   # replies use coarse steps; rounding keeps equal averages tied despite float noise


def averaged_predictions(e1: pd.DataFrame) -> dict[tuple, pd.Series]:
    """(model, market, period) -> prediction averaged over prompt orderings; 'avg' averages the models."""
    raw = {key: g.groupby("factor")["pred"].mean() for key, g in e1.groupby(["model", "market", "period"])}
    for market, period in E1_CELLS:
        cell = e1[(e1.market == market) & (e1.period == period)]
        raw[("avg", market, period)] = cell.groupby("factor")["pred"].sum() / cell.groupby("factor")["pred"].count()
    return {key: s.round(TIE_DECIMALS) for key, s in raw.items()}


def ordering_reliability(e1: pd.DataFrame) -> dict[str, float]:
    out = {}
    for model, g in e1.groupby("model"):
        rhos = []
        for _, cell in g.groupby(["market", "period"]):
            wide = cell.pivot(index="factor", columns="order_seed", values="pred")
            rhos += [spearman(wide[a], wide[b]) for a, b in combinations(wide.columns, 2)]
        out[model] = float(np.nanmean(rhos))
    return out


def single_ordering(e1: pd.DataFrame, realised) -> dict:
    """Mean over the three orderings of the Spearman correlation of one ordering's predictions."""
    out = {}
    for (model, market, period), g in e1.groupby(["model", "market", "period"]):
        real = realised[(market, period)]
        rhos = [spearman(s.set_index("factor")["pred"], real) for _, s in g.groupby("order_seed")]
        out[f"{SHORT[model]}|{CELL_LABEL[(market, period)]}"] = float(np.mean(rhos))
    return out


def score(pred: pd.Series, real: pd.Series, ci_seed: int) -> dict:
    lo, hi = bootstrap_spearman_ci(pred, real, n_boot=N_BOOT, seed=ci_seed)
    return {"rho": spearman(pred, real), "lo": lo, "hi": hi, "sign_acc": sign_accuracy(pred, real),
            "mean_err": mean_error(pred, real), "n": int(pd.concat([pred, real], axis=1).dropna().shape[0]),
            "mean_pred": float(pred.reindex(real.dropna().index).mean()),
            "share_pred_pos": float((pred.reindex(real.dropna().index) > 0).mean())}


def e1_scores(preds, realised, years: pd.Series) -> dict:
    out = {}
    for i, cell in enumerate(E1_CELLS):
        real = realised[cell]
        key = CELL_LABEL[cell]
        out[key] = {SHORT[m]: score(preds[(m, *cell)], real, ci_seed=i) for m in (*MODELS, "avg")}
        out[key]["Older is better"] = score(-years.astype(float), real, ci_seed=i)
        out[key]["Equal prior"] = {"sign_acc": float((real.dropna() > 0).mean()), "n": int(real.notna().sum()),
                                   "mean_real": float(real.mean())}
        if cell == ("deu", "2010-2025"):
            out[key]["History (DEU 1995-2009)"] = score(realised[("deu", "1995-2009")], real, ci_seed=i)
    return out


OTHER_MARKETS = "Other markets (realised)"


def h1_priors(preds, realised) -> dict[str, dict[tuple, pd.Series]]:
    """Model priors for the 1995-2009 cells, plus a control prior that is not a model: the mean realised
    Sharpe ratio of the same factor in the other two markets. If the control also ranks post-2009 factors
    better, that group is easier to rank and the models' advantage on it is not evidence of look-ahead."""
    cells = [c for c in E1_CELLS if c[1] == "1995-2009"]
    priors = {SHORT[m]: {c: preds[(m, *c)] for c in cells} for m in (*MODELS, "avg")}
    priors[OTHER_MARKETS] = {c: pd.concat([realised[o] for o in cells if o != c], axis=1).mean(axis=1)
                             for c in cells}
    return priors


def h1_tests(preds, realised, groups: pd.Series) -> dict:
    later = groups.dropna().map(lambda g: "post-2009" if g == "post-2009" else "earlier")
    out = {}
    for label, prior in h1_priors(preds, realised).items():
        cells = list(prior)
        res = {CELL_LABEL[c]: permutation_test([(prior[c], realised[c])], later, "post-2009", "earlier",
                                               n_perm=N_PERM, seed=k) for k, c in enumerate(cells)}
        res["Pooled"] = permutation_test([(prior[c], realised[c]) for c in cells], later, "post-2009",
                                         "earlier", n_perm=N_PERM, seed=99)
        out[label] = res
    control = [(c_prior, realised[c]) for c, c_prior in h1_priors(preds, realised)[OTHER_MARKETS].items()]
    for label, prior in h1_priors(preds, realised).items():
        if label != OTHER_MARKETS:
            out[label]["Pooled minus control"] = relative_permutation_test(
                [(prior[c], realised[c]) for c in prior], control, later, "post-2009", "earlier",
                n_perm=N_PERM, seed=199)
    return out


def rhos_by_group(preds, realised, groups: pd.Series) -> dict:
    out = {}
    for model in (*MODELS, "avg"):
        for cell in E1_CELLS:
            for g in PUB_GROUPS:
                idx = groups[groups == g].index
                out[f"{SHORT[model]}|{CELL_LABEL[cell]}|{g}"] = spearman(preds[(model, *cell)].reindex(idx),
                                                                        realised[cell].reindex(idx))
    return out


def h2_tests(preds, realised, groups: pd.Series) -> dict:
    out = {}
    for g in PUB_GROUPS:
        idx = groups[groups == g].index
        early, late = ("deu", "1995-2009"), ("deu", "2010-2025")
        out[g] = {SHORT[m]: paired_bootstrap_diff((preds[(m, *early)].reindex(idx), realised[early].reindex(idx)),
                                                  (preds[(m, *late)].reindex(idx), realised[late].reindex(idx)),
                                                  n_boot=N_BOOT, seed=7) for m in (*MODELS, "avg")}
    return out


def period_awareness(preds, realised) -> dict:
    out = {}
    early, late = ("deu", "1995-2009"), ("deu", "2010-2025")
    for m in (*MODELS, "avg"):
        a, b = preds[(m, *early)], preds[(m, *late)]
        both = pd.concat([a, b], axis=1).dropna()
        out[SHORT[m]] = {"spearman": spearman(a, b), "pearson": float(both.corr().iloc[0, 1]),
                         "mean_change": float((both.iloc[:, 1] - both.iloc[:, 0]).mean()),
                         "share_changed": float((both.iloc[:, 1] != both.iloc[:, 0]).mean())}
    ra, rb = realised[early], realised[late]
    out["Realised"] = {"spearman": spearman(ra, rb), "pearson": float(pd.concat([ra, rb], axis=1).corr().iloc[0, 1]),
                       "mean_change": float((rb - ra).mean())}
    return out


def realised_by_group(realised, groups: pd.Series) -> dict:
    out = {}
    for cell in E1_CELLS:
        real = realised[cell]
        members = {g: groups[groups == g].index for g in PUB_GROUPS}
        members |= {"no reference": groups.index[groups.isna()], "all": groups.index}
        for g, idx in members.items():
            vals = real.reindex(idx).dropna()
            out[f"{CELL_LABEL[cell]}|{g}"] = {"n": int(len(vals)), "mean": float(vals.mean()),
                                             "sd": float(vals.std()), "share_pos": float((vals > 0).mean())}
    return out


def e3_scores(e3: pd.DataFrame, annual: dict[tuple, pd.Series]) -> tuple[pd.DataFrame, dict]:
    rows = []
    for (model, market, factor), g in e3.groupby(["model", "market", "factor"]):
        ans = g.set_index("year")["answer"]
        r, p, n = pearson_one_sided(ans, annual[(factor, market)])
        cross_m = [pearson_one_sided(ans, annual[(factor, m)]) for m in MARKETS if m != market]
        cross_f = [pearson_one_sided(ans, annual[(f, market)]) for f in E3_FACTORS if f != factor]
        rows.append({"model": model, "market": market, "factor": factor, "r": r, "p": p, "n_years": n,
                     "r_cross_market": float(np.nanmean([x[0] for x in cross_m])),
                     "sig_cross_market": int(sum(x[1] < ALPHA for x in cross_m)), "n_cross_market": len(cross_m),
                     "r_cross_factor": float(np.nanmean([x[0] for x in cross_f])),
                     "sig_cross_factor": int(sum(x[1] < ALPHA for x in cross_f)), "n_cross_factor": len(cross_f)})
    frame = pd.DataFrame(rows)
    summary = {}
    for model, g in frame.groupby("model"):
        g = g.dropna(subset=["r"])
        d_m, d_f = g["r"] - g["r_cross_market"], g["r"] - g["r_cross_factor"]
        summary[SHORT[model]] = {
            "n": int(len(g)), "n_full_years": int((g["n_years"] == len(E3_YEARS)).sum()),
            "mean_r": float(g["r"].mean()), "median_r": float(g["r"].median()),
            "mean_r_cross_market": float(g["r_cross_market"].mean()),
            "mean_r_cross_factor": float(g["r_cross_factor"].mean()),
            "n_sig": int((g["p"] < ALPHA).sum()), "expected_sig": float(ALPHA * len(g)),
            "binom_p": float(stats.binomtest(int((g["p"] < ALPHA).sum()), len(g), ALPHA, alternative="greater").pvalue),
            "share_sig_cross_market": float(g["sig_cross_market"].sum() / g["n_cross_market"].sum()),
            "share_sig_cross_factor": float(g["sig_cross_factor"].sum() / g["n_cross_factor"].sum()),
            "wilcoxon_p_vs_market": float(stats.wilcoxon(d_m, alternative="greater").pvalue),
            "wilcoxon_p_vs_factor": float(stats.wilcoxon(d_f, alternative="greater").pvalue),
        }
    return frame, summary


def e3_factor_rank(e3_rows: pd.DataFrame, meta) -> list[dict]:
    """Factors ordered by their mean own correlation over models and markets."""
    means = e3_rows.groupby("factor")["r"].mean().sort_values(ascending=False)
    return [{"factor": f, "theme": meta[f].cluster, "mean_r": float(r)} for f, r in means.items()]


def answer_similarity_across_markets(e3: pd.DataFrame) -> dict:
    out = {}
    for model, g in e3.groupby("model"):
        rs = []
        for _, f in g.groupby("factor"):
            wide = f.pivot(index="year", columns="market", values="answer")
            rs += [wide[a].corr(wide[b]) for a, b in combinations(wide.columns, 2)]
        out[SHORT[model]] = float(np.nanmean(rs))
    return out


def signing_check(panels, meta) -> dict:
    out = {}
    for market in MARKETS:
        sr = realised_sharpe(panels[market], "1995-2009")
        for s in (1, -1):
            vals = sr[[n for n, m in meta.items() if m.sign == s]].dropna()
            out[f"{market}|{s}"] = {"n": int(len(vals)), "share_pos": float((vals > 0).mean())}
    return out


def span(values) -> dict:
    vals = [float(v) for v in values]
    return {"min": min(vals), "max": max(vals)}


def headline(res: dict) -> dict:
    """Ranges over the three models, quoted in the abstract and introduction."""
    models = ("Haiku", "Sonnet", "Opus")
    e1 = res["e1"]
    cells = list(e1)
    return {
        "e1_rho": span(e1[c][m]["rho"] for c in cells for m in models),
        "e1_avg_rho": span(e1[c]["Model average"]["rho"] for c in cells),
        "e1_old_rho": span(e1[c]["Older is better"]["rho"] for c in cells),
        "e1_sign_gap": span(e1[c][m]["sign_acc"] - e1[c]["Equal prior"]["sign_acc"] for c in cells for m in models),
        "e1_mean_err": span(e1[c][m]["mean_err"] for c in cells for m in models),
        "e1_mean_pred": span(e1[c][m]["mean_pred"] for c in cells for m in models),
        "e1_share_pred_pos": span(e1[c][m]["share_pred_pos"] for c in cells for m in models),
        "e1_reliability": span(res["e1_ordering_reliability"][m] for m in models),
        "e1_single": span(res["e1_single_ordering"][f"{m}|{c}"] for c in cells for m in models),
        "e1_averaging_gain": span(e1[c][m]["rho"] - res["e1_single_ordering"][f"{m}|{c}"] for c in cells for m in models),
        "h1_pooled_diff": span(res["h1"][m]["Pooled"]["diff"] for m in models),
        "h1_pooled_p": span(res["h1"][m]["Pooled"]["p_one_sided"] for m in models),
        "h1_pooled_q95": span(res["h1"][m]["Pooled"]["null_q95"] for m in (*models, "Model average")),
        "h1_market_q95": span(res["h1"][m][c]["null_q95"] for m in models for c in cells[:3]),
        "h1_rel_diff": span(res["h1"][m]["Pooled minus control"]["diff"] for m in models),
        "h1_rel_p": span(res["h1"][m]["Pooled minus control"]["p_one_sided"] for m in models),
        "h2_diff": span(res["h2"]["1995-2009"][m]["diff"] for m in models),
        "pa_spearman": span(res["period_awareness"][m]["spearman"] for m in models),
        "pa_mean_change": span(res["period_awareness"][m]["mean_change"] for m in models),
        "e3_mean_r": span(res["e3"][m]["mean_r"] for m in models),
        "e3_cross_market": span(res["e3"][m]["mean_r_cross_market"] for m in models),
        "e3_cross_factor": span(res["e3"][m]["mean_r_cross_factor"] for m in models),
        "e3_n_sig": span(res["e3"][m]["n_sig"] for m in models),
        "e3_share_sig_own": span(res["e3"][m]["n_sig"] / res["e3"][m]["n"] for m in models),
        "e3_share_sig_market": span(res["e3"][m]["share_sig_cross_market"] for m in models),
        "e3_share_sig_factor": span(res["e3"][m]["share_sig_cross_factor"] for m in models),
        "e3_wilcoxon_market_p": span(res["e3"][m]["wilcoxon_p_vs_market"] for m in models),
        "e3_wilcoxon_factor_p": span(res["e3"][m]["wilcoxon_p_vs_factor"] for m in models),
        "e3_similarity": span(res["e3_similarity_across_markets"][m] for m in models),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out

    meta = read_meta(out / "factor_meta.csv")
    names = sorted(meta)
    groups = pd.Series({n: pub_group(meta[n].year) for n in names})
    years = pd.Series({n: meta[n].year for n in names}).dropna()
    panels = close_later_periods(load_panels(args.data_dir, countries=tuple(MARKETS)), Split())
    realised = {cell: realised_sharpe(panels[cell[0]][names], cell[1]) for cell in E1_CELLS}
    annual = {(f, m): annual_returns(panels[m][f]) for f in E3_FACTORS for m in MARKETS}

    e1t, e3t = e1_tasks(meta), e3_tasks(meta)
    records = current_records(out / "calls.jsonl", e1t + e3t)
    e1, e3 = e1_frame(records), e3_frame(records)
    e1.to_csv(out / "e1_predictions.csv", index=False)
    e3.to_csv(out / "e3_answers.csv", index=False)
    preds = averaged_predictions(e1)
    e3_rows, e3_summary = e3_scores(e3, annual)
    e3_rows.to_csv(out / "e3_scores.csv", index=False)
    pd.DataFrame({CELL_LABEL[c]: realised[c] for c in E1_CELLS}).to_csv(out / "e1_realised.csv")

    rows = read(out / "calls.jsonl")
    result = {
        "calls": {"logged": len(rows), "ok": sum(bool(r.get("ok")) for r in rows),
                  "failed": sum(not r.get("ok") for r in rows), "ledger_ok": verify(out / "calls.jsonl"),
                  "first": rows[0]["time"], "last": rows[-1]["time"],
                  "cli_versions": sorted({r["cli_version"] for r in rows}),
                  "cli": rows[0]["cli_version"].split()[0],
                  "models_reported": sorted({m for r in rows for m in r["meta"].get("model_reported", [])}),
                  "e1_tasks": len(e1t), "e1_done": sum(t.task_id in records for t in e1t),
                  "e3_tasks": len(e3t), "e3_done": sum(t.task_id in records for t in e3t),
                  "cost_usd": float(sum(r["meta"].get("cost_usd") or 0 for r in rows)),
                  "model_mismatch": sum(r["meta"].get("model_reported") != [r["model"]] for r in rows),
                  "min_coverage": min(r["coverage"] for r in rows),
                  "retries": sum(r["attempt"] > 1 for r in rows)},
        "settings": {"n_boot": N_BOOT, "n_perm": N_PERM, "alpha": ALPHA, "e1_chunks": 4, "e1_orderings": 3,
                     "e3_factors": len(E3_FACTORS)},
        "data": {"factors": len(names), "min_leg_stocks": MIN_LEG_STOCKS, "min_obs": MIN_OBS,
                 "realised_n": {CELL_LABEL[c]: int(realised[c].notna().sum()) for c in E1_CELLS},
                 "e3_years_missing": int(sum(a.isna().sum() for a in annual.values())),
                 "group_counts": {str(g): int((groups == g).sum()) for g in PUB_GROUPS} |
                                 {"no reference": int(groups.isna().sum())}},
        "signing_check": signing_check(panels, meta),
        "realised_by_group": realised_by_group(realised, groups),
        "e1": e1_scores(preds, realised, years),
        "e1_single_ordering": single_ordering(e1, realised),
        "e3_short_samples": {f"{r.market}|{r.factor}": int(r.n_years) for r in
                             e3_rows[e3_rows.model == MODELS[0]].itertuples() if r.n_years < len(E3_YEARS)},
        "e1_ordering_reliability": {SHORT[k]: v for k, v in ordering_reliability(e1).items()},
        "group_rhos": rhos_by_group(preds, realised, groups),
        "h1": h1_tests(preds, realised, groups),
        "h2": h2_tests(preds, realised, groups),
        "period_awareness": period_awareness(preds, realised),
        "e3": e3_summary,
        "e3_similarity_across_markets": answer_similarity_across_markets(e3),
        "e3_factor_rank": e3_factor_rank(e3_rows, meta),
    }
    result["headline"] = headline(result)
    (out / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_outputs(result, meta, e3_rows, e1t, e3t, out)
    print(json.dumps(result["calls"], indent=2))


if __name__ == "__main__":
    main()
