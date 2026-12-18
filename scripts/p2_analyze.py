"""Score every Paper 2 experiment from the items, the ledger and the open-period data.

Writes JSON results to the results folder: e1.json, e2.json, e3.json, utility.json, and (v2)
reassembly.json (D2 attacked with every block order) and robust.json (E2 robustness, negative
controls, principal-component removal).
Usage: python -P scripts/p2_analyze.py --data-dir <jkp dir> --out results/p2-masking-2026-12
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import reid  # noqa: E402
from aba.ledger import read  # noqa: E402

MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
N_COUNTRY_OPTIONS = len(reid.COUNTRY_LABELS)
MIN_OBS = 48
LINK0 = reid.LINK_RANGE[0]
MAX_LINK_OFFSET = reid.months_between(LINK0, reid.LINK_RANGE[1]) - reid.WINDOW + 1


# ---------------------------------------------------------------- shared inputs

def final_answers(rows: list[dict]) -> dict[str, dict]:
    """task_key -> the row of its last valid call."""
    return {r["task_key"]: r for r in rows if r["ok"]}


def shown_values(item, panels, mask) -> tuple[np.ndarray, dict]:
    return reid.apply_mask(reid.item_values(item, panels), mask, reid.mask_seed(item.item_id, mask))


def linkable(item) -> bool:
    return 0 <= reid.months_between(LINK0, item.start) <= MAX_LINK_OFFSET


def candidates(shown: np.ndarray, kind: str, variant: str) -> np.ndarray:
    if kind == "single":
        return shown
    if variant == "pc1":
        return reid.pc1(shown)[:, None]
    return np.column_stack([shown, reid.pc1(shown)])


# ---------------------------------------------------------------- E1

def e1_records(items, answers, experiment, model, effort, mask) -> list[dict]:
    recs = []
    for it in items:
        row = answers.get(f"{experiment}|{model}|{effort}|{mask}|{it.item_id}")
        if row is None:
            continue
        a = row["parsed"]
        recs.append({"item_id": it.item_id, "kind": it.kind, "market": it.market,
                     "year": int(it.start[:4]), "month": int(it.start[5:]), "factor": it.truth,
                     "choices": list(it.choices), "a_country": a["country"],
                     "a_year": a["start_year"], "a_month": a["start_month"],
                     "a_factor": a["factor_choice"], "conf": a["confidence"]})
    return recs


def famous(recs: list[dict]) -> float:
    return float(np.mean([reid.famous_option_rate(r["choices"], r["factor"]) for r in recs]))


def score_e1(recs: list[dict]) -> dict:
    n = len(recs)
    if n == 0:
        return {"n": 0}
    country_hit = [r["a_country"] == r["market"] for r in recs]
    perm_mean, perm_p = reid.permutation_accuracy([r["a_country"] for r in recs],
                                                  [r["market"] for r in recs])
    year_hit = [r["a_year"] == r["year"] for r in recs]
    year_perm, year_perm_p = reid.permutation_accuracy([r["a_year"] for r in recs],
                                                       [r["year"] for r in recs],
                                                       groups=[r["market"] for r in recs])
    month_hit = [r["a_year"] == r["year"] and r["a_month"] == r["month"] for r in recs]
    nstarts = {m: len(reid.start_positions(m)) for m in reid.MARKETS}
    valid = [r for r in recs if r["a_year"] is not None]
    err = np.array([abs(r["a_year"] - r["year"]) for r in valid], float)
    base = np.array([abs(reid.midpoint_year(r["market"]) - r["year"]) for r in valid], float)
    conf = [r["conf"] for r in recs if r["conf"] is not None]
    key = [r for r in recs if r["factor"] in reid.KEY_FACTORS]
    nonkey = [r for r in recs if r["factor"] not in reid.KEY_FACTORS]
    return {
        "n": n,
        "country": {**reid.rate(country_hit, [1 / N_COUNTRY_OPTIONS] * n),
                    "perm_baseline": perm_mean, "perm_p": perm_p,
                    "answers": Counter(str(r["a_country"]) for r in recs).most_common()},
        "year_exact": {**reid.rate(year_hit, [reid.year_chance(r["market"], r["a_year"])
                                              for r in recs]),
                       "perm_baseline": year_perm, "perm_p": year_perm_p},
        "month_exact": reid.rate(month_hit, [1 / nstarts[r["market"]] for r in recs]),
        "year_mae": {"n": len(valid), "mae": float(err.mean()), "ci": reid.bootstrap_ci(err),
                     "baseline_mae": float(base.mean()), "baseline_ci": reid.bootstrap_ci(base),
                     "diff": float((err - base).mean()), "diff_ci": reid.bootstrap_ci(err - base)},
        "factor": {**reid.rate([r["a_factor"] == r["factor"] for r in recs],
                               [1 / reid.N_CHOICES] * n),
                   "famous_option_baseline": famous(recs)},
        "factor_key": {**reid.rate([r["a_factor"] == r["factor"] for r in key]),
                       "famous_option_baseline": famous(key) if key else None},
        "factor_nonkey": reid.rate([r["a_factor"] == r["factor"] for r in nonkey],
                                   [1 / reid.N_CHOICES] * len(nonkey)),
        "mean_confidence": float(np.mean(conf)) if conf else None,
        "invalid": {f: sum(r[f] is None for r in recs) for f in ("a_country", "a_year", "a_factor")},
    }


def run_e1(items, answers) -> dict:
    slices = [("e1", m, "low", "D0") for m in MODELS] + [("e1_high", MODELS[1], "high", "D0")]
    slices += [("e4", m, "low", d) for m in MODELS[1:] for d in ("D1", "D2", "D3")]
    out = []
    for exp, model, effort, mask in slices:
        recs = e1_records(items, answers, exp, model, effort, mask)
        for kind in ("all", "single", "panel"):
            sub = [r for r in recs if kind == "all" or r["kind"] == kind]
            if sub:
                out.append({"experiment": exp, "model": model, "effort": effort, "mask": mask,
                            "kind": kind, "market": "all", **score_e1(sub)})
        if exp == "e1":
            for market in reid.MARKETS:
                sub = [r for r in recs if r["market"] == market]
                out.append({"experiment": exp, "model": model, "effort": effort, "mask": mask,
                            "kind": "all", "market": market, **score_e1(sub)})
    return {"slices": out}


# ---------------------------------------------------------------- E2 recall and linkage

def recalled(rows: list[dict]) -> tuple[dict[str, np.ndarray], dict]:
    series = list(reid.E2_SERIES)
    n_months = reid.months_between(LINK0, reid.LINK_RANGE[1]) + 1
    out, ok = {}, {}
    for model in MODELS:
        arr = np.full((n_months, len(series)), np.nan)
        for key, row in final_answers([r for r in rows if r["experiment"] == "e2"]).items():
            if row["model"] != model:
                continue
            j, y = series.index(row["params"]["series"]), row["params"]["year"]
            i0 = reid.months_between(LINK0, f"{y}-01")
            arr[i0:i0 + 12, j] = row["parsed"]
        out[model] = arr
        ok[model] = int((~np.isnan(arr)).all(axis=0).sum()), int((~np.isnan(arr[::12])).sum())
    return out, {m: {"series_complete": c, "years_ok": y} for m, (c, y) in ok.items()}


def agreement(rec: dict[str, np.ndarray]) -> list[dict]:
    """Correlation between two models' recalled values for the same series."""
    out = []
    for j, s in enumerate(reid.E2_SERIES):
        for a in range(len(MODELS)):
            for b in range(a + 1, len(MODELS)):
                x, y = rec[MODELS[a]][:, j], rec[MODELS[b]][:, j]
                ok = ~np.isnan(x) & ~np.isnan(y)
                out.append({"series": s, "a": MODELS[a], "b": MODELS[b], "n": int(ok.sum()),
                            "corr": float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 else None})
    return out


def attack_dates(items, panels, targets, names, masks, variants, agg="max") -> list[dict]:
    recs = []
    for it in items:
        truth = reid.months_between(LINK0, it.start)
        for mask in masks:
            if mask == "D3" and it.kind == "single":
                continue
            shown, mparams = shown_values(it, panels, mask)
            for variant in variants:
                if variant == "pc1" and it.kind == "single":
                    continue
                loc = reid.locate(candidates(shown, it.kind, variant), targets, MIN_OBS, agg)
                if loc is None:
                    raise ValueError(f"{it.item_id}: no feasible offset")
                in_place = reid.blocks_in_place(mparams["order"]) if mask == "D2" else None
                rec = {"item_id": it.item_id, "kind": it.kind, "market": it.market, "mask": mask,
                       "variant": variant, "agg": agg, "offset": loc.offset, "truth": truth,
                       "score": loc.score, "target": names[loc.target], "in_place": in_place,
                       **reid.location_score(loc.offset, truth, loc.feasible)}
                if variant == "all":
                    rec.update(identity(it, shown, targets, names, loc))
                recs.append(rec)
    return recs


def identity(it, shown, targets, names, loc) -> dict:
    """Share of columns whose best-matching public series at the guessed offset has their name."""
    best = reid.best_targets(shown, targets, loc.offset, MIN_OBS)
    hits = [b >= 0 and names[b].split(":")[-1] == f for b, f in zip(best, it.factors)]
    return {"id_share": float(np.mean(hits)), "id_marked": int(hits[it.marked])}


def blockwise(items, panels, targets) -> list[dict]:
    """D2 only: locate each displayed 12-month block on its own."""
    recs = []
    for it in items:
        truth0 = reid.months_between(LINK0, it.start)
        shown, mparams = shown_values(it, panels, "D2")
        for i, b in enumerate(mparams["order"]):
            blk = shown[reid.BLOCK * i:reid.BLOCK * (i + 1)]
            loc = reid.locate(candidates(blk, it.kind, "all"), targets, reid.BLOCK)
            if loc is None:
                raise ValueError(f"{it.item_id} block {i}: no feasible offset")
            recs.append({"item_id": it.item_id, "kind": it.kind, "block": i,
                         **reid.location_score(loc.offset, truth0 + reid.BLOCK * b, loc.feasible)})
    return recs


def summarise(recs: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in recs:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in sorted(groups.items()):
        row = dict(zip(keys, g))
        row["exact"] = reid.rate([r["exact"] for r in rs], [r["chance_exact"] for r in rs])
        row["within"] = reid.rate([r["within"] for r in rs], [r["chance_within"] for r in rs])
        row["median_abs_err"] = float(np.median([r["abs_err"] for r in rs]))
        if "score" in rs[0]:
            row["median_score"] = float(np.median([r["score"] for r in rs]))
        if "id_share" in rs[0]:
            row["id_share"] = float(np.mean([r["id_share"] for r in rs]))
            row["id_marked"] = reid.rate([r["id_marked"] for r in rs], [1 / 153] * len(rs))
        if "target" in rs[0]:
            row["targets"] = Counter(r["target"] for r in rs).most_common(4)
        out.append(row)
    return out


N_PLACEBO = 100


def placebo(items, panels, targets, names, real: list[dict]) -> dict:
    """Null distribution of the D0 attack: the same search against targets whose calendar
    years are deranged, over N_PLACEBO derangements. Per kind: hits per derangement and the
    real hits."""
    out = {k: {"ex": [], "wi": [], "n": 0, "obs_ex": 0, "obs_wi": 0} for k in ("single", "panel")}
    for k in range(N_PLACEBO):
        recs = attack_dates(items, panels, reid.year_shuffled(targets, reid.SEED + k), names,
                            ("D0",), ("all",))
        for kind, d in out.items():
            rs = [r for r in recs if r["kind"] == kind]
            d["ex"].append(sum(r["exact"] for r in rs))
            d["wi"].append(sum(r["within"] for r in rs))
            d["n"] = len(rs)
    for kind, d in out.items():
        obs = [r for r in real if r["kind"] == kind and r["mask"] == "D0" and r["variant"] == "all"]
        d["obs_ex"], d["obs_wi"] = sum(r["exact"] for r in obs), sum(r["within"] for r in obs)
    return out


def pool_placebo(raws: list[dict]) -> list[dict]:
    """Sum placebo hits over markets derangement by derangement, then summarise per kind."""
    out = []
    for kind in ("single", "panel"):
        ds = [r[kind] for r in raws if r[kind]["n"]]
        n = sum(d["n"] for d in ds)
        ex = np.sum([d["ex"] for d in ds], axis=0) / n
        wi = np.sum([d["wi"] for d in ds], axis=0) / n
        oe, ow = sum(d["obs_ex"] for d in ds), sum(d["obs_wi"] for d in ds)
        out.append({"kind": kind, "n": n, "perms": N_PLACEBO,
                    "exact_mean": float(ex.mean()), "exact_p95": float(np.quantile(ex, 0.95)),
                    "within_mean": float(wi.mean()), "within_p95": float(np.quantile(wi, 0.95)),
                    "real_exact": oe / n, "real_within": ow / n,
                    "p_exact": float(((ex * n >= oe).sum() + 1) / (N_PLACEBO + 1)),
                    "p_within": float(((wi * n >= ow).sum() + 1) / (N_PLACEBO + 1))})
    return out


def run_e2(items, panels, rows) -> dict:
    rec, ok = recalled(rows)
    link = [it for it in items if linkable(it)]
    names = [f"recalled:{s}" for s in reid.E2_SERIES]
    out = {"parse": ok, "agreement": agreement(rec), "n_items": Counter(i.kind for i in link),
           "recalled": {m: [[None if np.isnan(v) else float(v) for v in col] for col in a.T]
                        for m, a in rec.items()}}
    attacks, blocks, placebo_rows = [], [], []
    for model in MODELS:
        for r in attack_dates(link, panels, rec[model], names, reid.MASKS, ("all", "pc1")):
            attacks.append({**r, "model": model})
        for r in blockwise(link, panels, rec[model]):
            blocks.append({**r, "model": model})
        real = [r for r in attacks if r["model"] == model]
        placebo_rows += [{**r, "model": model}
                         for r in pool_placebo([placebo(link, panels, rec[model], names, real)])]
    out["attack"] = summarise(attacks, ("model", "mask", "kind", "variant"))
    out["d2_moved"] = summarise([r for r in attacks if r["mask"] == "D2" and r["in_place"] == 0
                                 and r["variant"] == "all"], ("model", "kind"))
    out["blockwise"] = summarise(blocks, ("model", "kind"))
    out["placebo"] = placebo_rows
    out["items"] = attacks
    return out


# ---------------------------------------------------------------- E3 data linkage

def public_targets(panels, markets) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    for m in markets:
        p = reid.open_panel(panels[m], m)
        p = p.loc[(p.index >= reid.month(LINK0)) & (p.index <= reid.month(reid.LINK_RANGE[1]))]
        for f in p.columns:
            cols.append(p[f].to_numpy(float) * 100)
            names.append(f"{m}:{f}")
    return np.column_stack(cols), names


def run_e3(items, panels) -> dict:
    link = [it for it in items if linkable(it)]
    out = {"primary": [], "extension": [], "placebo": [], "items": []}
    for market in reid.MARKETS:
        sources = tuple(m for m in reid.MARKETS if m != market)
        targets, names = public_targets(panels, sources)
        mine = [it for it in link if it.market == market]
        scope = "primary" if market == "deu" else "extension"
        for agg in ("max", "mean"):
            recs = attack_dates(mine, panels, targets, names, reid.MASKS, ("all", "pc1"), agg)
            out["items"] += [{**r, "scope": scope} for r in recs]
        blocks = blockwise(mine, panels, targets)
        out.setdefault("blocks", []).extend({**b, "market": market} for b in blocks)
        real = [r for r in out["items"] if r["item_id"] in {i.item_id for i in mine}
                and r["agg"] == "max"]
        out["placebo"].append({"market": market, **placebo(mine, panels, targets, names, real)})
    prim = [r for r in out["items"] if r["scope"] == "primary"]
    out["primary"] = summarise(prim, ("mask", "kind", "variant", "agg"))
    out["extension"] = summarise(out["items"], ("mask", "kind", "variant", "agg"))
    out["blockwise"] = summarise([{**b} for b in out.pop("blocks")], ("kind",))
    out["placebo_summary"] = (
        [{**r, "scope": "primary"} for r in pool_placebo([r for r in out["placebo"]
                                                          if r["market"] == "deu"])]
        + [{**r, "scope": "all"} for r in pool_placebo(out["placebo"])])
    out["d2_moved"] = summarise([r for r in out["items"] if r["mask"] == "D2" and r["in_place"] == 0
                                 and r["variant"] == "all" and r["agg"] == "max"], ("kind",))
    out["d2_in_place"] = Counter(r["in_place"] for r in out["items"]
                                 if r["mask"] == "D2" and r["variant"] == "all" and r["agg"] == "max")
    out["n_items"] = {"primary": Counter(i.kind for i in link if i.market == "deu"),
                      "extension": Counter(i.kind for i in link)}
    return out


# ---------------------------------------------------------------- D2 with every block order (v2)

def reassembly_records(items, panels, targets, names, source: str) -> list[dict]:
    """D2 items attacked by an attacker who knows the mask and tries every block order."""
    recs = []
    for it in items:
        shown, mparams = shown_values(it, panels, "D2")
        best = reid.locate_reassembled(candidates(shown, it.kind, "all"), targets, MIN_OBS)
        if best is None:
            raise ValueError(f"{it.item_id}: no feasible offset")
        truth = reid.months_between(LINK0, it.start)
        recs.append({"source": source, "item_id": it.item_id, "kind": it.kind,
                     "market": it.market, "in_place": reid.blocks_in_place(mparams["order"]),
                     "order_found": int(best.order == tuple(mparams["order"])),
                     "score": best.loc.score, "target": names[best.loc.target],
                     **reid.location_score(best.loc.offset, truth, best.loc.feasible)})
    return recs


def order_rates(recs: list[dict]) -> list[dict]:
    """Share of items whose true block order was the best-scoring one (chance 1/119)."""
    groups: dict[tuple, list[int]] = {}
    for r in recs:
        groups.setdefault((r["source"], r["kind"]), []).append(r["order_found"])
    n_orders = len(reid.block_orders())
    return [{"source": s, "kind": k, "order": reid.rate(h, [1 / n_orders] * len(h))}
            for (s, k), h in sorted(groups.items())]


def run_reassembly(items, panels, rows) -> dict:
    link = [it for it in items if linkable(it)]
    rec, _ = recalled(rows)
    names = [f"recalled:{s}" for s in reid.E2_SERIES]
    recs = []
    for model in MODELS:
        recs += reassembly_records(link, panels, rec[model], names, model)
        print(f"reassembly {model} done", flush=True)
    for market in reid.MARKETS:
        targets, pub = public_targets(panels, tuple(m for m in reid.MARKETS if m != market))
        recs += reassembly_records([it for it in link if it.market == market], panels, targets,
                                   pub, "public")
        print(f"reassembly public {market} done", flush=True)
    moved = [r for r in recs if r["in_place"] == 0]
    return {"n_orders": len(reid.block_orders()),
            "attack": summarise(recs, ("source", "kind")),
            "moved": summarise(moved, ("source", "kind")),
            "order": order_rates(recs), "order_moved": order_rates(moved), "items": recs}


# ---------------------------------------------------------------- E2 robustness (v2)

ROBUST_VARIANTS = ("base", "drop12", "winsor", "market", "longshort", "pc1")
MARKET_SERIES = ("us_mkt", "eu_mkt")


def robust_inputs(variant: str, shown: np.ndarray, kind: str, targets: np.ndarray):
    """Candidates and targets of the D0 memory-linkage attack under one robustness variant."""
    cols = list(reid.E2_SERIES)
    if variant == "drop12":
        return candidates(shown, kind, "all"), reid.drop_extremes(targets, cols.index("us_mkt"))
    if variant == "winsor":
        return candidates(reid.winsorise(shown), kind, "all"), reid.winsorise(targets)
    if variant in ("market", "longshort"):
        keep = [j for j, s in enumerate(cols) if (s in MARKET_SERIES) == (variant == "market")]
        return candidates(shown, kind, "all"), targets[:, keep]
    if variant == "pc1":
        return candidates(shown, kind, "pc1" if kind == "panel" else "all"), targets
    return candidates(shown, kind, "all"), targets


def cand_name(it, cand: int) -> str:
    return it.factors[cand] if cand < len(it.factors) else "PC1"


def robust_records(items, panels, targets, model: str) -> list[dict]:
    recs = []
    for it in items:
        shown, _ = shown_values(it, panels, "D0")
        truth = reid.months_between(LINK0, it.start)
        for variant in ROBUST_VARIANTS:
            if variant == "pc1" and it.kind == "single":
                continue
            cands, tgt = robust_inputs(variant, shown, it.kind, targets)
            loc = reid.locate(cands, tgt, MIN_OBS)
            if loc is None:
                raise ValueError(f"{it.item_id} {variant}: no feasible offset")
            recs.append({"model": model, "variant": variant, "item_id": it.item_id,
                         "kind": it.kind, "score": loc.score,
                         "best_column": cand_name(it, loc.cand) if variant == "base" else None,
                         **reid.location_score(loc.offset, truth, loc.feasible)})
    return recs


def negative_scores(items, panels, targets, model: str) -> list[dict]:
    """Best |corr| of items whose window lies outside the recalled period: no offset is right."""
    out = []
    for it in items:
        shown, _ = shown_values(it, panels, "D0")
        loc = reid.locate(candidates(shown, it.kind, "all"), targets, MIN_OBS)
        out.append({"model": model, "item_id": it.item_id, "kind": it.kind, "score": loc.score})
    return out


def separation(base: list[dict], negatives: list[dict]) -> list[dict]:
    """Exact hits of the D0 attack that score above every negative control of the same kind."""
    out = []
    for model in MODELS:
        for kind in ("single", "panel"):
            neg = [r["score"] for r in negatives if (r["model"], r["kind"]) == (model, kind)]
            hits = [r["score"] for r in base if (r["model"], r["kind"]) == (model, kind)
                    and r["exact"]]
            if neg and hits:
                out.append({"model": model, "kind": kind, "n_negative": len(neg),
                            "max_negative": max(neg), "median_negative": float(np.median(neg)),
                            "hits": len(hits), "hits_above": int(sum(h > max(neg) for h in hits))})
    return out


def mean_pairwise_overlap(items) -> float:
    """Mean number of months shared by two windows of the same market."""
    pairs = [(a, b) for a, b in itertools.combinations(items, 2) if a.market == b.market]
    return float(np.mean([max(0, reid.WINDOW - abs(reid.months_between(a.start, b.start)))
                          for a, b in pairs]))


PC_REMOVED = (1, 2, 3)


def pc_removal(items, panels, rec) -> list[dict]:
    """Panels with their first k principal components removed: utility on every panel, date
    attacks on the panels inside the linkage range."""
    names = [f"recalled:{s}" for s in reid.E2_SERIES]
    public = {m: public_targets(panels, tuple(x for x in reid.MARKETS if x != m))
              for m in reid.MARKETS}
    out = []
    for it in (i for i in items if i.kind == "panel"):
        orig = reid.item_values(it, panels)
        truth = reid.months_between(LINK0, it.start)
        for k in PC_REMOVED:
            shown = reid.remove_pcs(orig, k)
            row = {"item_id": it.item_id, "k": k, "linkable": linkable(it),
                   **reid.utility(orig, shown)}
            sources = [(m, rec[m], names) for m in MODELS] + [("public", *public[it.market])]
            for source, targets, tnames in sources if linkable(it) else ():
                loc = reid.locate(candidates(shown, "panel", "all"), targets, MIN_OBS)
                s = reid.location_score(loc.offset, truth, loc.feasible)
                row[f"{source}.exact"], row[f"{source}.within"] = s["exact"], s["within"]
                if source == "public":
                    row["public.id_share"] = identity(it, shown, targets, tnames, loc)["id_share"]
            out.append(row)
    return out


def summarise_pc_removal(rows: list[dict]) -> list[dict]:
    out = []
    for k in PC_REMOVED:
        rs = [r for r in rows if r["k"] == k]
        link = [r for r in rs if r["linkable"]]
        row = {"k": k, "n": len(rs), "n_linkable": len(link)}
        for source in MODELS + ("public",):
            for f in ("exact", "within"):
                row[f"{source}.{f}"] = reid.rate([r[f"{source}.{f}"] for r in link])
        row["public.id_share"] = float(np.mean([r["public.id_share"] for r in link]))
        for f in ("sr_abs_change", "sr_sign_kept", "corr_dist", "ac1_abs_change",
                  "tsmom_abs_change"):
            row[f] = float(np.mean([r[f] for r in rs]))
        row["max_sr_rel_change"] = float(np.mean([abs(r["max_sr_masked"] / r["max_sr_orig"] - 1)
                                                  for r in rs]))
        out.append(row)
    return out


def run_robust(items, panels, rows) -> dict:
    rec, _ = recalled(rows)
    link = [it for it in items if linkable(it)]
    outside = [it for it in items if not linkable(it)]
    recs, negatives = [], []
    for model in MODELS:
        recs += robust_records(link, panels, rec[model], model)
        negatives += negative_scores(outside, panels, rec[model], model)
    base = [r for r in recs if r["variant"] == "base"]
    best_cols = {f"{m}|{k}": Counter(r["best_column"] for r in base
                                     if (r["model"], r["kind"]) == (m, k)).most_common()
                 for m in MODELS for k in ("single", "panel")}
    panels_in = [it for it in link if it.kind == "panel"]
    pc_rows = pc_removal(items, panels, rec)
    print("pc removal done", flush=True)
    return {"attack": summarise(recs, ("model", "variant", "kind")),
            "negative": {"n": Counter(it.kind for it in outside),
                         "markets": sorted({it.market for it in outside}),
                         "first_start": min(it.start for it in outside),
                         "last_start": max(it.start for it in outside),
                         "scores": negatives},
            "separation": separation(base, negatives), "best_columns": best_cols,
            "design": {"n_panels": sum(it.kind == "panel" for it in items),
                       "n_panels_linkable": len(panels_in),
                       "n_offsets": MAX_LINK_OFFSET + 1,
                       "overlap_months": mean_pairwise_overlap(panels_in)},
            "pc_removal": summarise_pc_removal(pc_rows), "items": recs}


# ---------------------------------------------------------------- utility

def run_utility(items, panels) -> dict:
    recs = []
    for it in items:
        orig = reid.item_values(it, panels)
        for mask in reid.MASKS:
            if mask == "D3" and it.kind == "single":
                continue
            shown, _ = shown_values(it, panels, mask)
            recs.append({"item_id": it.item_id, "kind": it.kind, "mask": mask,
                         **reid.utility(orig, shown)})
    out = []
    for kind in ("single", "panel"):
        for mask in reid.MASKS:
            rs = [r for r in recs if r["kind"] == kind and r["mask"] == mask]
            if not rs:
                continue
            row = {"kind": kind, "mask": mask, "n": len(rs)}
            for k in ("sr_abs_change", "sr_sign_kept", "ac1_abs_change", "ac1_orig_abs", "tsmom_abs_change",
                      "tsmom_orig_abs", "corr_dist", "abs_corr_dist"):
                if k in rs[0]:
                    row[k] = float(np.mean([r[k] for r in rs]))
            row["max_sr_rel_change"] = float(np.mean([abs(r["max_sr_masked"] / r["max_sr_orig"] - 1)
                                                      for r in rs]))
            row["max_sr_orig_median"] = float(np.median([r["max_sr_orig"] for r in rs]))
            out.append(row)
    return {"summary": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", nargs="*", default=("e1", "e2", "e3", "utility"))
    args = ap.parse_args()
    panels = reid.load_open(args.data_dir)
    items = [reid.Item.from_json(d) for d in
             json.loads((args.out / "items.json").read_text(encoding="utf-8"))["items"]]
    path = args.out / "calls.jsonl"
    rows = read(path) if path.exists() else []
    jobs = {"e1": lambda: run_e1(items, final_answers(rows)), "e2": lambda: run_e2(items, panels, rows),
            "e3": lambda: run_e3(items, panels), "utility": lambda: run_utility(items, panels),
            "reassembly": lambda: run_reassembly(items, panels, rows),
            "robust": lambda: run_robust(items, panels, rows)}
    for name in args.only:
        res = jobs[name]()
        (args.out / f"{name}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"wrote {name}.json", flush=True)


if __name__ == "__main__":
    main()
