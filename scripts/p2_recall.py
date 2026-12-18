"""Masking study: the E2 recalled series checked against the published Fama-French series, and the
E2 dating attack rerun with the published series in place of the recalled ones (an upper bound).

The Fama-French CSV files are untrusted input, read only through aba.famafrench, and are not
redistributed: recall.json holds file hashes, summary statistics and attack results, never the
published monthly values. No LLM calls.
Usage: python -P scripts/p2_recall.py --ff-dir <dir> --data-dir <jkp dir>
           --out results/p2-masking-2026-12 --downloaded 2026-12-18
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aba import famafrench as ff  # noqa: E402
from aba import reid  # noqa: E402
from aba.ledger import read  # noqa: E402
from p2_analyze import MODELS, attack_dates, linkable, recalled, summarise  # noqa: E402

NAMES = [f"published:{s}" for s in reid.E2_SERIES]


def no_nan(d: dict) -> dict:
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in d.items()}


def provenance(ff_dir: Path, downloaded: str) -> dict:
    files = {}
    for f in sorted({s.file for s in ff.E2_SOURCES.values()}):
        raw = (ff_dir / f).read_bytes()
        text = raw.decode("ascii")
        monthly = ff.parse_monthly(text)
        files[f] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                    "vintage": ff.vintage(text), "columns": list(monthly.columns),
                    "first_month": str(monthly.index[0]), "last_month": str(monthly.index[-1])}
    return {"source": "Kenneth R. French Data Library", "downloaded": downloaded, "files": files,
            "series": {k: asdict(v) for k, v in ff.E2_SOURCES.items()},
            "range": list(reid.LINK_RANGE)}


def recall_accuracy(rec: dict, pub) -> list[dict]:
    """One row per series and source (each model, and the mean-guess benchmark)."""
    rows = []
    for j, s in enumerate(reid.E2_SERIES):
        scores = [(m, ff.accuracy(rec[m][:, j], pub[:, j], seed=reid.SEED)) for m in MODELS]
        scores.append(("mean_guess", ff.mean_guess(pub[:, j])))
        rows += [no_nan({"series": s, "source": src, **asdict(a),
                         "answered_share": a.answered_share}) for src, a in scores]
    return rows


def shared(rec: dict, pub) -> list[dict]:
    """Per series and pair of models: common recalled values that differ from the published."""
    pairs = [(MODELS[i], MODELS[k]) for i in range(len(MODELS)) for k in range(i + 1, len(MODELS))]
    return [{"series": s, "a": a, "b": b, **ff.shared_deviation(rec[a][:, j], rec[b][:, j], pub[:, j])}
            for j, s in enumerate(reid.E2_SERIES) for a, b in pairs]


def overlap(bound: list[dict], e2_items: list[dict]) -> list[dict]:
    """Per model and kind (D0, all candidates): items dated to the month by the published
    series, by the model's recalled series, or by both."""
    key = lambda r: (r["item_id"], r["mask"], r["variant"])  # noqa: E731
    pub = {key(r): r["exact"] for r in bound if (r["mask"], r["variant"]) == ("D0", "all")}
    out = []
    for m in MODELS:
        for kind in ("single", "panel"):
            rec = [r for r in e2_items if (r["model"], r["kind"], r["mask"], r["variant"])
                   == (m, kind, "D0", "all")]
            both = sum(r["exact"] and pub[key(r)] for r in rec)
            out.append({"model": m, "kind": kind, "n": len(rec), "both": both,
                        "published_only": sum(pub[key(r)] for r in rec) - both,
                        "recalled_only": sum(r["exact"] for r in rec) - both})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff-dir", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--downloaded", required=True)
    args = ap.parse_args()
    items = [reid.Item.from_json(d) for d in
             json.loads((args.out / "items.json").read_text(encoding="utf-8"))["items"]]
    rec, _ = recalled(read(args.out / "calls.jsonl"))
    pub = ff.published_window(ff.load_published(args.ff_dir), list(reid.E2_SERIES),
                              *reid.LINK_RANGE)
    panels = reid.load_open(args.data_dir)
    bound = attack_dates([it for it in items if linkable(it)], panels, pub, NAMES, reid.MASKS,
                         ("all", "pc1"))
    e2_items = json.loads((args.out / "e2.json").read_text(encoding="utf-8"))["items"]
    res = {"provenance": provenance(args.ff_dir, args.downloaded),
           "accuracy": recall_accuracy(rec, pub), "shared": shared(rec, pub),
           "upper": {"attack": summarise(bound, ("mask", "kind", "variant")),
                     "overlap": overlap(bound, e2_items), "items": bound}}
    (args.out / "recall.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("wrote recall.json", flush=True)


if __name__ == "__main__":
    main()
