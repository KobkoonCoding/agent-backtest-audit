"""Check the masking-study ledger: hash chain, rebuilt prompt hashes, and re-parsed answers.

Usage: python -P scripts/p2_verify.py --data-dir <jkp dir> --out results/p2-masking-2026-12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aba import reid  # noqa: E402
from aba.ledger import read, verify  # noqa: E402
from p2_run_llm import e1_task, e2_task, parse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    panels = reid.load_open(args.data_dir)
    items = {d["item_id"]: reid.Item.from_json(d) for d in
             json.loads((args.out / "items.json").read_text(encoding="utf-8"))["items"]}
    path = args.out / "calls.jsonl"
    rows = read(path)
    bad_hash, bad_parse = [], []
    for r in rows:
        p = r["params"]
        if r["template_id"] == "e1-v1":
            t = e1_task(r["experiment"], r["model"], r["effort"], items[p["item_id"]], p["mask"], panels)
        else:
            t = e2_task(r["model"], p["series"], p["year"])
        if reid.prompt_sha(t.system, t.prompt) != r["prompt_sha256"] or t.key != r["task_key"]:
            bad_hash.append(r["task_key"])
        if r["ok"] and parse(t, r["raw"], items) != r["parsed"]:
            bad_parse.append(r["task_key"])
    report = {"rows": len(rows), "chain_ok": verify(path), "prompt_hash_mismatch": bad_hash,
              "reparse_mismatch": bad_parse}
    (args.out / "verify.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
