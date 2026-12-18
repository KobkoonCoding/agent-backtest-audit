"""Sample the masking-study items (metadata only; return values are rebuilt from the data when needed).

Usage: python -P scripts/p2_items.py --data-dir <jkp dir> --out results/p2-masking-2026-12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import reid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    panels = reid.load_open(args.data_dir)
    items = reid.sample_items(panels)
    for it in items:
        reid.item_values(it, panels)
    args.out.mkdir(parents=True, exist_ok=True)
    doc = {"seed": reid.SEED, "window": reid.WINDOW, "open": reid.OPEN,
           "key_factors": list(reid.KEY_FACTORS), "n_factors": len(panels["deu"].columns),
           "items": [it.to_json() for it in items]}
    (args.out / "items.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{len(items)} items -> {args.out / 'items.json'}")


if __name__ == "__main__":
    main()
