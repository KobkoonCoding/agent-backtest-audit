"""Download JKP Global Factor Data (country level, monthly, capped value-weighted) for Europe.

Data licence: CC BY-NC 4.0 (https://jkpfactors.com/). Please cite:
Jensen, T. I., Kelly, B. and Pedersen, L. H. (2023). Is there a replication crisis in finance?
Journal of Finance, 78(5), 2465-2518.
This repository does not redistribute the data.

Usage: python -P scripts/download_jkp.py <target dir>
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://data.jkpfactors.com/public/"
EUROPE = ("aut", "bel", "che", "deu", "dnk", "esp", "fin", "fra", "gbr",
          "grc", "irl", "ita", "nld", "nor", "pol", "prt", "swe")


def main() -> None:
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    for c in EUROPE:
        name = f"%5B{c}%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip"
        dest = target / f"{c}.zip"
        if dest.exists():
            continue
        with urllib.request.urlopen(BASE + name, timeout=120) as resp:
            dest.write_bytes(resp.read())
        print(f"{c}: {dest.stat().st_size} bytes")


if __name__ == "__main__":
    main()
