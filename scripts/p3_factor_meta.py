"""Extract JKP Table 9 (factor details and citations) from Documentation.pdf and match it to our data.

Usage:
  python -P scripts/p3_factor_meta.py --pdf <Documentation.pdf> --data-dir <jkp_eu> --out results/p3-names-2026-12
Writes factor_meta.csv (derived metadata, not raw data) and factor_meta_report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba.data import Split, close_later_periods, load_panels  # noqa: E402
from aba.names import FactorMeta, MARKETS, write_meta  # noqa: E402

THEMES = ("Accruals", "Debt Issuance", "Investment", "Low Leverage", "Low Risk", "Momentum", "Profit Growth",
          "Profitability", "Quality", "Seasonality", "Size", "Short-Term Reversal", "Value")
TABLE_PAGES = range(37, 42)        # 0-based pages holding Table 9
REFERENCE_PAGES = range(50, 55)
COLUMNS = (("desc", 0), ("var", 228), ("cite", 296), ("sample", 450), ("sign", 500), ("signif", 530))


def column(x0: float) -> str:
    return [name for name, left in COLUMNS if x0 >= left][-1]


def page_lines(page) -> list[list[tuple[float, str]]]:
    rows: dict[int, list[tuple[float, str]]] = {}
    for x0, y0, _x1, _y1, text, *_ in page.get_text("words"):
        rows.setdefault(round(y0), []).append((x0, text))
    return [sorted(rows[y]) for y in sorted(rows) if 74 < y < 730]


def split_cells(words: list[tuple[float, str]]) -> dict[str, list[str]]:
    cells: dict[str, list[str]] = {name: [] for name, _ in COLUMNS}
    for x0, text in words:
        col = column(x0)
        glued = re.match(r"^([a-z0-9_]+)([A-Z].*)$", text) if col == "var" else None
        if glued:                      # e.g. "mgmtStambaugh": name and citation printed without a gap
            cells["var"].append(glued.group(1))
            cells["cite"].append(glued.group(2))
        else:
            cells[col].append(text)
    return cells


def join(prev: str, words: list[str]) -> str:
    piece = " ".join(words)
    if not prev:
        return piece
    if not piece:
        return prev
    if not prev.endswith("-"):
        return f"{prev} {piece}"
    stem = prev.split()[-1][:-1]
    keep_hyphen = "-" in stem or len(stem) == 1          # "profits-to-" + "book", "q-" + "factor"
    return prev + piece if keep_hyphen else prev[:-1] + piece


def parse_table(doc) -> list[dict]:
    rows, cluster = [], None
    for index in TABLE_PAGES:
        for words in page_lines(doc[index]):
            text = " ".join(w for _, w in words)
            if text == "Other Factors":
                return rows
            if text in THEMES:
                cluster = text
                continue
            if cluster is None:
                continue
            cells = split_cells(words)
            if cells["var"]:
                rows.append({"name": "_".join(cells["var"]), "description": " ".join(cells["desc"]),
                             "cluster": cluster, "citation": " ".join(cells["cite"]),
                             "sample": " ".join(cells["sample"]), "sign": " ".join(cells["sign"]),
                             "signif": " ".join(cells["signif"])})
            elif rows:
                rows[-1]["description"] = join(rows[-1]["description"], cells["desc"])
                rows[-1]["citation"] = join(rows[-1]["citation"], cells["cite"])
    raise ValueError("end of Table 9 ('Other Factors') not found")


def parse_references(doc) -> list[str]:
    """One string per reference: an entry starts at the left margin, continuation lines are indented."""
    refs: list[str] = []
    for index in REFERENCE_PAGES:
        for words in page_lines(doc[index]):
            text = " ".join(w for _, w in words)
            if text == "References":
                continue
            if words[0][0] < 80:
                refs.append(text)
            elif refs:
                refs[-1] = join(refs[-1], [text])
    return [r for r in refs if re.search(r"\(\d{4}[a-z]?\)", r)]


def surnames(citation: str) -> list[str]:
    authors = re.sub(r"\(\d{4}[a-z]?\)", "", citation).replace(" et al.", "")
    parts = [p.strip() for p in re.split(r",| and ", authors) if p.strip() and p.strip() != "Jr"]
    return [p.split()[-1] for p in parts]


def match_reference(citation: str, year: int | None, refs: list[str]) -> str:
    if not citation or year is None:
        return ""
    names = surnames(citation)
    found = [r for r in refs if f"({year}" in r and names and names[0] in r.split(f"({year}")[0]]
    for extra in names[1:]:
        if len(found) <= 1:
            break
        found = [r for r in found if extra in r.split(f"({year}")[0]]
    return found[0] if len(found) == 1 else ""


def to_meta(row: dict, refs: list[str]) -> FactorMeta:
    years = re.findall(r"\((\d{4})[a-z]?\)", row["citation"])
    year = int(years[-1]) if years else None
    return FactorMeta(name=row["name"], description=row["description"], cluster=row["cluster"],
                      citation=row["citation"], year=year, sample=row["sample"], sign=int(row["sign"]),
                      signif=int(row["signif"]), reference=match_reference(row["citation"], year, refs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    doc = fitz.open(args.pdf)
    refs = parse_references(doc)
    table = [to_meta(r, refs) for r in parse_table(doc)]
    panels = close_later_periods(load_panels(args.data_dir, countries=tuple(MARKETS)), Split())
    columns = set(next(iter(panels.values())).columns)
    by_name = {m.name: m for m in table}
    matched = [by_name[c] for c in sorted(columns) if c in by_name]
    args.out.mkdir(parents=True, exist_ok=True)
    write_meta(matched, args.out / "factor_meta.csv")
    report = {
        "pdf_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(), "pdf_bytes": args.pdf.stat().st_size,
        "table_rows": len(table), "duplicate_names": sorted({m.name for m in table if
                                                             sum(x.name == m.name for x in table) > 1}),
        "data_columns": len(columns), "matched": len(matched),
        "data_columns_not_in_table": sorted(columns - set(by_name)),
        "table_rows_not_in_data": sorted(set(by_name) - columns),
        "no_citation": sorted(m.name for m in matched if m.year is None),
        "no_full_reference": sorted(m.name for m in matched if m.year is not None and not m.reference),
        "references_parsed": len(refs),
    }
    (args.out / "factor_meta_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
