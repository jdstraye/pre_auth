"""Generate a column header JSON snippet from `data/reports/credit_factors_wide.csv`.

This produces `data/config/column_headers_generated.json` containing new column entries
for any columns found in the CSV that are not present in `src/column_headers.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

SRC_HEADERS = Path('src/column_headers.json')
WIDE_CSV = Path('data/reports/credit_factors_wide.csv')
OUT = Path('data/config/column_headers_generated.json')


def infer_column_props(col: str) -> dict:
    # heuristics for determining column properties
    col_lower = col.lower()
    if col_lower.endswith('_present') or col_lower.startswith('factor_') and ('_is_' in col_lower or '_present' in col_lower):
        return {"name": col, "categorical": "True", "X": "True", "Y": "False"}
    if col_lower.endswith('_is_red') or col_lower.endswith('_is_green') or col_lower.endswith('_is_black'):
        return {"name": col, "categorical": "True", "X": "True", "Y": "False"}
    # numeric heuristics
    if any(suf in col_lower for suf in ('_count', '_amount', '_total', 'age', 'score', 'amount')):
        return {"name": col, "categorical": "False", "X": "True", "Y": "False"}
    # default to categorical string column
    return {"name": col, "categorical": "True", "X": "True", "Y": "False"}


def main():
    if not WIDE_CSV.exists():
        raise SystemExit("Wide CSV missing; run generate_reports first to build `data/reports/credit_factors_wide.csv`")

    header_line = WIDE_CSV.read_text(encoding='utf-8').splitlines()[0]
    cols = header_line.split(',')

    existing = []
    if SRC_HEADERS.exists():
        existing = [c.get('name') for c in json.loads(SRC_HEADERS.read_text(encoding='utf-8'))]

    new_cols = [c for c in cols if c not in existing]
    out = []
    for c in new_cols:
        out.append(infer_column_props(c))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
    print(f"Wrote {len(out)} new column entries to {OUT}")


if __name__ == '__main__':
    main()
