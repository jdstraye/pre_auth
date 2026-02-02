"""Apply generated column headers into `src/column_headers.json`.

This script is conservative: it only adds columns from `data/config/column_headers_generated.json`
that match the PDF-derived naming pattern (columns starting with `factor_`), plus aggregate
count columns (`total_factors_count`, `red_credit_factors_count`, `green_credit_factors_count`, `black_credit_factors_count`).

It makes a backup `src/column_headers.json.bak` before modifying and prints a short summary.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

GEN = Path('data/config/column_headers_generated.json')
SRC = Path('src/column_headers.json')
BAK = SRC.with_suffix('.json.bak')

FILTER_PREFIX = 'factor_'
AGG_COLUMNS = {'total_factors_count', 'red_credit_factors_count', 'green_credit_factors_count', 'black_credit_factors_count'}


def main():
    if not GEN.exists():
        raise SystemExit(f"Generated headers missing: {GEN}")
    if not SRC.exists():
        raise SystemExit(f"Source headers missing: {SRC}")

    with GEN.open('r', encoding='utf-8') as fh:
        gen = json.load(fh)
    with SRC.open('r', encoding='utf-8') as fh:
        src = json.load(fh)

    existing_names = {c['name'] for c in src}

    to_add = [c for c in gen if (c['name'].startswith(FILTER_PREFIX) or c['name'] in AGG_COLUMNS) and c['name'] not in existing_names]

    if not to_add:
        print('No new PDF-derived columns to add.')
        return

    # backup
    if not BAK.exists():
        shutil.copy2(SRC, BAK)
        print(f"Backup created: {BAK}")

    # append conservatively
    src.extend(to_add)

    with SRC.open('w', encoding='utf-8') as fh:
        json.dump(src, fh, indent=2)

    print(f"Added {len(to_add)} new columns to {SRC} (backup: {BAK})")


if __name__ == '__main__':
    main()
