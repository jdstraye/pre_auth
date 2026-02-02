"""Build a simple canonical factor map from `data/reports/credit_factors_freq.csv`.

Writes `data/config/canonical_factor_map.json` mapping each canonical_key -> canonical_key for the top-N keys.

Usage:
  python scripts/build_canonical_factor_map.py --freq data/reports/credit_factors_freq.csv --out data/config/canonical_factor_map.json --top-n 100
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freq', default='data/reports/credit_factors_freq.csv')
    parser.add_argument('--out', default='data/config/canonical_factor_map.json')
    parser.add_argument('--top-n', type=int, default=100)
    args = parser.parse_args()

    freq_path = Path(args.freq)
    out_path = Path(args.out)
    if not freq_path.exists():
        raise SystemExit(f"Missing freq CSV: {freq_path}")

    keys = []
    with freq_path.open('r', encoding='utf-8') as fh:
        rdr = csv.reader(fh)
        next(rdr, None)
        for i, row in enumerate(rdr):
            if not row:
                continue
            key = row[0]
            keys.append(key)
            if i + 1 >= args.top_n:
                break

    mapping = {k: k for k in keys}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf-8') as fh:
        json.dump(mapping, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {len(mapping)} keys to {out_path}")


if __name__ == '__main__':
    main()
