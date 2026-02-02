"""Feature generation helpers for validated PDF ground-truth JSONs.

Primary responsibilities (prototype):
- Read validated JSONs in `data/extracted/*_ground_truth_validated.json`.
- Produce a factor frequency CSV: `data/reports/credit_factors_freq.csv`.
- Produce a long-format CSV/JSONL of factors (record_id, factor_text, canonical_key, color, numeric_value).

Encoding rules:
- Do NOT preserve `hex`, `page`, or `bbox` in any feature output.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


NUM_RE = re.compile(r"\$?\s*([-+]?[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?|[-+]?[0-9]+(?:\.[0-9]+)?)")


def extract_numeric_value(s: str) -> Optional[float]:
    if not s:
        return None
    m = NUM_RE.search(s.replace('\xa0',' '))
    if not m:
        return None
    txt = m.group(1)
    # remove commas
    txt = txt.replace(',', '')
    try:
        if '.' in txt:
            return float(txt)
        return float(int(txt))
    except Exception:
        return None


@dataclass
class FactorRow:
    record_id: str
    factor_text: str
    canonical_key: Optional[str]
    color: Optional[str]
    numeric_value: Optional[float]

    def as_dict(self) -> Dict:
        return {
            'record_id': self.record_id,
            'factor_text': self.factor_text,
            'canonical_key': self.canonical_key,
            'color': self.color,
            'numeric_value': self.numeric_value,
        }


def iter_validated_records(root: Path) -> Iterable[Dict]:
    p = root
    if p.is_file():
        with p.open('r', encoding='utf-8') as fh:
            yield json.load(fh)
        return
    for f in sorted(p.glob('*_ground_truth_validated.json')):
        try:
            with f.open('r', encoding='utf-8') as fh:
                yield json.load(fh)
        except Exception:
            continue


def build_factor_long_table(records: Iterable[Dict]) -> List[FactorRow]:
    out: List[FactorRow] = []
    for rec in records:
        # Prefer the canonical S3 `source` URL when available; fall back to filename.
        rid = rec.get('source') or rec.get('filename') or ''
        # canonical_key may be provided in factors by extractor
        for cf in rec.get('credit_factors', []) or []:
            factor_text = cf.get('factor') or ''
            color = cf.get('color') or None
            canonical = cf.get('canonical_key') or None
            numeric = extract_numeric_value(factor_text)
            out.append(FactorRow(rid, factor_text, canonical, color, numeric))
    return out


def write_factor_freq(rows: Iterable[FactorRow], out_csv: Path) -> None:
    cnt = Counter()
    examples: Dict[str, str] = {}
    sum_vals: Dict[str, List[float]] = {}
    for r in rows:
        key = r.canonical_key or r.factor_text
        cnt[key] += 1
        if key not in examples:
            examples[key] = r.factor_text
        if r.numeric_value is not None:
            sum_vals.setdefault(key, []).append(r.numeric_value)
    out_lines = ["canonical_key,count,example_text,avg_amount_found"]
    for k, c in cnt.most_common():
        vals = sum_vals.get(k, [])
        avg = sum(vals) / len(vals) if vals else ''
        ex = examples.get(k, '')
        out_lines.append(f"{k.replace(',', ' ')},{c},{ex.replace(',', ' ')},{avg}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_text('\n'.join(out_lines), encoding='utf-8')


def write_long_table(rows: Iterable[FactorRow], out_path: Path) -> None:
    out_lines = ["record_id,factor_text,canonical_key,color,numeric_value"]
    for r in rows:
        rec = r.as_dict()
        out_lines.append(f"{rec['record_id'].replace(',', ' ')},{rec['factor_text'].replace(',', ' ')},{(rec['canonical_key'] or '').replace(',', ' ')},{rec['color'] or ''},{'' if rec['numeric_value'] is None else rec['numeric_value']}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(out_lines), encoding='utf-8')


def generate_wide_features(extracted_dir: Path, out_csv: Path, top_n: int = 100) -> None:
    """Generate a wide feature CSV with top-N canonical keys expanded per record.

    Output columns include:
      - source (S3 URL)
      - total_factors_count
      - red_credit_factors_count, green_credit_factors_count, black_credit_factors_count
      - For each top-N canonical_key K:
         - factor_{K}_present (0/1)
         - factor_{K}_is_red, factor_{K}_is_green, factor_{K}_is_black (0/1)
         - factor_{K}_amount (numeric or empty)

    Does NOT keep hex, page, or bbox.
    """
    records = list(iter_validated_records(extracted_dir))
    rows = build_factor_long_table(records)

    # determine top-N keys
    cnt = Counter()
    for r in rows:
        key = r.canonical_key or r.factor_text
        cnt[key] += 1
    top_keys = [k for k, _ in cnt.most_common(top_n)]

    # build per-record dicts
    per_record: Dict[str, Dict] = {}
    for r in rows:
        src = r.record_id
        rec = per_record.setdefault(src, {'source': src, 'total_factors_count': 0, 'red_credit_factors_count': 0, 'green_credit_factors_count': 0, 'black_credit_factors_count': 0})
        rec['total_factors_count'] += 1
        if r.color == 'red':
            rec['red_credit_factors_count'] += 1
        elif r.color == 'green':
            rec['green_credit_factors_count'] += 1
        elif r.color == 'black':
            rec['black_credit_factors_count'] += 1
        key = r.canonical_key or r.factor_text
        if key in top_keys:
            ksafe = key.replace(' ', '_').replace('/', '_')[:80]
            rec.setdefault(f'factor_{ksafe}_present', 0)
            rec[f'factor_{ksafe}_present'] = 1
            rec[f'factor_{ksafe}_is_red'] = 1 if r.color == 'red' else rec.get(f'factor_{ksafe}_is_red', 0)
            rec[f'factor_{ksafe}_is_green'] = 1 if r.color == 'green' else rec.get(f'factor_{ksafe}_is_green', 0)
            rec[f'factor_{ksafe}_is_black'] = 1 if r.color == 'black' else rec.get(f'factor_{ksafe}_is_black', 0)
            if r.numeric_value is not None:
                rec[f'factor_{ksafe}_amount'] = r.numeric_value

    # write CSV header dynamically
    all_keys = set()
    for v in per_record.values():
        all_keys.update(v.keys())
    # ensure deterministic ordering
    header = ['source', 'total_factors_count', 'red_credit_factors_count', 'green_credit_factors_count', 'black_credit_factors_count'] + sorted(k for k in all_keys if k not in ('source', 'total_factors_count', 'red_credit_factors_count', 'green_credit_factors_count', 'black_credit_factors_count'))
    lines = [','.join(header)]
    for src, v in per_record.items():
        row = [str(v.get(h, '')) for h in header]
        lines.append(','.join([str(x) if not (isinstance(x, float) and (x != x)) else '' for x in row]))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_text('\n'.join(lines), encoding='utf-8')


def generate_reports(extracted_dir: Path, out_report_dir: Path, top_n: int = 100) -> None:
    records = list(iter_validated_records(extracted_dir))
    rows = build_factor_long_table(records)

    # write long table
    write_long_table(rows, out_report_dir / 'credit_factors_long.csv')

    # write freq report
    write_factor_freq(rows, out_report_dir / 'credit_factors_freq.csv')

    # write wide feature table for top_n
    generate_wide_features(extracted_dir, out_report_dir / 'credit_factors_wide.csv', top_n=top_n)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate factor frequency reports from validated GT JSONs')
    parser.add_argument('--extracted-dir', default='data/extracted')
    parser.add_argument('--out-dir', default='data/reports')
    args = parser.parse_args()
    generate_reports(Path(args.extracted_dir), Path(args.out_dir))
