import json
from pathlib import Path
import pytest

pytest.importorskip("sklearn", reason="scikit-learn is required for ingest module tests")

from src.ingest import parse_json, merge_pdf_features


def test_merge_pdf_features(tmp_path):
    # create a minimal report JSON with one record
    report = tmp_path / 'report.json'
    rec = {'data': [{'record_id': 'r1', 'user_initials': 'A', 'prefi_data': {'DataEnhance': {'DebtToIncome': 10}}, 'contracts': [], 'prefi_data': {}, 'credit_summary_pdf_url': 'https://assets.shifi.ai/.../user_a.pdf'}]}
    report.write_text(json.dumps(rec))

    # parse JSON into DF
    schema = []
    df = parse_json(report, schema)

    # create a pdf features CSV
    out = tmp_path / 'pdf_feats.csv'
    out.write_text('source,total_factors_count,red_credit_factors_count\nhttps://assets.shifi.ai/.../user_a.pdf,2,1')

    merged = merge_pdf_features(df, out)
    assert 'total_factors_count' in merged.columns
    assert merged.loc[0, 'total_factors_count'] == 2
