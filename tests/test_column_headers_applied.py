import json
from pathlib import Path


def test_generated_factor_columns_present():
    src = Path('src/column_headers.json')
    assert src.exists()
    cols = [c.get('name') for c in json.loads(src.read_text(encoding='utf-8'))]
    # Check a sample of expected columns
    assert 'total_factors_count' in cols
    # There should be many factor_ columns; check existence of at least one
    assert any(c.startswith('factor_') for c in cols)
