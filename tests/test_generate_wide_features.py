import json
from pathlib import Path

from src.features import pdf_factors as pf


def test_generate_wide_features(tmp_path):
    j1 = {
        'filename': 'user_a.pdf',
        'source': 'https://assets.shifi.ai/.../user_a.pdf',
        'credit_factors': [
            {'factor': 'Pay $123 so Accts < 40%', 'color': 'red', 'canonical_key': 'pay_amount'},
            {'factor': 'Total Rev Usage > 90%', 'color': 'green', 'canonical_key': 'high_usage'},
        ]
    }
    j2 = {
        'filename': 'user_b.pdf',
        'source': 'https://assets.shifi.ai/.../user_b.pdf',
        'credit_factors': [
            {'factor': 'Pay $456 so Accts < 40%', 'color': 'red', 'canonical_key': 'pay_amount'},
            {'factor': '7k+ line for 4+yrs', 'color': 'green', 'canonical_key': 'line_history'},
        ]
    }
    d = tmp_path / 'extracted'
    d.mkdir()
    (d / 'user_a_ground_truth_validated.json').write_text(json.dumps(j1))
    (d / 'user_b_ground_truth_validated.json').write_text(json.dumps(j2))

    out = tmp_path / 'reports'
    pf.generate_wide_features(d, out / 'wide.csv', top_n=10)

    txt = (out / 'wide.csv').read_text()
    # Check headers and presence flags
    assert 'source' in txt
    assert 'red_credit_factors_count' in txt
    assert 'factor_pay_amount_present' in txt
    assert 'factor_pay_amount_is_red' in txt
    assert 'factor_pay_amount_amount' in txt or 'factor_pay_amount_' in txt
