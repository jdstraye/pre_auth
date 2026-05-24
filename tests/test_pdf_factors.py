import json
from pathlib import Path

import pytest

from src.features import pdf_factors as pf


def test_extract_numeric_value():
    assert pf.extract_numeric_value('Pay $18,591 so Accts < 40%') == 18591
    assert pf.extract_numeric_value('$1,234.56 due') == 1234.56
    assert pf.extract_numeric_value('No numbers here') is None


def test_generate_reports(tmp_path):
    # create two fake validated jsons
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
    pf.generate_reports(d, out)

    freq_file = out / 'credit_factors_freq.csv'
    assert freq_file.exists()
    txt = freq_file.read_text()
    assert 'pay_amount' in txt
    long_file = out / 'credit_factors_long.csv'
    assert long_file.exists()
    txt2 = long_file.read_text()
    # ensure numeric values extracted and hex/page/bbox are not included
    assert '123' in txt2
    assert 'hex' not in txt2
    assert 'bbox' not in txt2
    assert 'page' not in txt2
