import json
from pathlib import Path

import pytest

from scripts import fetch_and_extract_pdfs as feeder


def test_dry_run_no_network(tmp_path, monkeypatch):
    # Prepare a small report with one record
    rp = tmp_path / "report.json"
    data = {"data": [{"record_id": "x","credit_summary_pdf_url": "https://example.com/foo.pdf"}]}
    rp.write_text(json.dumps(data), encoding='utf-8')

    # Monkeypatch ensure_imports to avoid requiring pdf_extract.git in test env
    monkeypatch.setattr(feeder, 'ensure_imports', lambda: (lambda *a, **k: {}, lambda *a, **k: {}, lambda *a, **k: {}))

    out_pdf_dir = tmp_path / 'pdfs'
    out_gt_dir = tmp_path / 'extracted'

    # Should not raise, and should not create files in dry_run
    feeder.process_report(rp, out_pdf_dir, out_gt_dir, skip_existing=True, limit=1, dry_run=True)

    assert not any(out_pdf_dir.iterdir()) if out_pdf_dir.exists() else True
    assert not any(out_gt_dir.iterdir()) if out_gt_dir.exists() else True
