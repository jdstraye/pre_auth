import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import fetch_and_extract_pdfs as feeder


def test_external_extractor_is_called_and_outputs_validated_json(tmp_path, monkeypatch):
    # Prepare a small report with one record
    rp = tmp_path / "report.json"
    data = {"data": [{"record_id": "x","credit_summary_pdf_url": "https://example.com/foo.pdf"}]}
    rp.write_text(json.dumps(data), encoding='utf-8')

    out_pdf_dir = tmp_path / 'pdfs'
    out_gt_dir = tmp_path / 'extracted'

    # Monkeypatch download_url to create a fake PDF file locally
    def fake_download(url, dest, timeout=30):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"PDFDATA")
    monkeypatch.setattr(feeder, 'download_url', fake_download)

    # Capture the subprocess.run call and write the expected JSON to the raw_out path
    called = {}

    def fake_run(cmd, check=False, capture_output=True, text=True, timeout=120):
        # cmd can be list like [python, script, pdf_path, '--out', out_json]
        # find the --out value
        try:
            idx = cmd.index('--out')
            outp = Path(cmd[idx + 1])
        except Exception:
            # fallback: last arg
            outp = Path(cmd[-1])
        outp.parent.mkdir(parents=True, exist_ok=True)
        sample = {"filename": outp.name, "credit_factors": [{"factor": "sample", "color": "red"}]}
        outp.write_text(json.dumps(sample), encoding='utf-8')
        called['cmd'] = cmd
        return SimpleNamespace(returncode=0, stderr='', stdout='')

    monkeypatch.setattr(feeder, 'subprocess', SimpleNamespace(run=fake_run))

    # Run process_report and ensure validated output is created
    feeder.process_report(rp, out_pdf_dir, out_gt_dir, skip_existing=False, limit=1, dry_run=False, extractor_script='fake_script.py')

    # check subprocess was invoked
    assert 'cmd' in called

    # check validated output exists and contains expected keys
    validated_files = list(out_gt_dir.glob('*_ground_truth_validated.json'))
    assert len(validated_files) == 1
    validated = json.loads(validated_files[0].read_text(encoding='utf-8'))
    assert validated.get('credit_factors') and validated['credit_factors'][0]['factor'] == 'sample'

    # Ensure the validated JSON `source` has been overwritten to the original S3 URL
    # (we used https://example.com/foo.pdf in the test report)
    assert validated.get('source') == 'https://example.com/foo.pdf'
