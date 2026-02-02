"""Fetch PDFs listed in a report JSON and run the canonical extractor.

Writes extractor output (text-only GT) to `data/extracted/<pdf_stem>_ground_truth_unvalidated.json`
and raw extractor records to `data/pdf_analysis/<pdf_filename>.json`.

Usage:
  python scripts/fetch_and_extract_pdfs.py --report data/prefi_report-20260201-slack20251218-1409.json --limit 10

Options:
  --out-pdf-dir    Directory to save downloaded PDFs (default: data/pdf_analysis)
  --out-gt-dir     Directory to save ground-truth JSONs (default: data/extracted)
  --skip-existing  Skip downloads/extraction when outputs already exist
  --limit N        Process at most N records
  --dry-run        Print what would be done without network or extractor calls
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import requests
import subprocess
import shutil


LOG = logging.getLogger(__name__)
# Repository root for locating sibling repos/tools
ROOT = Path(__file__).resolve().parents[1]


def run_external_extractor(pdf_path: Path, out_json: Path, extractor_script: Optional[str] = None, timeout: int = 120):
    """Run the external extractor CLI which must write a JSON file to --out <out_json>.

    The extractor is invoked as:
      python <extractor_script> <pdf_path> --out <out_json>

    If <extractor_script> is None, the function will attempt several sensible
    candidate locations under a sibling `pdf_extract.git` repository. As a
    fallback it will try to invoke `pdf_to_ground_truth.py` if available.
    """
    # Build candidate default paths relative to this repo root (use ROOT)
    default_script_candidates = [
        ROOT.parent / 'pdf_extract.git' / 'src' / 'extract_pdf_preauth.py',
        ROOT.parent / 'pdf_extract.git' / 'scripts' / 'extract_pdf_preauth.py',
    ]
    alternate_pdf_to_gt = ROOT.parent / 'pdf_extract.git' / 'scripts' / 'pdf_to_ground_truth.py'

    if extractor_script:
        script_path = Path(extractor_script)
        cmd = [sys.executable, str(script_path), str(pdf_path), '--out', str(out_json)]
    else:
        # pick the first existing candidate
        chosen = None
        for cand in default_script_candidates:
            if cand.exists():
                chosen = cand
                break
        if chosen:
            cmd = [sys.executable, str(chosen), str(pdf_path), '--out', str(out_json)]
        elif alternate_pdf_to_gt.exists():
            # use the pdf_to_ground_truth script as a fallback (provides --out)
            cmd = [sys.executable, str(alternate_pdf_to_gt), str(pdf_path), '--include-spans', '--out', str(out_json)]
        else:
            # last-resort: try to call pdf_to_ground_truth.py on PATH
            # (some environments install these scripts into PATH)
            cmd = ['pdf_to_ground_truth.py', str(pdf_path), '--include-spans', '--out', str(out_json)]

    out_json.parent.mkdir(parents=True, exist_ok=True)
    LOG.debug('Calling extractor: %s', ' '.join(cmd))
    res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        LOG.error('Extractor failed (returncode=%d): %s', res.returncode, res.stderr)
        raise RuntimeError(f"Extractor failed: {res.stderr}")
    return res


def ensure_imports():
    """Try to import extractor helpers from sibling `pdf_extract.git` when available.

    This uses multiple fallbacks so the script can run whether the package is installed
    or the sibling repo is present in the source tree.
    """
    # Try direct import first (installed package)
    try:
        from src.scripts.pdf_color_extraction import extract_pdf_all_fields  # type: ignore
        from scripts.pdf_to_ground_truth import build_text_only_gt, attach_spans_to_gt  # type: ignore
        return extract_pdf_all_fields, build_text_only_gt, attach_spans_to_gt
    except Exception:
        pass

    # Attempt to add sibling repo src to sys.path using ROOT
    candidates = [
        ROOT,  # project root
        ROOT.parent / 'pdf_extract.git' / 'src',
        ROOT.parent / 'pdf_extract.git',
    ]
    for c in candidates:
        if c.exists() and str(c) not in sys.path:
            sys.path.insert(0, str(c))
    # scripts/ in pdf_extract.git contains pdf_to_ground_truth
    candidates_scripts = [ROOT.parent / 'pdf_extract.git' / 'scripts']
    for c in candidates_scripts:
        if c.exists() and str(c) not in sys.path:
            sys.path.insert(0, str(c))

    try:
        # now attempt imports again
        from src.scripts.pdf_color_extraction import extract_pdf_all_fields  # type: ignore
        from pdf_to_ground_truth import build_text_only_gt, attach_spans_to_gt  # type: ignore
        return extract_pdf_all_fields, build_text_only_gt, attach_spans_to_gt
    except Exception as e:  # pragma: no cover - environment variability
        raise RuntimeError("Could not import pdf extractor helpers. Ensure ../pdf_extract.git is present or install pdf_extract package") from e


def download_url(url: str, dest: Path, timeout: int = 30) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, stream=True, timeout=timeout)
    resp.raise_for_status()
    with dest.open('wb') as fh:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                fh.write(chunk)


def process_report(report_path: Path, out_pdf_dir: Path, out_gt_dir: Path, skip_existing: bool = True, limit: Optional[int] = None, dry_run: bool = False, extractor_script: Optional[str] = None):
    """Process a prefi report and for each credit_summary_pdf_url call an external extractor.

    This enforces using the ../pdf_extract.git tooling as an external process which must
    produce a validated JSON file at --out <dest>. The script then copies that validated
    JSON into `out_gt_dir` as `<pdf_stem>_ground_truth_validated.json` for downstream
    pipelines to consume.
    """

    with report_path.open('r', encoding='utf-8') as fh:
        doc = json.load(fh)

    rows = doc.get('data', [])

    count = 0
    for r in rows:
        if limit and count >= limit:
            break
        url = r.get('credit_summary_pdf_url')
        if not url:
            continue
        # derive filename from url
        filename = os.path.basename(url.split('?')[0])
        pdf_path = out_pdf_dir / filename
        raw_out = out_pdf_dir / f"{filename}.json"
        # canonical validated gt filename produced by external extractor
        validated_out = out_gt_dir / f"{Path(filename).stem}_ground_truth_validated.json"

        if skip_existing and pdf_path.exists() and raw_out.exists() and validated_out.exists():
            LOG.info("Skipping existing: %s", filename)
            count += 1
            continue

        LOG.info("Processing %s -> %s", url, filename)
        if dry_run:
            count += 1
            continue

        try:
            # download
            if not pdf_path.exists():
                LOG.debug("Downloading %s -> %s", url, pdf_path)
                download_url(url, pdf_path)
            else:
                LOG.debug("PDF already exists: %s", pdf_path)

            # run external extractor (expects to produce raw_out JSON via --out)
            LOG.debug("Running external extractor on %s -> %s", pdf_path, raw_out)
            run_external_extractor(pdf_path, raw_out, extractor_script)

            # verify output
            if not raw_out.exists():
                LOG.error("Extractor did not produce expected output for %s", pdf_path)
                count += 1
                continue

            # copy validated output into canonical out dir (no further local GT generation here)
            validated_out.parent.mkdir(parents=True, exist_ok=True)
            # prefer a simple copy to preserve extractor output
            import shutil
            shutil.copyfile(raw_out, validated_out)

            # Ensure the validated JSON `source` points to the original S3 URL (not the local path)
            try:
                with validated_out.open('r', encoding='utf-8') as fh:
                    payload = json.load(fh)
                # overwrite or set 'source' to the original URL
                payload['source'] = url
                with validated_out.open('w', encoding='utf-8') as fh:
                    json.dump(payload, fh, indent=2, ensure_ascii=False)
            except Exception:
                LOG.debug('Failed to rewrite source in validated JSON for %s', validated_out, exc_info=True)

        except Exception as exc:
            LOG.exception("Failed to process %s", url)
            try:
                logs_dir = ROOT / 'logs'
                logs_dir.mkdir(parents=True, exist_ok=True)
                fail_log = logs_dir / 'pdf_extract_failures.log'
                with fail_log.open('a', encoding='utf-8') as fh:
                    fh.write(f"{url}\t{str(exc)}\n")
            except Exception:
                LOG.debug('Failed to write failure log for %s', url, exc_info=True)
        count += 1

    LOG.info("Processed %d PDFs", count)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch PDFs for prefi report and run extractor")
    parser.add_argument('--report', required=True, help='Path to prefi report JSON')
    parser.add_argument('--out-pdf-dir', default='data/pdf_analysis', help='Where to save PDFs and raw extractor JSONs')
    parser.add_argument('--out-gt-dir', default='data/extracted', help='Where to save text-only GT JSONs')
    parser.add_argument('--skip-existing', action='store_true', default=True, help='Skip records when outputs already exist')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--dry-run', action='store_true', default=False)
    parser.add_argument('--extractor-script', help='Path to external extractor script (overrides default)')
    parser.add_argument('--debug', action='store_true', default=False)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    process_report(Path(args.report), Path(args.out_pdf_dir), Path(args.out_gt_dir), skip_existing=args.skip_existing, limit=args.limit, dry_run=args.dry_run, extractor_script=args.extractor_script)


if __name__ == '__main__':
    main()
