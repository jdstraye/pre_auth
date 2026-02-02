# TODO — PDF extraction → features → minimal HPO

Purpose: track the short-term, prioritized tasks needed to ingest PDFs from the prefi report, extract canonical credit-factors, generate features, run a small hyperparameter search, and record results.

---

## High priority (start now) ✅

1. Confirm end-to-end download + extractor
   - Run `python scripts/fetch_and_extract_pdfs.py --report data/prefi_report-20260201-slack20251218-1409.json --limit 1 --debug` and verify the external extractor (`extract_pdf_preauth.py`) produces valid JSON and is copied to `data/extracted/<stem>_ground_truth_validated.json`.
   - Add integration test: `tests/test_fetch_and_extract_integration.py` that runs against one known-good local PDF (or a mocked extractor) and asserts validated JSON exists and `source` equals the S3 URL.

2. Download & extract N=500 PDFs
   - Command: `python scripts/fetch_and_extract_pdfs.py --report data/prefi_report-20260201-slack20251218-1409.json --limit 500 --debug`
   - Target outputs:
     - `data/pdf_analysis/<pdf_filename>.json` (raw extractor output)
     - `data/extracted/<pdf_stem>_ground_truth_validated.json` (canonical)
   - Monitor for failures; log failed URLs to `logs/pdf_extract_failures.log` for later re-run.

3. Enforce encoding rule: Do NOT keep `hex`, `page`, or `bbox` in features
   - The raw extractor JSON may include these fields for auditability, but **the features we generate must not store `hex`, `page`, or `bbox`**; instead extract derived, numeric, or categorical information only.
   - Add unit tests asserting these fields are not present in the produced feature rows/column headers.

4. Build factor frequency list
   - From the 500 validated GT JSONs, compute frequency of `credit_factors` canonical keys and raw texts.
   - Produce `data/reports/credit_factors_freq.csv` with columns: `canonical_key`, `count`, `example_text`, `avg_amount_found`.

---

## Feature engineering & schema (high) 🔧

1. Implement feature generator `src/features/pdf_factors.py`
   - Inputs: path/glob to `data/extracted/*_ground_truth_validated.json` or list of dicts
   - Outputs:
     - Long table: rows for each factor (CSV/Parquet): `record_id, canonical_key, factor_text, color, numeric_value` (if present), `type_category`
     - Wide feature table: per-record feature vector with canonical columns (presence, color flags, numeric amount columns), plus aggregate counts.
   - Behavior:
     - **Do not** include `hex`, `page`, or `bbox` in outputs.
     - Extract numeric values using robust regex (commas, hyphens, currency symbols) and provide `amount` and `amount_log` where applicable.
     - Provide a configurable `top_n_factors` (default 100) for wide feature expansion; all other factors go into tail aggregates.
   - Tests:
     - Unit tests for numeric extraction, category/canonical mapping, and encoding outputs.

2. Add canonical factor mapping
   - File: `data/config/canonical_factor_map.json` (mapping raw patterns → `canonical_key` and `type_category`)
   - Populate with the top ~200 mappings based on the frequency list.
   - Add mapping tools to auto-suggest potential canonical keys for unknown factors (for later review).

3. Add programmatic header generation
   - Function to generate `column_headers.json` programmatically from `src/features/pdf_factors.py` with the chosen `top_n_factors`.
   - Save header snapshot to `data/config/column_headers_generated.json` and copy changes into `column_headers.json` after review.

---

## Ingest & pipeline updates (high) ⚙️

1. Modify `ingest.py` to:
   - Discover `data/extracted/*_ground_truth_validated.json` files
   - Call `src/features.pdf_factors.generate_features(...)` to produce feature table and merged dataset used by downstream training
   - Ensure `source` field in feature table is the S3 URL from the validated JSON

2. Modify `run_exhaustive_search.py` (or `scripts/run_exhaustive_search` equivalent)
   - Add a `--use-pdf-features` flag to include the generated PDF features in the feature set
   - Add a `--hpo-minimal` flag to limit hyperparam trials to 10 per model for quick experiments

---

## Minimal HPO & evaluation (medium) ⚙️

1. Minimal HPO runner `scripts/minimal_hpo.py`
   - Models: CatBoost, LightGBM, XGBoost, RandomForest, LogisticRegression
   - For each model: run up to 10 hand-picked parameter combinations (deterministic grid/list)
   - Use stratified k-fold CV and compute F1, precision, recall. Use same random seed as baseline runs.

2. Baseline comparison and update `output/reports/RUN_HISTORY.md`
   - Compare the best F1 from the minimal HPO against previous runs in `RUN_HISTORY.md` (append a new entry with date, commit, dataset size).
   - Save full run metadata (params, CV results) to `output/reports/run_<timestamp>_minimal_hpo.json`.

---

## Tests, CI & docs (ongoing) 📋

1. Tests to add
   - `tests/test_pdf_feature_extraction.py` (unit tests for feature generation)
   - `tests/test_ingest_pdf_integration.py` (end-to-end: validated JSON → features → merged dataset)
   - Add schema validation tests that ensure no `hex`, `page`, `bbox` fields exist in final feature outputs.

2. Docs
   - `doc/feature_generation.md` describing canonical mapping, regression fixtures, and how to run the feature generation script
   - Update `DeveloperGuide.md` with commands and examples for running bulk extraction + feature generation

---

## Operational & monitoring

- Add `scripts/retry_failed_pdf_downloads.py` to re-run failed URLs from `logs/pdf_extract_failures.log` with exponential backoff.
- Consider adding `--workers N` to `fetch_and_extract_pdfs.py` for parallel downloads and extraction orchestration (initially set to 8, configurable).

---

## Acceptance criteria

- We can produce a stable feature table from 500 extracted PDFs with the encoding rule (no `hex`, `page`, or `bbox`).
- `column_headers.json` contains the new PDF-derived columns (generated snapshot committed or noted for review).
- Minimal HPO run completes and report is appended to `output/reports/RUN_HISTORY.md`.

---

## Immediate next action (pick one)
- [ ] Run extraction for 500 PDFs (I can run it; confirm and I'll start) — recommended first step.
- [ ] Implement `src/features/pdf_factors.py` prototype and tests.
- [ ] Update `ingest.py` to call feature generator and update `column_headers.json` generator.


If you say "Start extraction", I will begin downloading and extracting 500 PDFs and report progress + factor frequency outputs.