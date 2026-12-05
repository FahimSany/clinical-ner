# Clinical Prescription Intelligence — integrated FYDP project

**Named Entity Recognition of Drugs and Dosages in Clinical Prescriptions Using BioBERT**  
Abdullah Al Fahim · 222-15-6343 · CSE, Daffodil International University

This single project package extends the Phase-I report with a Streamlit research interface, a Bangladesh-focused public-data acquisition/review workflow, a five-label BioBERT fine-tuning implementation, exact entity-level evaluation, a model dashboard, and local prediction. The original Phase-I repository is preserved in `src/`, `scripts/`, `configs/`, `tests/`, and `data/raw`; the new integrated code is `clinical_ner/` and `app.py`.

## 1. What works and what is pending

| Component | Status in this delivery |
|---|---|
| Original Phase-I source/report | Included (historical 10-record/96-token/116-test evidence; not a fresh rerun) |
| Offline demo model | **Actually trained**: multinomial logistic token classifier; 530 synthetic records, independent drug-name/document groups |
| Demo dataset, frozen split, model coefficients, validation and test results | Included; synthetic template performance only |
| Streamlit | Implemented; source compiled, inference backend tested. Streamlit dependency not installed in the build runtime; browser smoke test remains to be run locally. |
| Bangladesh public-data sources | Publisher pages/license checked; medicine download script + transcription import/review included; external files not fetched due to blocked network |
| BioBERT, mBERT, XLM-R, ClinicalBERT | Implemented configurable fine-tuning and local checkpoint inference; not run against actual weights here (no GPU/network/Transformers) |
| Real clinical test results | **Not available.** Human-reviewed real corpus and actual fine-tuned checkpoint required. |
| New automated tests | 25 passed in build environment (core, model, KB, data splits, adapter with fake tokenizer); see `docs/VERIFICATION.md` |
| FastAPI | Optional local research adapter, no production security. |

No fabricated BioBERT accuracy/F1, no claimed clinical validation. `demo` is NOT BioBERT. The offline synthetic model is an immediately usable educational demonstration after installing the UI dependencies.

## 2. Start the Streamlit app (Windows)

Install Python 3.10–3.12 and extract the entire ZIP into one folder. Open that folder, then double-click **run_app.bat**. The first run installs dependencies (internet required). Open **http://localhost:8501** in your browser. The app binds to localhost; it is not published online.

Or run manually in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

On Linux/macOS use `bash run_app.sh` or your existing virtual environment. On the app's **Prescription analyzer** screen, choose the offline demo model, load an educational example, and click Analyze. Source text is highlighted with DRUG/DOSAGE spans, confidence, exact character offsets, drug-name lookup status, and JSON/CSV export. The **Model & evaluation** screen displays actual saved metrics, error counts, dataset statistics, and training curves when a transformer run exists. The **Dataset & annotation review** screen supports correcting pending offsets and exporting a reviewed corpus. The **Project overview** describes the pipeline and original report.

## 3. Get the Bangladesh datasets

Read `docs/DATA_SOURCES.md` for citations, licenses, limitations and annotation guidelines. The selected source is a public dataset of 1,000 prescription transcriptions from Gazipur, Bangladesh (Bangla and English, CC BY 4.0). It is **not already entity-labelled**. The Bangladesh medicine table is separate.

### A. Download medicine terminology

Use the project's Python environment (replace `python` in the commands below with `.\.venv\Scripts\python.exe` if not activated):

```bash
python -m clinical_ner.sources download-reference
```

This downloads six CSVs from a pinned public Hugging Face dataset revision into `data/local/` and records their row counts and SHA-256 hashes. If the network fails, use the links in `docs/DATA_SOURCES.md` and manually place a CSV with `brand name` and/or `generic` columns at `data/local/medicine.csv`. The app automatically prefers this file; otherwise it uses the small, explicitly synthetic Phase-I reference.

### B. Download prescription text

Open https://data.mendeley.com/datasets/tg2hm7n2bs/2. Download `annotations.csv`, extract it if necessary, and save it as `data/local/annotations.csv`. Use only approved, de-identified text. Check the actual CSV headers:

```bash
python -m clinical_ner.sources columns data/local/annotations.csv
```

Import by supplying the actual header names, for example (replace the placeholders; the precise CSV headers were not accessible in the build runtime):

```bash
python -m clinical_ner.sources import-transcripts data/local/annotations.csv --columns "English text header" "Bangla text header" --id-column "Prescription ID header" --confirm-authorized
```

If there is no prescription ID column, omit `--id-column`; the importer then groups the language variants from each CSV row. It generates `data/local/pending.json` with weak dictionary and dosage-pattern proposals. This is not a human-annotated benchmark. The flag confirms that you have reviewed authorization/de-identification requirements; it does not itself anonymize data. Open pending.json in Streamlit's Dataset & annotation review tab; inspect the token/offset table, correct JSON spans, add missed entities, and approve each record. Save review progress as you go. Export the reviewed corpus and place it at `data/local/reviewed.json`. If identifiers remain, remove/de-identify the source locally and re-import to recreate offsets before approval. For credible clinical research, use independent qualified reviewers and adjudication.

A compatible record has this format (illustrative only):

```json
{"id":"sample-1","group_id":"document-1","source_kind":"real_transcription","source":"dataset DOI and version","review_status":"pending","text":"Napa 500mg","entities":[{"start":0,"end":4,"label":"DRUG"},{"start":5,"end":10,"label":"DOSAGE"}]}
```

Use a JSON **array** of such records. Set reviewed only after a human actually checks the complete record. The training workflow rejects pending, synthetic and invalid records by default. Keep a meaningful source/document group ID; do not include patient identifiers. Exact offset validation rejects misaligned or overlapping annotations rather than silently dropping them.

## 4. Train the actual BioBERT model

Use a GPU-enabled machine or Google Colab (`Train_BioBERT_Colab.ipynb` included). The base model is `dmis-lab/biobert-v1.1`. Install the extra dependencies; choose the appropriate CUDA-enabled PyTorch wheel from https://pytorch.org/get-started/locally/ if using an NVIDIA GPU.

```bash
python -m pip install -r requirements-ml.txt
python -m clinical_ner.train --data data/local/reviewed.json --model biobert --skip-test
```

The default configuration follows the report: five BIO tags, max 128 subword tokens per window, AdamW with learning rate 2e-5 and weight decay 0.01, linear 10% warm-up then decay, train/eval batch 16/32, 5 epochs, validation entity-F1 checkpoint selection and patience 2, seed 42. The 80/10/10 **group-level** split is frozen with a dataset hash and membership manifest; record counts can vary because grouped variants remain together. Whole words are chunked without silently truncating long records, and inference/evaluation use the same tokenizer and first-subword decoding. Class-weighted and focal loss are optional. Evaluation computes exact char-span precision, recall and F1 overall and per class, plus diagnostic type/boundary/false positive/false negative counts. The `valid` KB status is never used as clinical ground truth.

Training writes `artifacts/biobert/best/` (Hugging Face model weights, tokenizer, label map), `metrics.json` (epoch curves and validation scores), `config.json` and the frozen split. The first download requires internet; after caching use `--local-files-only`, or pass a local pretrained directory via `--pretrained`. Use `--revision` to pin a hub commit. If GPU memory is insufficient use `--batch-size 8 --eval-batch-size 16` and document the change; use `--device cpu` for slow CPU execution. The synthetic smoke option is explicit and must not be represented as clinical performance.

After model selection and protocol are frozen, perform one final test evaluation:

```bash
python -m clinical_ner.evaluate_run --run artifacts/biobert --data data/local/reviewed.json --split data/local/split_v1.json
```

Refresh Streamlit; the `biobert` model appears when the saved checkpoint and completed run exist. It runs inference locally; app never silently switches to the demo if loading fails. To import a Colab checkpoint, copy the whole `artifacts/biobert/` directory into this project's `artifacts/` directory.

### Comparison experiments

For each alternative keep the reviewed file, frozen split, annotation rules, model selection metric, training budget and evaluation fixed. Keep the test set sealed during development; report final pre-specified comparisons without retuning on test scores.

```bash
python -m clinical_ner.train --data data/local/reviewed.json --model mbert --skip-test
python -m clinical_ner.train --data data/local/reviewed.json --model xlmr --skip-test
python -m clinical_ner.train --data data/local/reviewed.json --model clinicalbert --skip-test
python -m clinical_ner.train --data data/local/reviewed.json --model biobert --loss class_weighted --run-name biobert_weighted --skip-test
```

Use focal loss (`--loss focal`) only if justified by training label imbalance. For repeated seeds use `--seed` and a distinct `--run-name`; data split remains seed 42. Evaluate final selected experiments with `evaluate_run` only after choices are frozen. New run names prevent overwriting prior evidence. Group-based splits reduce exact/normalized duplicate and source-document leakage but do not guarantee absence of near-duplicates or patient-level leakage; assess dataset provenance and review splits independently.

## 5. Reproduce the offline demonstration and run tests

```bash
python -m clinical_ner.demo
python -m pytest -q phase2_tests
python -m clinical_ner.predict --run demo --text "Record: Napa Extra 500 mg."
```

The demo is a trained token-level logistic regression model with context, character affix, word-shape and language features. JSON stores coefficients and feature vocabulary (no arbitrary executable pickle). It was trained on **generated template examples**, not real patient data. Drug-name groups are held apart; metrics measure transfer to held-out synthetic groups, not clinical accuracy. The original tests under `tests/` require the legacy dependencies (`docs/requirements_phase1.txt`) and internet/cached models in some paths; the 25 new tests are a separate suite.

Optional transformer smoke training with the synthetic dataset, on a machine with model downloads enabled:

```bash
python -m clinical_ner.train --data data/demo/synthetic_prescriptions.json --split data/demo/split.json --model biobert --synthetic-smoke --epochs 1 --run-name biobert_synthetic
```

This is labelled synthetic and is never a real-data checkpoint. For offline demo only, no Hugging Face model is needed after dependencies are installed.

## 6. Optional local REST API

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Visit http://127.0.0.1:8000/docs and try `POST /extract` with an invented text. By default the demo is used, with explicit model and data scope. To use a real completed run, set environment variable `CLINICAL_NER_RUN=biobert` before starting. This is a local demonstration, not a secure healthcare service; do not expose it to the public internet.

## 7. Contents

```
clinical-ner/
  app.py                         Streamlit dashboard & annotation review
  api.py                         optional localhost REST adapter
  clinical_ner/                  integrated data, models, training, evaluation
  data/demo/                     generated corpus and frozen demo split
  data/local/                    private dataset location (empty initially)
  artifacts/demo/                trained demo coefficients + measured metrics
  phase2_tests/                  new automated tests
  Train_BioBERT_Colab.ipynb       GPU training notebook
  run_app.bat / run_app.sh         launch locally
  docs/                          source report, provenance, validation notes
  src/, scripts/, configs/       original Phase-I implementation (preserved)
```

## 8. Safety, privacy and limits

Research extraction only; never diagnose, prescribe, recommend medication or dose changes. A drug dictionary match only indicates a string match in a selected reference, not medication identity, correctness or safety. Preserve original spelling; uncertain fuzzy candidates are returned as `possible_match` and are not substituted. Confidence scores are not calibrated clinical probabilities. Human review is essential, especially for dosage, unknown names, low confidence, language variation and false negatives. The app runs on localhost and does not write raw input to logs; explicit exports and annotation files may contain sensitive text and are not suitable for public hosting. Before clinical use, independent clinical evaluation, data governance, authentication, authorization, encrypted storage and transport, audit controls and professional review are required.
