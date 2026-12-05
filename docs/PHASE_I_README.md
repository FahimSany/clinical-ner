# Clinical Prescription Intelligence System

Drug and Dosage Named Entity Recognition for Bangla-English Prescriptions.

An assistive clinical information-extraction system. **It does not diagnose
disease, prescribe medication, or recommend medication changes, and it does
not replace a doctor or pharmacist.**

## Status

This repo is being built incrementally, phase by phase, gated on tests
passing at each step (see `28. START NOW` in the original spec). Current
status:

| Phase | Status |
|---|---|
| 1. Project setup & dataset inspection | Done |
| 2. Dataset validation & preprocessing | Done |
| 3. BIO tagging & subword alignment | Done |
| 4. Drug knowledge base | Done |
| 5. Baseline BioBERT training | Done (pipeline proven; real weights/data pending) |
| 6. Evaluation pipeline | Done |
| 7. Inference & post-processing | Done |
| 8. FastAPI backend | Not started |
| 9. Frontend | Not started |
| 10. Testing | Ongoing — 116 tests passing so far |
| 11. Docker deployment | Not started |
| 12. Advanced multilingual experiments (mBERT/XLM-R) | Not started

**All data currently in `data/raw/` is synthetic**, built to match the exact
schemas shown in the Phase-I evaluation report (columns, JSON structure),
so the pipeline is fully testable before your real files arrive. Swap in
the real `Corona2.json`, `medicine.csv`, `generic.csv`, `dosage_form.csv`
(and optionally `drug_class.csv`, `indication.csv`, `manufacturer.csv`) and
re-run — no code changes needed.

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q
```

### Known environment quirk: seqeval install

On some environments, `pip install seqeval` fails with a `setuptools_scm` /
`vcs_versioning` metadata error. If that happens:

```bash
pip install "setuptools<70"
pip install seqeval
pip install "setuptools>=77"   # restore afterward; newer torch needs it
```

### Known limitation: no BioBERT tokenizer in offline/sandboxed environments

`AutoTokenizer.from_pretrained("dmis-lab/biobert-v1.1")` downloads from
huggingface.co. In network-restricted environments (like the sandbox this
was built in) that download fails. The subword-alignment code
(`src/data/dataset.py`) is written against the standard Hugging Face
`word_ids()` API, so it works identically with any fast tokenizer —
it's tested here against a small WordPiece tokenizer trained locally on
the synthetic corpus (`data/external/test_tokenizer/`), and will work
unchanged against real BioBERT once you run it somewhere with internet
access (e.g. Google Colab, per the project's target environment).

## Running the pipeline

```bash
python -m src.data.preprocessing
```

Reads `data/raw/Corona2.json`, validates it, converts character-span
annotations to word-level BIO tags, and writes:
- `data/processed/bio_dataset.jsonl` — one BIO-tagged record per line
- `data/processed/preprocessing_log.json` — counts, tag distribution, any
  dropped/invalid records

## Project structure

See `configs/dataset.yaml`, `configs/model.yaml`, `configs/training.yaml`
for all configurable parameters (no hardcoded paths anywhere in `src/`).

```
src/data/          loader, validator, bio_converter, preprocessing, dataset (subword alignment)
src/knowledge_base/ drug_lookup, fuzzy_matcher, validator (drug/dosage validation)
src/models/         model_factory, biobert (config-driven, swappable)
src/training/       trainer, losses (baseline/class_weighted/focal), callbacks
src/evaluation/     metrics (seqeval), evaluator, error_analysis
src/inference/      predictor, postprocessor (subword merge -> entity merge -> validated JSON)
api/                (not yet built — Phase 8)
frontend/           (not yet built — Phase 9)
scripts/            train.py, predict.py, evaluate.py
tests/              116 passing unit + integration tests covering everything built so far
```

## Ethical / safety notes

- This system is assistive only. Every drug/dosage validation result is
  surfaced with a confidence/validation flag — nothing is silently
  auto-corrected. A fuzzy-matched drug name always comes back as a
  `possible_match` with a similarity score, never as a substituted
  prediction (see `src/knowledge_base/validator.py`).
- No raw prescription text is logged by default (`src/utils/logging.py`
  redacts by default; see `ANONYMIZE_LOGS` in `.env.example`).
