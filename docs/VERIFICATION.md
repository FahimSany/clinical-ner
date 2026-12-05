# Verification record

## Executed in the build environment

- The original submitted Phase-I ZIP was extracted and preserved. The supplied 60-page report is included without modification. Its 116 historical test claim was not re-run.
- Trained a **multinomial logistic regression token classifier** on a generated 530-record synthetic corpus using a fixed seed. Data split by independent drug-name/document groups: train 415, validation 44, test 71. This is an engineering demonstration, not a BioBERT model and not clinical data.
- Exact entity-level held-out synthetic test result: TP 113, FP 32, FN 20; precision 0.77931, recall 0.84962, F1 0.81295. Actual metrics are in `artifacts/demo/metrics.json` including per-class counts and error categories. No clinical conclusions are supported by these numbers.
- New test suite: `python -m pytest -q phase2_tests` → **25 passed**. Tests cover offset validation, Unicode, BIO conversion and reconstruction, subword alignment with a fake tokenizer, no silent word truncation, exact span evaluation, error categorization, uncertainty-preserving KB lookups, split group isolation, provenance gate, annotation proposals, transcript import grouping, and real demo model inference.
- `python -m compileall -q app.py api.py clinical_ner` passed.
- Local CLI inference tested on `Record: Napa Extra 500 mg.`; extracted original spans with exact offsets.
- Backend tested on an English two-drug example, a Bangla-English two-drug example, and a misspelled drug example; the misspelling was retained and fuzzy match metadata returned. These are smoke examples, not an independent evaluation dataset.
- FastAPI endpoint function smoke test: a misspelled educational input returned a `possible_match`; health function returned local research scope. No network server/browser test was performed.

## Blockers and unexecuted checks

- Build runtime: Python 3.13.5, CPU-only PyTorch 2.10.0; no CUDA, no installed Transformers/tokenizers or Streamlit. DNS/network requests to Hugging Face, GitHub, Mendeley and PyPI failed. A direct file download attempt for the verified medicine CSV also failed.
- The full third-party medicine dataset and prescription transcription CSV have **not** been downloaded into this archive. The six-file medicine downloader and transcription import flow are supplied for a network-enabled machine. The actual transcription CSV header names were not inspected; import takes explicit column names. The publisher's data page specifies transcriptions rather than DRUG/DOSAGE gold annotations. Human annotation review is still required.
- The true BioBERT fine-tuning and test evaluation have **not** run. No pretrained or fine-tuned BioBERT weights are included, and there is no real-data model accuracy or clinical F1. The actual tokenizer/model integration and Colab notebook execution are not verified in this runtime. The code supports local weights and saves actual metrics when training runs.
- Streamlit source compiles and uses the tested inference backend; the UI could not be launched or visually verified because Streamlit is unavailable and dependencies cannot be downloaded. Run `run_app.bat` on the target machine to complete the browser smoke test.
- The application is a local research prototype. No production deployment, authentication, TLS, or clinical approval is claimed.
