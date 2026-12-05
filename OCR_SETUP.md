# Prescription photo → OCR → BioBERT NER

This update adds local image input to the existing Streamlit research prototype. It does not change training, the BIO labels, or any checkpoint. Keep your trained `artifacts/biobert_synthetic_v2/` directory (including `best/` and `metrics.json`).

## Install on Windows

1. Close Streamlit. Back up your existing project. Extract the OCR update ZIP directly into the existing `clinical-ner` directory and accept replacement of the listed source files. Do not delete your existing artifacts or local data.
2. Install Tesseract 5 using the Windows installer linked in the official documentation: https://tesseract-ocr.github.io/tessdoc/Installation.html (Windows installer: https://github.com/UB-Mannheim/tesseract/wiki). Select English and optionally Bengali language data. The default path `C:\Program Files\Tesseract-OCR\tesseract.exe` is detected automatically. For a custom location, set `$env:TESSERACT_CMD = 'C:\path\to\tesseract.exe'` in the PowerShell session before launching the app.
3. In the project folder run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ml.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Alternatively double-click `run_app.bat` (now installs ML dependencies too). If `.venv` is missing, create it with `python -m venv .venv` first.

Verify language packs: `& 'C:\Program Files\Tesseract-OCR\tesseract.exe' --list-langs`. English is `eng`; Bengali is `ben`. If missing, follow the official installation guide or download the corresponding traineddata from https://github.com/tesseract-ocr/tessdata_fast and place it in the install's `tessdata` folder. Linux: install `tesseract-ocr`, `tesseract-ocr-eng`, `tesseract-ocr-ben` via your package manager; on macOS use Homebrew `tesseract` and `tesseract-lang`.

## Run

Open http://localhost:8501. Select `biobert_synthetic_v2` (or your intended trained run), choose Prescription photo, upload `data/examples/printed_prescription_sample.png` or a de-identified photo, select language and layout, then click **Extract text & analyze photo**. OCR will fill the editable text field and invoke the selected NER model. Check and correct any OCR errors against the photo, then click **Analyze reviewed text**. The output highlights DRUG and DOSAGE in the transcribed text, shows confidence and lookup status, and allows JSON/CSV export. Character offsets refer to the text, not image coordinates. Clear input and results when finished.

## Important limits

- Tesseract is designed for printed text; cursive handwritten prescriptions are not reliably recognized (https://tesseract-ocr.github.io/tessdoc/FAQ.html). Use a clear, upright, cropped photo and review every word/number. Handwritten OCR is not a validated feature.
- English/Bengali OCR language support does not prove BioBERT recognition quality for Bangla. OCR scores and NER scores are separate, uncalibrated signals.
- Local OCR streams image bytes via stdin and does not save image/text to application files; Streamlit retains inputs in memory during the session and exports are explicit. No production clinical security or patient-data authorization is provided. Only use invented or properly de-identified images.
- The user-reported 88.73% F1 was measured on synthetic text, not photo-to-entity accuracy. Evaluate OCR character/word error rate and image-to-entity exact-span precision/recall/F1 on independent annotated photos before reporting image-based accuracy.
- The trained BioBERT checkpoint is not included in this update. Do not retrain just to add OCR. The included demo model is not BioBERT.

## Verification

Real local Tesseract read the included printed sample, including `Napa Extra 500 mg` and `Seclo 20 mg`. The existing offline demo model extracted all four intended entities plus two false positives from the header. Tests check image validation, preprocessing, line reconstruction, missing language packs, settings and real OCR + demo inference. Streamlit browser testing and inference using your newly trained BioBERT checkpoint remain pending because those dependencies/weights are unavailable in the build environment.
