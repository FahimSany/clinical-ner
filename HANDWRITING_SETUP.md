# Handwriting OCR upgrade — research prototype

Apply this ZIP over the existing OCR-enabled clinical-ner directory (the folder containing app.py). Back up app.py first. No checkpoint, datasets or artifacts are overwritten. Existing Tesseract mode is retained.

## Windows

Stop Streamlit with Ctrl+C. In the project directory run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ml.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Select the trained BioBERT run, Prescription photo, then Handwritten — TrOCR (experimental English). Upload a de-identified photo, rotate if needed, adjust horizontal and vertical crop sliders to isolate medication lines. Check the proposed blue line rectangles. If regions are merged or broken, crop to one line and tick the single-line option. Click Extract handwritten text, compare all text with the original image, edit it and click Analyze reviewed text. For severely illegible handwriting, leave it unresolved and seek qualified review; never infer a medicine or dose from the OCR guess. Printed mode stays available.

First use downloads `microsoft/trocr-base-handwritten` via Hugging Face. It runs on CUDA when available, otherwise CPU; images are not sent to a remote inference service. The first model download requires Internet and disk space. A compatible fine-tuned model and its processor saved in `artifacts/handwriting/best/` are loaded instead when config.json exists. No such fine-tuned model is supplied. No confidence score is fabricated. TrOCR can generate incorrect text, and is not validated for Bangla handwriting or clinical use. The row-based segmenter is a heuristic for simple horizontal layouts, not a trained detector. Single line crops are the fallback. It does not associate drug spans with dosage spans as relations.

## Dataset candidates for future fine-tuning

- RxHandBD: 5,578 cropped words, paired transcriptions; CC BY 4.0. https://data.mendeley.com/datasets/dsb5r6vskg/1 (Islam, 2026, DOI 10.17632/dsb5r6vskg.1). Useful for drug-name recognition; verify numeric dosage coverage, script and writer metadata before use.
- Image-to-Text Bilingual Dataset from Medical Prescriptions: 1,000 de-identified handwritten prescription images with Bangla and English text, CC BY 4.0. https://data.mendeley.com/datasets/tg2hm7n2bs/2 (Badhon et al., 2026, DOI 10.17632/tg2hm7n2bs.2). Requires image-to-line transcription alignment and annotation review for TrOCR; verify transcriptions correspond exactly to visible text, not translations. Bangla needs a script-capable model and evaluation.
- A Curated Bangladesh-Based Dataset of Handwritten and Printed Prescription Images: 200 images, YOLO medicine-name bounding boxes, CC BY 4.0. https://data.mendeley.com/datasets/k62rfd23kz/2 (Saha et al., 2026, DOI 10.17632/k62rfd23kz.2). Boxes help detection, not transcription supervision or dosage detection by themselves.
- Model card: https://huggingface.co/microsoft/trocr-base-handwritten (IAM English handwriting; single text-line images).

For a defensible research experiment, freeze independent train/validation/test groups by prescription/writer where possible. Avoid overlapping sources and duplicates. Fine-tune on manually checked cropped line/word images; include numbers, units and dosage notation. Report character error rate (CER), word error rate (WER), exact drug/dose transcription match and end-to-end entity precision/recall/F1 against manually annotated gold transcripts. Evaluate unedited OCR separately from human-corrected OCR and text-only NER. Compare printed and handwritten cases separately. Existing synthetic text F1 88.73% is not image performance.

## Verification

Seven new automated tests passed (crop, rotation, line detection, blank input, mocked transcription, single-line path, missing dependency). Python compilation passed. No actual TrOCR checkpoint inference or Streamlit browser session was executed in the delivery environment (Transformers/Streamlit absent). Actual handwriting accuracy is unknown. The patch does not contain datasets, trained handwriting model weights or a training notebook.
