"""Local OCR adapter. Images go to Tesseract via stdin; no image files or raw-text logs."""
import csv
import io
import os
from pathlib import Path
import shutil
import subprocess
import warnings
from PIL import Image, ImageOps

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 24_000_000

class OCRError(RuntimeError):
    """Safe error message suitable for the UI."""

def executable():
    candidate = os.environ.get('TESSERACT_CMD') or shutil.which('tesseract')
    if not candidate and os.name == 'nt':
        for folder in (os.environ.get('ProgramFiles'), os.environ.get('ProgramFiles(x86)')):
            if folder:
                p = Path(folder) / 'Tesseract-OCR' / 'tesseract.exe'
                if p.is_file():
                    candidate = str(p)
                    break
    if not candidate:
        raise OCRError('Tesseract is not installed or not on PATH. See OCR_SETUP.md.')
    return candidate

def invoke(args, payload=None, timeout=90):
    try:
        result = subprocess.run([executable(), *args], input=payload, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise OCRError('OCR could not run or timed out. Check Tesseract installation and image size.') from None
    if result.returncode:
        raise OCRError('Tesseract failed. Check language packs and installation.')
    return result.stdout.decode('utf-8', errors='replace')

def installed_languages():
    return set(invoke(['--list-langs'], timeout=10).splitlines()[1:])

def load_image(payload):
    if not payload or len(payload) > MAX_BYTES:
        raise OCRError('Upload a nonempty image of at most 25 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as im:
                if im.format not in {'PNG', 'JPEG', 'WEBP'}:
                    raise OCRError('Use a PNG, JPEG or WebP image.')
                if im.width * im.height > MAX_PIXELS:
                    raise OCRError('Image exceeds 24 megapixels. Resize it locally first.')
                image = ImageOps.exif_transpose(im).convert('RGBA')
                white = Image.new('RGBA', image.size, 'white')
                return Image.alpha_composite(white, image).convert('RGB')
    except OCRError:
        raise
    except Exception:
        raise OCRError('Invalid or unsupported image. Try another PNG or JPEG.') from None

def preprocess(image, rotation=0, enhance=True):
    if rotation not in (0, 90, 180, 270):
        raise OCRError('Invalid rotation.')
    image = image.rotate(-rotation, expand=True)
    if enhance:
        image = ImageOps.autocontrast(ImageOps.grayscale(image))
        if max(image.size) < 1600:
            ratio = min(2, 1600/max(image.size))
            image = image.resize(tuple(round(s*ratio) for s in image.size), Image.Resampling.LANCZOS)
    return image

def parse_tsv(raw):
    lines = {}
    scores = []
    for row in csv.DictReader(io.StringIO(raw), delimiter='\t', quoting=csv.QUOTE_NONE):
        if row.get('level') != '5':
            continue
        text = (row.get('text') or '').strip()
        if not text:
            continue
        key = tuple(row.get(k) for k in ('page_num','block_num','par_num','line_num'))
        lines.setdefault(key, []).append(text)
        try:
            score = float(row['conf'])
            if 0 <= score <= 100:
                scores.append(score)
        except (KeyError, TypeError, ValueError):
            pass
    return {'text': '\n'.join(' '.join(words) for words in lines.values()),
            'mean_word_confidence': round(sum(scores)/len(scores), 1) if scores else None,
            'word_count': sum(map(len, lines.values()))}

def recognize(payload, language='eng', rotation=0, enhance=True, psm=6):
    if language not in {'eng', 'ben', 'eng+ben'} or psm not in {3, 6, 11}:
        raise OCRError('Unsupported OCR settings.')
    image = preprocess(load_image(payload), rotation, enhance)
    missing = set(language.split('+')) - installed_languages()
    if missing:
        raise OCRError('Missing Tesseract language packs: '+', '.join(sorted(missing))+'. See OCR_SETUP.md.')
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    result = parse_tsv(invoke(['stdin','stdout','-l',language,'--psm',str(psm),'tsv'], stream.getvalue()))
    if not result['text'].strip():
        raise OCRError('No text recognized. Try a clearer image, rotation, or another layout.')
    if len(result['text']) > 12000:
        raise OCRError('Recognized text exceeds 12,000 characters. Crop to the medication area.')
    return result
