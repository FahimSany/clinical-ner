"""Experimental local English handwriting recognition; no patient data sent to services."""
from functools import lru_cache
from pathlib import Path
import os
import numpy as np
from PIL import Image, ImageOps
from .ocr import OCRError, load_image

DEFAULT_MODEL = 'microsoft/trocr-base-handwritten'
LOCAL_MODEL = Path(__file__).resolve().parents[1] / 'artifacts' / 'handwriting' / 'best'


def crop_region(image, region=(0, 0, 100, 100), rotation=0):
    if rotation not in (0, 90, 180, 270):
        raise OCRError('Invalid rotation.')
    left, top, right, bottom = region
    if not (0 <= left < right <= 100 and 0 <= top < bottom <= 100):
        raise OCRError('Select a nonempty medication region.')
    image = image.rotate(-rotation, expand=True, fillcolor='white')
    w, h = image.size
    bounds = (int(w*left/100), int(h*top/100), round(w*right/100), round(h*bottom/100))
    if bounds[2]-bounds[0] < 12 or bounds[3]-bounds[1] < 12:
        raise OCRError('Selected crop is too small.')
    return image.crop(bounds)


def line_regions(image):
    """Row-projection heuristic for well separated horizontal lines, not layout OCR."""
    gray = ImageOps.autocontrast(ImageOps.grayscale(image))
    a = np.asarray(gray)
    h, w = a.shape
    # Avoid thin paper borders. A robust threshold rejects faint background.
    ink = a < 150
    border = max(1, w//100)
    if w > 2*border:
        ink = ink[:, border:w-border]
    active = ink.sum(axis=1) >= max(2, int(w*.008))
    rows = np.flatnonzero(active)
    if not len(rows):
        raise OCRError('No clear text lines found. Crop a single handwritten line instead.')
    # Bridge short gaps between ascenders, dots, and letter bodies.
    gap = max(3, min(15, round(h*.008)))
    groups = np.split(rows, np.where(np.diff(rows) > gap)[0]+1)
    spans = [(int(g[0]), int(g[-1])+1) for g in groups if len(g)>=3]
    if not spans or len(spans)>30:
        raise OCRError('Automatic line detection is uncertain. Use single-line crop mode.')
    boxes=[]
    for i,(y0,y1) in enumerate(spans):
        pad=max(4,round((y1-y0)*.18))
        top=max(0,y0-pad, (spans[i-1][1]+y0)//2 if i else 0)
        bottom=min(h,y1+pad,(y1+spans[i+1][0])//2 if i+1<len(spans) else h)
        boxes.append((0,top,w,bottom))
    return boxes


def prepare_line(image):
    # Keep original letter shapes and add a modest white margin.
    return ImageOps.expand(image.convert('RGB'), border=max(4, round(image.height*.07)), fill='white')


@lru_cache(maxsize=2)
def load_engine(model_id):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    device='cuda' if torch.cuda.is_available() else 'cpu'
    processor=TrOCRProcessor.from_pretrained(model_id)
    model=VisionEncoderDecoderModel.from_pretrained(model_id).to(device).eval()
    return processor,model,device


def decode_line(image, model_id):
    import torch
    processor,model,device=load_engine(model_id)
    pixels=processor(images=prepare_line(image),return_tensors='pt').pixel_values.to(device)
    with torch.inference_mode():
        ids=model.generate(pixels,max_new_tokens=128,num_beams=3)
    return processor.batch_decode(ids,skip_special_tokens=True)[0].strip()


def recognize_handwriting(payload, region=(0,0,100,100), rotation=0, single_line=False, decoder=None):
    image=crop_region(load_image(payload),region,rotation)
    boxes=[(0,0,*image.size)] if single_line else line_regions(image)
    model_id=str(LOCAL_MODEL) if (LOCAL_MODEL/'config.json').is_file() else DEFAULT_MODEL
    decoder=decoder or decode_line
    try:
        lines=[decoder(image.crop(box),model_id).strip() for box in boxes]
    except ModuleNotFoundError as exc:
        raise OCRError('Missing handwriting dependency: '+str(exc.name)+'. Install requirements-ml.txt.') from None
    except Exception as exc:
        raise OCRError('Handwriting model could not run ('+type(exc).__name__+'). Check the model download, dependencies and available memory.') from None
    text='\n'.join(line for line in lines if line)
    if not text or len(text)>12000:
        raise OCRError('No usable transcription. Try a smaller or clearer single-line crop.')
    return {'text':text,'mean_word_confidence':None,'word_count':len(text.split()),'engine':'TrOCR','line_count':len(boxes),'empty_lines':sum(not line for line in lines),'model':model_id}
