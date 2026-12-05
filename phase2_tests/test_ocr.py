import io
import shutil
from pathlib import Path
import pytest
from PIL import Image
from clinical_ner.ocr import OCRError, load_image, parse_tsv, preprocess, recognize
from clinical_ner.core import ROOT
from clinical_ner.demo import DemoModel
from clinical_ner.kb import load_kb

SAMPLE=ROOT/'data/examples/printed_prescription_sample.png'

def test_image_validation():
    for data in (b'', b'not an image'):
        with pytest.raises(OCRError):load_image(data)
    assert load_image(SAMPLE.read_bytes()).mode=='RGB'

def test_transparency_and_rotation():
    im=Image.new('RGBA',(20,30),(0,0,0,0));buf=io.BytesIO();im.save(buf,format='PNG')
    rgb=load_image(buf.getvalue());assert rgb.getpixel((0,0))==(255,255,255)
    assert preprocess(rgb,90,False).size==(30,20)

def test_tsv_preserves_line_order():
    h='level\tpage_num\tblock_num\tpar_num\tline_num\tconf\ttext\n'
    r=parse_tsv(h+'5\t1\t1\t1\t1\t90\tNapa\n5\t1\t1\t1\t1\t80\t500mg\n5\t1\t1\t1\t2\t100\tSeclo\n')
    assert r=={'text':'Napa 500mg\nSeclo','mean_word_confidence':90.0,'word_count':3}

def test_missing_language(monkeypatch):
    monkeypatch.setattr('clinical_ner.ocr.installed_languages',lambda:{'eng'})
    with pytest.raises(OCRError,match='ben'):recognize(SAMPLE.read_bytes(),'eng+ben')

def test_invalid_settings():
    with pytest.raises(OCRError):recognize(SAMPLE.read_bytes(),'unknown')

@pytest.mark.skipif(not shutil.which('tesseract'),reason='local OCR engine not installed')
def test_real_ocr_and_demo_inference():
    r=recognize(SAMPLE.read_bytes());text=r['text']
    assert 'Napa Extra 500 mg.' in text and 'Seclo 20 mg' in text
    entities=load_kb().enrich(DemoModel(ROOT/'artifacts/demo/model.json').predict(text))
    assert {('Napa Extra','DRUG'),('Seclo','DRUG'),('500 mg','DOSAGE'),('20 mg','DOSAGE')} <= {(e['text'],e['label']) for e in entities}
    assert all(text[e['start']:e['end']]==e['text'] for e in entities)
