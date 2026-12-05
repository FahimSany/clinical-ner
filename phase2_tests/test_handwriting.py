import io
import pytest
from PIL import Image, ImageDraw
from clinical_ner.handwriting import crop_region,line_regions,recognize_handwriting
from clinical_ner.ocr import OCRError

def fixture_image():
    image=Image.new('RGB',(300,200),'white');d=ImageDraw.Draw(image)
    d.rectangle((25,35,180,50),fill='black');d.rectangle((20,110,250,128),fill='black')
    return image

def payload():
    b=io.BytesIO();fixture_image().save(b,format='PNG');return b.getvalue()

def test_lines():
    boxes=line_regions(fixture_image());assert len(boxes)==2;assert boxes[0][3]<boxes[1][1]

def test_crop():
    assert crop_region(fixture_image(),(0,0,50,50)).size==(150,100)
    assert crop_region(fixture_image(),rotation=90).size==(200,300)

def test_bad_crop():
    with pytest.raises(OCRError):crop_region(fixture_image(),(50,0,50,100))

def test_blank():
    with pytest.raises(OCRError):line_regions(Image.new('RGB',(100,100),'white'))

def test_mock_transcription():
    words=iter(['Sample A','Sample B'])
    result=recognize_handwriting(payload(),decoder=lambda im,model:next(words))
    assert result['text']=='Sample A\nSample B';assert result['mean_word_confidence'] is None

def test_single_line():
    r=recognize_handwriting(payload(),single_line=True,decoder=lambda im,model:'sample')
    assert r['line_count']==1

def test_missing_dependency():
    def bad(*args):raise ModuleNotFoundError(name='transformers')
    with pytest.raises(OCRError,match='transformers'):recognize_handwriting(payload(),single_line=True,decoder=bad)
