"""Optional LOCAL FastAPI adapter. Research only; no production auth/TLS."""
import os
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from clinical_ner.core import ROOT, read_json
from clinical_ner.demo import DemoModel
from clinical_ner.transformer import TransformerPredictor
from clinical_ner.kb import load_kb

app=FastAPI(title='Clinical Prescription NER — research only',version='2.0',description='Local extraction only. No diagnosis or prescribing. No clinical validation.')
class Request(BaseModel):
    text:str=Field(min_length=1,max_length=12000)
@lru_cache(maxsize=1)
def engine():
    run=os.environ.get('CLINICAL_NER_RUN','demo')
    if not run.replace('-','').replace('_','').isalnum():raise ValueError('Invalid run')
    report=read_json(ROOT/'artifacts'/run/'metrics.json')
    if run!='demo' and report.get('status')!='complete':raise ValueError('Incomplete run')
    model=DemoModel(ROOT/'artifacts/demo/model.json') if run=='demo' else TransformerPredictor(ROOT/'artifacts'/run/'best',max_length=report['config']['max_length'])
    return model,load_kb(),report
@app.get('/health')
def health():
    return {'status':'available','scope':'local_research_only'}
@app.post('/extract')
def extract(request:Request):
    if not request.text.strip():raise HTTPException(400,'Nonempty text required')
    try:
        model,kb,report=engine();return {'model':report['model'],'scope':report['scope'],'entities':kb.enrich(model.predict(request.text))}
    except Exception:raise HTTPException(503,'Model or reference data unavailable') from None
