"""Local command-line prediction. Use --file to avoid putting sensitive text in shell history."""
import argparse,json,sys
from pathlib import Path
from .core import ROOT,read_json
from .demo import DemoModel
from .kb import load_kb
from .transformer import TransformerPredictor

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='demo');s=p.add_mutually_exclusive_group(required=True);s.add_argument('--text');s.add_argument('--file');a=p.parse_args()
    if not a.run.replace('-','').replace('_','').isalnum():p.error('Invalid run name')
    text=a.text if a.text is not None else Path(a.file).read_text(encoding='utf-8');report=read_json(ROOT/'artifacts'/a.run/'metrics.json')
    if a.run!='demo' and report.get('status')!='complete':raise SystemExit('Run is not complete')
    predictor=DemoModel(ROOT/'artifacts/demo/model.json') if a.run=='demo' else TransformerPredictor(ROOT/'artifacts'/a.run/'best',max_length=report['config']['max_length'])
    print(json.dumps({'model':report['model'],'scope':report['scope'],'entities':load_kb().enrich(predictor.predict(text))},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
