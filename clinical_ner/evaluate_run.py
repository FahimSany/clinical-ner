"""Final frozen test evaluation for a completed --skip-test training run."""
import argparse
from pathlib import Path
from .core import ROOT, read_json, write_json, prepare, evaluate, sha
from .transformer import TransformerPredictor

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--data',required=True);p.add_argument('--split',required=True);a=p.parse_args(); run=Path(a.run); report=read_json(run/'metrics.json');config=report['config']
    if report.get('status')!='complete' or report.get('test') is not None:raise SystemExit('Run must be complete and not already test-evaluated.')
    if sha(a.data)!=config['dataset_sha256'] or sha(a.split)!=config['split_sha256']:raise SystemExit('Frozen dataset or split changed.')
    split,_=prepare(a.data,a.split,allow_demo=config['data_scope']=='synthetic_demo'); model=TransformerPredictor(run/'best',max_length=config['max_length']);report['test']=evaluate(split['test'],[model.predict(r['text']) for r in split['test']]);write_json(run/'metrics.json',report);print('Final held-out test metrics saved.')
if __name__=='__main__':main()
