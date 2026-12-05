"""Reproducible BioBERT fine-tuning; validation selects checkpoint; test scored once.
Run python -m clinical_ner.train --data data/local/reviewed.json --model biobert.
"""
import argparse, math, random, time, platform
from collections import Counter
from pathlib import Path
from .core import ROOT, LABELS, prepare, bio, decode, evaluate, stats, write_json, sha
from .transformer import MODELS, chunks, TransformerPredictor

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default=str(ROOT/'data/local/reviewed.json'));p.add_argument('--split',default=str(ROOT/'data/local/split_v1.json'));p.add_argument('--model',choices=MODELS,default='biobert');p.add_argument('--revision',default='main',help='Hugging Face model revision (pin a commit for reproducibility)');p.add_argument('--pretrained',help='Optional local pretrained directory');p.add_argument('--run-name');p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--eval-batch-size',type=int,default=32);p.add_argument('--loss',choices=['baseline','class_weighted','focal'],default='baseline');p.add_argument('--local-files-only',action='store_true');p.add_argument('--synthetic-smoke',action='store_true',help='Explicit synthetic-only experiment; never clinical metrics');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--skip-test',action='store_true',help='Use validation only during development; test separately after configuration frozen');a=p.parse_args()
    if a.epochs<1 or min(a.batch_size,a.eval_batch_size)<1: p.error('Epochs and batch sizes must be positive')
    name=a.run_name or (a.model+('_synthetic' if a.synthetic_smoke else ''))
    if not name.replace('_','').replace('-','').isalnum():p.error('Invalid run name')
    out=ROOT/'artifacts'/name
    if out.exists() and any(out.iterdir()):raise SystemExit('Run directory already exists; use a new --run-name to protect previous evidence.')
    split,manifest=prepare(a.data,a.split,seed=42,allow_demo=a.synthetic_smoke)
    for k in ['train','validation','test']:
        counts=stats(split[k])['entities']
        if not all(counts.get(t,0)>0 for t in ['DRUG','DOSAGE']):raise SystemExit(f'{k} lacks both entity types; acquire additional independent records and version a new dataset/split.')
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer,AutoModelForTokenClassification,DataCollatorForTokenClassification,get_linear_schedule_with_warmup
    import transformers
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    pretrained=a.pretrained or MODELS[a.model]
    tokenizer=AutoTokenizer.from_pretrained(pretrained,use_fast=True,local_files_only=a.local_files_only,revision=a.revision)
    if not tokenizer.is_fast:raise ValueError('Fast tokenizer required')
    model=AutoModelForTokenClassification.from_pretrained(pretrained,num_labels=5,id2label=dict(enumerate(LABELS)),label2id={v:i for i,v in enumerate(LABELS)},local_files_only=a.local_files_only,revision=a.revision).to(device)
    maxlen=128
    def build(records):
        out=[]
        for i,r in enumerate(records):
            words,tags=bio(r)
            out.extend((f,first,i) for f,first in chunks(tokenizer,words,tags,maxlen))
        return out
    train_windows=build(split['train']);val_windows=build(split['validation']); collate=DataCollatorForTokenClassification(tokenizer,padding=True,label_pad_token_id=-100,return_tensors='pt')
    def collate_rows(rows):return collate([r[0] for r in rows]),[(r[1],r[2]) for r in rows]
    gen=torch.Generator().manual_seed(a.seed)
    train_loader=DataLoader(train_windows,batch_size=a.batch_size,shuffle=True,generator=gen,collate_fn=collate_rows)
    val_loader=DataLoader(val_windows,batch_size=a.eval_batch_size,shuffle=False,collate_fn=collate_rows)
    def validation():
        model.eval(); records=split['validation']; words=[bio(r)[0] for r in records]; tags=[['O']*len(w) for w in words]
        with torch.inference_mode():
            for batch,metadata in val_loader:
                inputs={k:v.to(device) for k,v in batch.items() if k!='labels'}; labels=model(**inputs).logits.argmax(-1).cpu().tolist()
                for row,(first,i) in zip(labels,metadata):
                    for k,j in first:tags[i][j]=LABELS[row[k]]
        return evaluate(records,[decode(r['text'],w,t) for r,w,t in zip(records,words,tags)])
    counts=Counter(l for f,_,_ in train_windows for l in f['labels'] if l!=-100)
    weights=torch.tensor([sum(counts.values())/(len(LABELS)*max(counts[i],1)) for i in range(5)],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01);total=len(train_loader)*a.epochs;scheduler=get_linear_schedule_with_warmup(optimizer,math.ceil(total*.1),total)
    config={'model_key':a.model,'pretrained':pretrained,'requested_revision':a.revision,'resolved_revision':getattr(model.config,'_commit_hash',None),'max_length':maxlen,'labels':LABELS,'seed':a.seed,'split_seed':42,'epochs':a.epochs,'train_batch':a.batch_size,'eval_batch':a.eval_batch_size,'lr':2e-5,'weight_decay':.01,'warmup_ratio':.1,'early_stopping_patience':2,'loss':a.loss,'focal_gamma':2.,'checkpoint_metric':'validation_entity_f1','device':str(device),'torch':torch.__version__,'transformers':transformers.__version__,'python':platform.python_version(),'dataset_sha256':sha(a.data),'split_sha256':sha(a.split),'data_scope':manifest['data_scope']}
    out.mkdir(parents=True,exist_ok=True);write_json(out/'config.json',config);write_json(out/'split.json',manifest)
    report={'model':pretrained,'scope':manifest['data_scope'],'config':config,'split_stats':{k:stats(v) for k,v in split.items()},'history':[],'status':'training','test':None};write_json(out/'metrics.json',report)
    best=-1.; stale=0;started=time.time()
    for epoch in range(1,a.epochs+1):
        model.train();loss_sum=0.; steps=0
        for batch,_ in train_loader:
            batch={k:v.to(device) for k,v in batch.items()}; y=batch.pop('labels');logits=model(**batch).logits.reshape(-1,5);target=y.reshape(-1)
            if a.loss=='focal':
                mask=target!=-100; ce=torch.nn.functional.cross_entropy(logits[mask],target[mask],reduction='none');loss=((1-torch.exp(-ce))**2*ce).mean()
            else: loss=torch.nn.functional.cross_entropy(logits,target,ignore_index=-100,weight=weights if a.loss=='class_weighted' else None)
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step();loss_sum+=float(loss.detach());steps+=1
        result=validation();f1=result['metrics']['overall']['f1'];report['history'].append({'epoch':epoch,'train_loss':loss_sum/max(steps,1),'validation_f1':f1,'validation_precision':result['metrics']['overall']['precision'],'validation_recall':result['metrics']['overall']['recall']})
        if f1>best:
            best=f1;stale=0;model.save_pretrained(out/'best',safe_serialization=True);tokenizer.save_pretrained(out/'best');report['best_epoch']=epoch;report['validation']=result
        else: stale+=1
        write_json(out/'metrics.json',report);print(f'Epoch {epoch}: loss={loss_sum/max(steps,1):.4f}; val entity F1={f1:.4f}',flush=True)
        if stale>=2:break
    del model,optimizer,scheduler
    if device.type=='cuda':torch.cuda.empty_cache()
    if not a.skip_test:
        predictor=TransformerPredictor(out/'best',device=str(device),max_length=maxlen)
        report['test']=evaluate(split['test'],[predictor.predict(r['text']) for r in split['test']])
    report['status']='complete';report['elapsed_seconds']=round(time.time()-started,2);write_json(out/'metrics.json',report)
    print('Saved run:',out)
if __name__=='__main__':main()
