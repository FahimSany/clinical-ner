"""Shared Hugging Face token-classification inference/training adapter.
Pretokenized words keep original offsets; long records are chunked without truncation.
"""
from .core import LABELS, tokenize, align, decode

MODELS={'biobert':'dmis-lab/biobert-v1.1','mbert':'bert-base-multilingual-cased','xlmr':'xlm-roberta-base','clinicalbert':'emilyalsentzer/Bio_ClinicalBERT'}

def chunks(tokenizer,words,tags=None,max_length=128):
    if not words:return []
    # Count each pretokenized word's pieces with the same fast tokenizer used for training/inference.
    enc=tokenizer([x[0] for x in words],is_split_into_words=True,add_special_tokens=False,truncation=False,verbose=False)
    counts=[0]*len(words)
    for idx in enc.word_ids():
        if idx is not None: counts[idx]+=1
    budget=max_length-tokenizer.num_special_tokens_to_add(pair=False)
    if budget<1 or any(n<1 or n>budget for n in counts): raise ValueError('A word cannot fit in the selected tokenizer window')
    windows=[]; start=0
    while start<len(words):
        end=start; size=0
        while end<len(words) and size+counts[end]<=budget: size+=counts[end];end+=1
        encoding=tokenizer([w[0] for w in words[start:end]],is_split_into_words=True,truncation=False)
        if len(encoding['input_ids'])>max_length: raise ValueError('Tokenizer window exceeds limit; no text was truncated')
        ids=encoding.word_ids(); first=[]; seen=set()
        for k,v in enumerate(ids):
            if v is not None and v not in seen: first.append((k,start+v));seen.add(v)
        if len(first)!=end-start:raise ValueError('Tokenizer did not preserve all word positions')
        features={k:v for k,v in encoding.items() if k in tokenizer.model_input_names}
        if tags is not None:features['labels']=align(ids,tags[start:end])
        windows.append((features,first));start=end
    return windows

class TransformerPredictor:
    def __init__(self,checkpoint,device='auto',max_length=128):
        import torch
        from transformers import AutoTokenizer,AutoModelForTokenClassification
        self.torch=torch;self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else torch.device(device)
        self.tokenizer=AutoTokenizer.from_pretrained(str(checkpoint),use_fast=True,local_files_only=True)
        self.model=AutoModelForTokenClassification.from_pretrained(str(checkpoint),local_files_only=True).to(self.device).eval()
        self.max_length=max_length
        if not self.tokenizer.is_fast: raise ValueError('Fast tokenizer required')
        if [self.model.config.id2label[i] for i in range(len(LABELS))]!=LABELS:raise ValueError('Checkpoint label map does not match project contract')
    def predict(self,text):
        words=tokenize(text); tags=['O']*len(words); scores=[0.]*len(words)
        for features,first in chunks(self.tokenizer,words,max_length=self.max_length):
            tensors={k:self.torch.tensor([v],device=self.device) for k,v in features.items()}
            with self.torch.inference_mode(): probs=self.model(**tensors).logits[0].softmax(-1).cpu()
            for k,i in first:
                p,c=probs[k].max(0); tags[i]=LABELS[int(c)];scores[i]=float(p)
        return decode(text,words,tags,scores)
