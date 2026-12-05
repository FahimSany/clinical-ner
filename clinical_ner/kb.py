"""Local pharmaceutical terminology lookup; no dose or clinical validation."""
from pathlib import Path
import csv
from rapidfuzz import process, fuzz
from .core import ROOT, normalize

class KnowledgeBase:
    def __init__(self, names, source):
        self.names=sorted(set(n.strip() for n in names if isinstance(n,str) and n.strip()))
        self.exact=set(self.names); self.index={}
        for n in self.names: self.index.setdefault(normalize(n),[]).append(n)
        self.source=source
    def check(self,text):
        meta={'kb_source':self.source,'candidate':None,'similarity':None}
        if text in self.exact: return dict(meta,status='valid',match_method='exact',candidate=text,similarity=100.)
        key=normalize(text); matches=self.index.get(key,[])
        if len(matches)==1: return dict(meta,status='valid',match_method='normalized',candidate=matches[0],similarity=100.)
        if matches: return dict(meta,status='possible_match',match_method='ambiguous_normalized',candidate=' / '.join(matches[:3]),similarity=100.)
        match=process.extractOne(key,self.index.keys(),scorer=fuzz.ratio,score_cutoff=85) if len(key)>=4 else None
        if match: return dict(meta,status='possible_match',match_method='fuzzy',candidate=self.index[match[0]][0],similarity=round(match[1],2))
        return dict(meta,status='unknown',match_method='none')
    def enrich(self, entities):
        return [dict(e,**(self.check(e['text']) if e['label']=='DRUG' else {'status':'not_checked','match_method':'not_applicable','candidate':None,'similarity':None,'kb_source':self.source})) for e in entities]

def load_kb(path=None):
    path=Path(path) if path else ROOT/'data/local/medicine.csv'
    source='Bangladesh reference CSV (user-supplied or downloaded)' if path.exists() else 'Bundled Phase-I sample (synthetic reference, not authoritative)'
    if not path.exists(): path=ROOT/'data/raw/medicine.csv'
    names=[]
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        cols={normalize(c).replace('_',' '):c for c in (reader.fieldnames or [])}
        aliases=[cols[k] for k in ('brand name','brand','generic','generic name') if k in cols]
        if not aliases: raise ValueError('Medicine CSV requires brand name and/or generic column')
        for row in reader: names.extend(row.get(c,'') or '' for c in aliases)
    return KnowledgeBase(names,source)
