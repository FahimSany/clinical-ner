"""Shared, offset-preserving data and evaluation contract. No clinical advice."""
from __future__ import annotations
import hashlib, json, random, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import regex

LABELS = ['O','B-DRUG','I-DRUG','B-DOSAGE','I-DOSAGE']
TYPES = ('DRUG','DOSAGE')
TOKEN = regex.compile(r'\p{L}[\p{L}\p{M}]*|\p{N}+(?:[.,]\p{N}+)*|[^\s]')
ROOT = Path(__file__).resolve().parents[1]

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8'); temp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def tokenize(text):
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]

def validate(record):
    """Require non-overlapping, exact, half-open Unicode character spans."""
    text = record.get('text'); ents = record.get('entities')
    if not isinstance(text, str) or not text.strip() or not isinstance(ents, list):
        raise ValueError('Missing text or entity list')
    words = tokenize(text)
    starts, ends = {x[1] for x in words}, {x[2] for x in words}
    prior = 0
    if any(not isinstance(e, dict) or type(e.get('start')) is not int or type(e.get('end')) is not int or e.get('label') not in TYPES for e in ents):
        raise ValueError('Invalid span fields or entity type')
    for e in sorted(ents,key=lambda e:e['start']):
        a,b = e['start'],e['end']
        if not (prior <= a < b <= len(text)) or a not in starts or b not in ends:
            raise ValueError('Overlap, out-of-bounds or non-token-aligned span')
        if 'text' in e and e['text'] != text[a:b]: raise ValueError('Span text mismatch')
        prior = b
    return record

def bio(record):
    validate(record); words = tokenize(record['text']); tags = ['O'] * len(words)
    for e in record['entities']:
        indices = [i for i,(_,a,b) in enumerate(words) if e['start'] <= a and b <= e['end']]
        for j,i in enumerate(indices): tags[i] = ('B-' if j == 0 else 'I-')+e['label']
    return words,tags

def align(word_ids,tags):
    out=[]; previous=None
    for i in word_ids:
        if i is None: out.append(-100)
        else:
            tag=tags[i]
            if i == previous and tag.startswith('B-'): tag='I-'+tag[2:]
            out.append(LABELS.index(tag))
        previous=i
    return out

def decode(text, words, tags, scores=None):
    """Repair orphan I as B, then reconstruct exact text slices."""
    if len(words)!=len(tags) or (scores is not None and len(scores)!=len(words)): raise ValueError('Length mismatch')
    out=[]; active=None; conf=[]
    def flush():
        if active:
            result=dict(active); result['text']=text[result['start']:result['end']]
            result['confidence']=round(sum(conf)/len(conf),5) if conf else None
            out.append(result)
    for i,((_,a,b),tag) in enumerate(zip(words,tags)):
        if tag == 'O': flush(); active=None; conf=[]; continue
        if tag not in LABELS: raise ValueError('Unknown BIO tag')
        typ=tag[2:]
        if tag.startswith('B-') or not active or active['label']!=typ:
            flush(); active={'start':a,'end':b,'label':typ}; conf=[]
        else: active['end']=b
        if scores is not None: conf.append(float(scores[i]))
    flush(); return out

def span_set(ents): return {(e['start'],e['end'],e['label']) for e in ents}

def evaluate(records,predictions):
    if len(records)!=len(predictions): raise ValueError('Prediction count mismatch')
    counts={k:Counter() for k in ('overall',*TYPES)}; errors=Counter()
    for r,p in zip(records,predictions):
        gold=span_set(r['entities']); guess=span_set(p)
        for k,c in counts.items():
            g={x for x in gold if k=='overall' or x[2]==k}; y={x for x in guess if k=='overall' or x[2]==k}
            c.update(tp=len(g&y),fp=len(y-g),fn=len(g-y))
        # Mutually exclusive diagnostic categories, one-to-one matching of residuals.
        missing=gold-guess; extra=guess-gold
        for x in sorted(extra.copy()):
            same=next((g for g in sorted(missing) if g[:2]==x[:2]),None)
            if same: errors['type_mismatch']+=1; missing.remove(same); extra.remove(x)
        for x in sorted(extra.copy()):
            overlaps=[g for g in missing if g[2]==x[2] and min(g[1],x[1])>max(g[0],x[0])]
            if overlaps:
                g=max(sorted(overlaps),key=lambda g:min(g[1],x[1])-max(g[0],x[0])); missing.remove(g);extra.remove(x);errors['boundary_error']+=1
        errors['false_positive']+=len(extra); errors['false_negative']+=len(missing)
    result={}
    for k,c in counts.items():
        tp,fp,fn=(c[x] for x in ('tp','fp','fn')); p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
        result[k]={'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0.,'tp':tp,'fp':fp,'fn':fn,'support':tp+fn}
    return {'metrics':result,'errors':{k:errors[k] for k in ('type_mismatch','boundary_error','false_positive','false_negative')},'records':len(records)}

def prepare(path, split_path, seed=42, *, allow_demo=False):
    """Freeze split with group and normalized-text duplicate constraints; reject invalid data."""
    records=read_json(path)
    if not isinstance(records,list) or len(records)<10: raise ValueError('At least 10 records required; real benchmark needs substantially more.')
    ids=set(); seen={}; clean=[]
    for i,r in enumerate(records):
        try: validate(r)
        except (ValueError,AttributeError,TypeError): raise ValueError(f'Invalid annotation at record index {i}; correct before training.') from None
        if not allow_demo and r.get('review_status')!='reviewed': raise ValueError(f'Record index {i} is not human-reviewed. Use review workflow first.')
        if not allow_demo and (r.get('source_kind')!='real_transcription' or not r.get('source')): raise ValueError(f'Record index {i} lacks real-transcription provenance.')
        rid=str(r.get('id',i))
        if rid in ids: raise ValueError('Duplicate record ID')
        ids.add(rid)
        key=r['text']; spans=span_set(r['entities'])
        if key in seen and seen[key]!=spans: raise ValueError('Conflicting annotations on duplicate text')
        seen[key]=spans
        clean.append(dict(r,id=rid))
    # Union duplicate normalized texts and source/document groups to avoid cross-partition leakage.
    parent=list(range(len(clean))); anchors={}
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,r in enumerate(clean):
        keys=[('text',normalize(r['text']))]
        if r.get('group_id'): keys.append(('group',str(r['group_id'])))
        for k in keys:
            if k in anchors: parent[find(i)]=find(anchors[k])
            else: anchors[k]=i
    groups=defaultdict(list)
    for i,r in enumerate(clean):groups[find(i)].append(r['id'])
    group_list=list(groups.values())
    if len(group_list)<3: raise ValueError('Need three or more independent document groups')
    # Fixed 80/10/10 by independent group; record proportions may differ.
    random.Random(seed).shuffle(group_list); n=len(group_list); nv=max(1,round(n*.1)); nt=max(1,round(n*.1)); ntr=n-nv-nt
    partitions={'train':sum(group_list[:ntr],[]),'validation':sum(group_list[ntr:ntr+nv],[]),'test':sum(group_list[ntr+nv:],[])}
    manifest={'dataset_sha256':sha(path),'seed':seed,'groups':n,'split_unit':'document/normalized text groups','target_ratios':[.8,.1,.1],'partitions':partitions,'data_scope':'synthetic_demo' if allow_demo else 'human_reviewed_real_transcriptions'}
    split_path=Path(split_path)
    if split_path.exists() and read_json(split_path)!=manifest: raise ValueError('Frozen split differs; use a new versioned split path.')
    if not split_path.exists(): write_json(split_path,manifest)
    byid={r['id']:r for r in clean}; split={k:[byid[i] for i in v] for k,v in partitions.items()}
    return split,manifest

def stats(records):
    tags=Counter(); ents=Counter()
    for r in records:
        tags.update(bio(r)[1]); ents.update(e['label'] for e in r['entities'])
    return {'records':len(records),'tokens':sum(tags.values()),'tags':dict(tags),'entities':dict(ents)}
