import csv,json
from pathlib import Path
import pytest
from clinical_ner.core import ROOT,LABELS,tokenize,validate,bio,decode,align,evaluate,prepare,read_json,write_json,span_set,stats
from clinical_ner.demo import DemoModel
from clinical_ner.kb import KnowledgeBase,load_kb
from clinical_ner.sources import suggest,import_transcripts
from clinical_ner.transformer import chunks

def record(text='Napa Extra 500mg',entities=None):
    return {'text':text,'entities':entities if entities is not None else [{'start':0,'end':10,'label':'DRUG'},{'start':11,'end':16,'label':'DOSAGE'}]}

def test_exact_offsets_bio_roundtrip():
    r=record();words,tags=bio(r);assert tags==['B-DRUG','I-DRUG','B-DOSAGE','I-DOSAGE'];assert span_set(decode(r['text'],words,tags))==span_set(r['entities'])

def test_bangla_unicode():
    text='নাপা ৫০০ মিগ্রা';r=record(text,[{'start':0,'end':4,'label':'DRUG'},{'start':5,'end':len(text),'label':'DOSAGE'}]);w,t=bio(r);assert [x['text'] for x in decode(text,w,t)]==['নাপা','৫০০ মিগ্রা']

@pytest.mark.parametrize('entities',[[{'start':1,'end':10,'label':'DRUG'}],[{'start':0,'end':50,'label':'DRUG'}],[{'start':0,'end':4,'label':'DISEASE'}],[{'start':0,'end':10,'label':'DRUG'},{'start':5,'end':10,'label':'DOSAGE'}],[{'start':0,'end':4,'label':'DRUG','text':'Wrong'}]])
def test_bad_annotations(entities):
    with pytest.raises(ValueError):validate(record(entities=entities))

def test_alignment():assert align([None,0,0,1,2,2,None],['B-DRUG','O','B-DOSAGE'])==[-100,1,2,0,3,4,-100]

def test_orphan_inside_repaired():assert decode('Napa',tokenize('Napa'),['I-DRUG'])[0]['text']=='Napa'

def test_exact_span_scoring():
    r=record();p=[{'start':0,'end':4,'label':'DRUG'},{'start':11,'end':16,'label':'DOSAGE'}];m=evaluate([r],[p]);assert m['metrics']['overall']['f1']==.5 and m['errors']['boundary_error']==1

def test_type_error():
    r=record();p=[{'start':0,'end':10,'label':'DOSAGE'}];m=evaluate([r],[p]);assert m['errors']['type_mismatch']==1 and m['errors']['false_negative']==1

def test_empty_prediction():assert evaluate([record()],[[]])['metrics']['overall']['recall']==0

def test_knowledgebase():
    k=KnowledgeBase(['Paracetamol','Napa'],'test');assert k.check('Napa')['status']=='valid';assert k.check('napa')['match_method']=='normalized';assert k.check('Paracetmol')['status']=='possible_match';assert k.check('mystery')['status']=='unknown';e=k.enrich([{'text':'Paracetmol','label':'DRUG'}])[0];assert e['text']=='Paracetmol' and e['candidate']=='Paracetamol'

def test_dose_not_clinically_checked():assert KnowledgeBase(['Napa'],'test').enrich([{'text':'500mg','label':'DOSAGE'}])[0]['status']=='not_checked'

def test_weak_labels():
    text='Napa Extra 500mg';es=suggest(text,KnowledgeBase(['Napa','Napa Extra'],'test'));assert [(text[e['start']:e['end']],e['label']) for e in es]==[('Napa Extra','DRUG'),('500mg','DOSAGE')]

def test_demo_artifacts():
    model=DemoModel(ROOT/'artifacts/demo/model.json');report=read_json(ROOT/'artifacts/demo/metrics.json');assert 'NOT BioBERT' in report['model'];assert report['test']['records']>0;pred=model.predict('Record: Napa Extra 500 mg.');assert pred and all(x['text']=='Record: Napa Extra 500 mg.'[x['start']:x['end']] for x in pred)

def test_frozen_splits(tmp_path):
    data=ROOT/'data/demo/synthetic_prescriptions.json';path=tmp_path/'split.json';s,m=prepare(data,path,allow_demo=True);assert sum(len(x) for x in s.values())==530
    groups=[{r['group_id'] for r in x} for x in s.values()];assert not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3));assert prepare(data,path,allow_demo=True)[1]==m
    with pytest.raises(ValueError):prepare(data,path,seed=12,allow_demo=True)

def test_refuse_unreviewed(tmp_path):
    with pytest.raises(ValueError,match='not human-reviewed'):prepare(ROOT/'data/demo/synthetic_prescriptions.json',tmp_path/'split.json')

def test_real_data_provenance(tmp_path):
    rows=read_json(ROOT/'data/demo/synthetic_prescriptions.json')[:10]
    for r in rows:r['review_status']='reviewed'
    data=tmp_path/'fake.json';write_json(data,rows)
    with pytest.raises(ValueError,match='provenance'):prepare(data,tmp_path/'split.json')

class Encoding(dict):
    def __init__(self,ids,words):super().__init__(input_ids=ids,attention_mask=[1]*len(ids));self.words=words
    def word_ids(self):return self.words
class FakeTokenizer:
    model_input_names=['input_ids','attention_mask']
    def num_special_tokens_to_add(self,pair=False):return 2
    def __call__(self,words,add_special_tokens=True,**kwargs):
        ids=[];w=[]
        for i,t in enumerate(words):
            count=2 if len(t)>3 else 1;ids.extend([3]*count);w.extend([i]*count)
        if add_special_tokens:ids=[1]+ids+[2];w=[None]+w+[None]
        return Encoding(ids,w)

def test_chunking_never_drops_words():
    w,t=bio(record());windows=chunks(FakeTokenizer(),w,t,max_length=5);assert all(len(f['input_ids'])<=5 for f,_ in windows);assert [i for _,first in windows for _,i in first]==list(range(len(w)));assert all(f['labels'][0]==-100 and f['labels'][-1]==-100 for f,_ in windows)

def test_unfit_word_fails():
    with pytest.raises(ValueError):chunks(FakeTokenizer(),tokenize('abcd'),max_length=3)

def test_import_rejects_missing_authorization(tmp_path):
    with pytest.raises(ValueError,match='Confirm'):import_transcripts(tmp_path/'x.csv',['text'],None,tmp_path/'out.json')

def test_demo_stats():
    data=read_json(ROOT/'data/demo/synthetic_prescriptions.json');s=stats(data);assert s['records']==530 and all(t in s['tags'] for t in LABELS)

def test_import_transcript_grouping_and_review_gate(tmp_path,monkeypatch):
    import clinical_ner.sources as src
    monkeypatch.setattr(src,'load_kb',lambda:KnowledgeBase(['Napa'],'test reference'))
    file=tmp_path/'transcriptions.csv'
    with file.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['document','en','bn']);w.writerow(['1','Napa 500mg','নমুনা Napa 500mg']);w.writerow(['2','Napa 20 mg',''])
    out=tmp_path/'pending.json';import_transcripts(file,['en','bn'],'document',out,acknowledged=True)
    r=read_json(out);assert len(r)==3 and r[0]['group_id']==r[1]['group_id']!=r[2]['group_id'];assert all(x['review_status']=='pending' for x in r);assert all(validate(x) for x in r)

def test_duplicate_groups_never_cross_splits(tmp_path):
    rows=read_json(ROOT/'data/demo/synthetic_prescriptions.json')[:100]
    duplicate=dict(rows[0],id='duplicate',group_id='new-group');rows.append(duplicate)
    data=tmp_path/'data.json';write_json(data,rows);split,_=prepare(data,tmp_path/'split.json',allow_demo=True)
    assert any({'duplicate',rows[0]['id']}<={r['id'] for r in v} for v in split.values())
