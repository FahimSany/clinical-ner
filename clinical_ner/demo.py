"""Small trained offline baseline. Never presented as BioBERT or clinical evidence."""
import csv, random, re
import numpy as np
from .core import ROOT, tokenize, bio, decode, prepare, evaluate, stats, write_json, read_json, sha

# Educational strings, not prescriptions or recommended doses.
NAMES=['Napa','Napa Extra','Ace','Seclo','Amoxin','A-Cold','A-Clox','Metrolin','Paracetamol','Amoxicillin','Omeprazole','Metformin','Bromhexine Hydrochloride','Cloxacillin Sodium','Aspirin','Ibuprofen','Cetirizine','Loratadine','Fexofenadine','Azithromycin','Cefixime','Cefuroxime','Pantoprazole','Esomeprazole','Losartan','Amlodipine','Atorvastatin','Rosuvastatin','Montelukast','Salbutamol','Fluconazole','Clotrimazole','Doxycycline','Ciprofloxacin','Calcium Carbonate','Vitamin D3','Folic Acid','Ferrous Sulfate','নাপা','প্যারাসিটামল','সেকলো','অ্যামোক্সিসিলিন','ওমিপ্রাজল','মেটফরমিন','অ্যাসপিরিন','সিট্রিজিন','আইবুপ্রোফেন','অ্যাজিথ্রোমাইসিন','লোরাটাডিন','ফেক্সোফেনাডিন']
TEMPLATES=['Record: {drug} {dose}.','Medication listed: {drug}; strength {dose}.','Rx text example: Tab. {drug} {dose}','{drug} ({dose}) noted in record','নমুনা: {drug} {dose} লেখা আছে','Listed {dose} of {drug}.','Drug name: {drug}, dose field: {dose}','Previous record mentions {drug} without a dose.','নাম {drug} — পরিমাণ {dose}','{drug} {dose}; note reviewed.']
DOSES=['5 mg','10mg','20 mg','250 mg','500mg','2 mL','0.5 mg','125 mg/5 mL','2 tablets','৫ মিগ্রা','১০ মিলি','1 g','100 IU']

def generate(path):
    rng=random.Random(42); rows=[]
    for i,name in enumerate(NAMES):
        for j,t in enumerate(TEMPLATES):
            dose=rng.choice(DOSES); text=t.format(drug=name,dose=dose); a=text.index(name); ents=[{'start':a,'end':a+len(name),'label':'DRUG'}]
            if '{dose}' in t:
                b=text.index(dose); ents.append({'start':b,'end':b+len(dose),'label':'DOSAGE'})
            rows.append({'id':f's{i}-{j}','group_id':f'drug-{i}','text':text,'entities':sorted(ents,key=lambda e:e['start']),'source_kind':'synthetic_demo','review_status':'synthetic','source':'Generated educational template'})
    for i in range(30):
        text=f'Example note {i+1}: record checked; no medication text.'
        rows.append({'id':f'n{i}','group_id':f'negative-{i}','text':text,'entities':[],'source_kind':'synthetic_demo','review_status':'synthetic','source':'Generated negative example'})
    write_json(path,rows)
    return rows

def features(words,i):
    word=words[i][0]; lo=word.casefold(); prev=words[i-1][0].casefold() if i else '<BOS>'; nxt=words[i+1][0].casefold() if i+1<len(words) else '<EOS>'
    def shape(w): return ''.join('d' if c.isdigit() else 'x' if c.isalpha() else c for c in w)[:12]
    f={'bias':1.,'word='+lo:1.,'prev='+prev:1.,'next='+nxt:1.,'shape='+shape(word):1.,'prevshape='+shape(prev):1.,'nextshape='+shape(nxt):1.,'isnum='+str(any(c.isdigit() for c in word)):1.,'upper='+str(word[:1].isupper()):1.,'bangla='+str(any('\u0980'<=c<='\u09ff' for c in word)):1.,'len='+str(min(len(word),12)):1.}
    for n in (1,2,3): f['pre='+lo[:n]]=1.; f['suf='+lo[-n:]]=1.
    return f

class DemoModel:
    def __init__(self,path):
        a=read_json(path); self.classes=a['classes']; self.vocab=a['vocabulary']; self.w=np.asarray(a['coef']);self.b=np.asarray(a['intercept'])
    def predict(self,text):
        words=tokenize(text); tags=[]; scores=[]
        for i in range(len(words)):
            idx=[self.vocab[k] for k in features(words,i) if k in self.vocab]; z=self.w[:,idx].sum(axis=1)+self.b; p=np.exp(z-z.max()); p/=p.sum(); c=int(p.argmax());tags.append(self.classes[c]);scores.append(p[c])
        return decode(text,words,tags,scores)

def train_demo(root=ROOT):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    data=root/'data/demo/synthetic_prescriptions.json'; generate(data)
    split,manifest=prepare(data,root/'data/demo/split.json',allow_demo=True)
    x=[];y=[]
    for r in split['train']:
        words,tags=bio(r); x.extend(features(words,i) for i in range(len(words))); y.extend(tags)
    vector=DictVectorizer(); X=vector.fit_transform(x); model=LogisticRegression(max_iter=500,random_state=42,C=2.0); model.fit(X,y)
    path=root/'artifacts/demo/model.json'; write_json(path,{'model_type':'multinomial_logistic_token_classifier','classes':model.classes_.tolist(),'vocabulary':vector.vocabulary_,'coef':model.coef_.tolist(),'intercept':model.intercept_.tolist()})
    predictor=DemoModel(path)
    report={'model':'Offline logistic-regression demo (NOT BioBERT)','scope':'SYNTHETIC TEMPLATE TEST ONLY; not clinical performance','dataset_sha256':sha(data),'seed':42,'split_stats':{k:stats(v) for k,v in split.items()},'validation':evaluate(split['validation'],[predictor.predict(r['text']) for r in split['validation']]),'test':evaluate(split['test'],[predictor.predict(r['text']) for r in split['test']])}
    write_json(root/'artifacts/demo/metrics.json',report); return report

if __name__=='__main__':
    report=train_demo(); print('Demo trained:',report['split_stats']); print('Synthetic test:',report['test']['metrics']['overall'])
