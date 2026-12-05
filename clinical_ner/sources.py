"""Acquire public reference files and prepare local transcript annotation proposals.
No patient text is sent to a third-party service; only public source files downloaded.
"""
import argparse, csv, hashlib, re, urllib.request, urllib.parse
from pathlib import Path
import regex
from .core import ROOT, write_json, read_json, sha, tokenize, validate, normalize
from .kb import load_kb

REF_REPO='https://huggingface.co/datasets/ArnobBot/Medicine-Dataset-of-Bangladesh'
REF_REV='b4597c574f1a9acce2a9f69feaec1927b0acd4dc'
TRANSCRIPT='https://data.mendeley.com/datasets/tg2hm7n2bs/2'
REFERENCE_FILES={'medicine.csv':'medicine.csv','generic.csv':'generic.csv','dosage form.csv':'dosage_form.csv','drug class.csv':'drug_class.csv','indication.csv':'indication.csv','manufacturer.csv':'manufacturer.csv'}
DOSE=regex.compile(r'(?<![\p{L}\p{N}])\p{N}+(?:[.,]\p{N}+)?\s*(?:mcg|µg|μg|mg|gm|kg|g|ml|mL|IU|units?|tablets?|capsules?|মিগ্রা|মিলিগ্রাম|মিলি|গ্রাম|ট্যাবলেট|ক্যাপসুল)(?:\s*/\s*\p{N}+(?:[.,]\p{N}+)?\s*(?:ml|mL|মিলি))?(?![\p{L}\p{N}])',regex.I)

def download_reference(dest=ROOT/'data/local'):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True); inventory=[]
    for remote,local in REFERENCE_FILES.items():
        url=f'{REF_REPO}/resolve/{REF_REV}/{urllib.parse.quote(remote)}?download=true'
        target=dest/local; temporary=target.with_suffix('.part')
        try:
            with urllib.request.urlopen(url,timeout=90) as r, temporary.open('wb') as f:
                while chunk:=r.read(1024*1024): f.write(chunk)
            with temporary.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.reader(f); header=next(reader); count=sum(1 for _ in reader)
            if not count or len(header)<2: raise ValueError('Not a non-empty CSV')
            if local=='medicine.csv' and not any(normalize(c).replace('_',' ')=='brand name' for c in header): raise ValueError('Unexpected medicine CSV schema')
            temporary.replace(target); inventory.append({'file':local,'rows':count,'sha256':sha(target),'url':url})
        finally:
            temporary.unlink(missing_ok=True)
    write_json(dest/'reference_manifest.json',{'source':REF_REPO,'revision':REF_REV,'license_as_listed':'MIT','upstream':'MedEx-derived public catalog; verify source terms before redistribution','files':inventory})
    print('Downloaded reference files:',[(x['file'],x['rows']) for x in inventory])

def suggest(text,kb):
    """Weak, conservative exact token sequence + numeric-unit proposals, NOT gold annotations."""
    tokens=tokenize(text); starts={a for _,a,b in tokens}; ends={b for _,a,b in tokens}
    found=[]
    if not hasattr(kb, '_proposal_index'):
        kb._proposal_index={}
        for name in kb.names:
            words=tuple(normalize(x[0]) for x in tokenize(name))
            if words and len(normalize(name))>=3: kb._proposal_index.setdefault(words[0],set()).add(words)
    by_first=kb._proposal_index
    normalized=[normalize(w) for w,_,_ in tokens]
    for i,word in enumerate(normalized):
        for name in by_first.get(word,()):
            j=i+len(name)
            if tuple(normalized[i:j])==name: found.append({'start':tokens[i][1],'end':tokens[j-1][2],'label':'DRUG'})
    for m in DOSE.finditer(text):
        if m.start() in starts and m.end() in ends: found.append({'start':m.start(),'end':m.end(),'label':'DOSAGE'})
    # Select longest span first when candidate spans overlap, then source order.
    out=[]
    for e in sorted(found,key=lambda e:(-(e['end']-e['start']),e['start'],e['label'])):
        if not any(max(e['start'],x['start'])<min(e['end'],x['end']) for x in out): out.append(e)
    return sorted(out,key=lambda e:e['start'])

def import_transcripts(csv_path, columns, id_column, output, *, acknowledged=False):
    if not acknowledged: raise ValueError('Confirm dataset terms and de-identification review first.')
    kb=load_kb()
    if kb.source.startswith('Bundled'): raise ValueError('Download or supply the local medicine.csv reference before weak annotation.')
    rows=[]; source_hash=sha(csv_path)
    with open(csv_path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not all(c in (reader.fieldnames or []) for c in [*columns,*([id_column] if id_column else [])]): raise ValueError(f'Column names not found; available columns: {reader.fieldnames}')
        for i,r in enumerate(reader):
            original_id=str(r.get(id_column) or i) if id_column else str(i)
            gid=hashlib.sha256((source_hash+':'+original_id).encode()).hexdigest()[:24]
            for j,c in enumerate(columns):
                text=(r.get(c) or '').strip()
                if not text: continue
                # Never claim automatic de-identification. Review locally before approval.
                rows.append({'id':f'{gid}-{i}-{j}','group_id':gid,'text':text,'entities':suggest(text,kb),'source_kind':'real_transcription','source':TRANSCRIPT,'source_sha256':source_hash,'review_status':'pending'})
    if not rows: raise ValueError('No nonempty transcript records')
    write_json(output,rows);print(f'Created {len(rows)} pending proposals; human review is required before training.')

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);sub.add_parser('download-reference')
    i=sub.add_parser('import-transcripts');i.add_argument('csv');i.add_argument('--columns',nargs='+',required=True);i.add_argument('--id-column');i.add_argument('--out',default=str(ROOT/'data/local/pending.json'));i.add_argument('--confirm-authorized',action='store_true')
    c=sub.add_parser('columns');c.add_argument('csv')
    a=p.parse_args()
    if a.cmd=='download-reference': download_reference()
    elif a.cmd=='columns':
        with open(a.csv,encoding='utf-8-sig',newline='') as f: print(next(csv.reader(f)))
    else: import_transcripts(a.csv,a.columns,a.id_column,a.out,acknowledged=a.confirm_authorized)
if __name__=='__main__': main()
