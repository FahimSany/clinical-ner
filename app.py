"""Local research UI for the clinical prescription NER project."""
import html,json,hashlib
from pathlib import Path
import pandas as pd
import streamlit as st
from clinical_ner.core import ROOT,read_json,validate,bio,stats,write_json
from clinical_ner.demo import DemoModel
from clinical_ner.kb import load_kb
from clinical_ner.transformer import TransformerPredictor
from clinical_ner.sources import TRANSCRIPT,REF_REPO
from clinical_ner.ocr import recognize,load_image,OCRError
from clinical_ner.handwriting import recognize_handwriting,crop_region,line_regions

st.set_page_config(page_title='Clinical Prescription Intelligence',page_icon='🧬',layout='wide')
st.markdown('''<style>
.block-container{max-width:1200px;padding-top:2rem;padding-bottom:2rem} .hero{padding:1.3rem 1.6rem;border-radius:16px;background:linear-gradient(115deg,#10273d,#164a56);color:white;margin-bottom:1rem}.hero h1{font-size:2rem;margin:0;color:white}.hero p{color:#cce8ed;margin:.6rem 0 0}.spantext{padding:1rem;border:1px solid #7994a55c;border-radius:12px;line-height:2.2;white-space:pre-wrap;overflow-wrap:anywhere}.drug{background:#c5e8f7;color:#103b5b;padding:.18rem .35rem;border-radius:5px}.dose{background:#d2f2dc;color:#11592d;padding:.18rem .35rem;border-radius:5px}.review{outline:2px dashed #c68b26} .legend{font-size:.86rem;margin:0 0 .5rem}.stButton button{border-radius:9px}</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Clinical Prescription Intelligence</h1><p>Drug and dosage named entity recognition · BioBERT research project · DIU FYDP</p></div>',unsafe_allow_html=True)
st.caption('Research prototype • Extraction only • Use de-identified or invented examples • No diagnosis, prescribing, or dose recommendations.')

@st.cache_resource(show_spinner=False)
def get_model(name,stamp,max_length=128):
    if name=='demo':return DemoModel(ROOT/'artifacts/demo/model.json')
    return TransformerPredictor(ROOT/'artifacts'/name/'best',max_length=max_length)

@st.cache_resource(show_spinner=False)
def get_kb(stamp):return load_kb()

def runs():
    out={}
    for f in sorted((ROOT/'artifacts').glob('*/metrics.json')):
        try:
            r=read_json(f)
            if f.parent.name=='demo' or (r.get('status')=='complete' and (f.parent/'best/config.json').exists() and (f.parent/'best/model.safetensors').exists()):out[f.parent.name]=r
        except (ValueError,OSError):pass
    return out

available=runs();kb_path=ROOT/'data/local/medicine.csv';kb=get_kb(kb_path.stat().st_mtime_ns if kb_path.exists() else 0)
with st.sidebar:
    st.header('Research workspace')
    st.markdown('**Abdullah Al Fahim**  \n222-15-6343 · CSE, DIU')
    st.divider()
    page=st.radio('Navigate',['Prescription analyzer','Model & evaluation','Dataset & annotation review','Project overview'])
    st.divider();st.caption('Terminology source');st.write(kb.source);st.metric('Indexed drug names',len(kb.names))
    st.caption('Runs locally. Raw prescription text is not written to application logs by this app. Downloaded files and annotation exports are your responsibility.')

if page=='Prescription analyzer':
    st.header('Analyze a prescription')
    names=list(available)
    preferred=next((n for n in ['biobert_synthetic_v2','biobert','biobert_synthetic'] if n in names),next((n for n in names if n!='demo'), 'demo'))
    selected=st.selectbox('Inference model',names,index=names.index(preferred),format_func=lambda k:'Offline demo — logistic regression (synthetic)' if k=='demo' else f'{k} — {available[k].get("scope", "unverified scope")}')
    if selected=='demo':st.warning('Demo mode: a trained logistic-regression model, NOT BioBERT. Synthetic-test results are not clinical evidence.')
    else:st.info(f"Checkpoint: {available[selected]['model']} | Data scope: {available[selected]['scope']} | Not clinically validated.")
    examples={'English sample':'Record: Napa Extra 500 mg. Seclo 20mg noted.','Bangla-English sample':'নমুনা: Napa 500mg এবং Seclo 20 mg লেখা আছে।','Uncertain spelling':'Record: Paracetmol 500mg.','Blank':''}
    if st.session_state.pop('clear_next',False):
        for key in ('rx_text','analysis_result','ocr_result','image_digest','input_source'):
            st.session_state.pop(key,None)
        st.session_state['rx_text']=''
        st.session_state['upload_version']=st.session_state.get('upload_version',0)+1
    mode=st.radio('Input source',['Prescription photo','Type / paste text'],horizontal=True,key='input_mode')
    auto_analyze=False
    if st.session_state.get('input_source')!=mode:
        st.session_state['input_source']=mode
        for key in ('analysis_result','ocr_result','image_digest'):
            st.session_state.pop(key,None)
        st.session_state['rx_text']=''
    if mode=='Prescription photo':
        st.caption('Upload only invented or de-identified prescription images. OCR runs locally; review every recognized word and number against the image.')
        upload=st.file_uploader('Upload prescription photo',type=['png','jpg','jpeg','webp'],key='rx_image_'+str(st.session_state.get('upload_version',0)))
        payload=upload.getvalue() if upload is not None else None
        digest=hashlib.sha256(payload).hexdigest() if payload else None
        if digest!=st.session_state.get('image_digest'):
            st.session_state['image_digest']=digest
            st.session_state['rx_text']=''
            st.session_state.pop('ocr_result',None);st.session_state.pop('analysis_result',None)
        if payload:
            try:
                preview=load_image(payload)
                preview.thumbnail((900,900))
                st.image(preview,caption='Uploaded prescription',width= min(preview.width,650))
            except OCRError as exc:
                st.error(str(exc));payload=None
        engine=st.radio('Prescription type',['Printed / e-prescription — Tesseract','Handwritten — TrOCR (experimental English)'],horizontal=True)
        handwritten=engine.startswith('Handwritten')
        rotation=st.selectbox('Rotate clockwise',[0,90,180,270],format_func=lambda x:f'{x}°')
        if handwritten:
            st.info('TrOCR reads English handwriting one line at a time. Bangla handwriting and medical abbreviations are not validated. First use requires a model download; images are processed locally.')
            st.caption('Crop to the medication area; exclude headers, signatures and unrelated columns. Single-line mode is more reliable for irregular layouts.')
            x=st.slider('Horizontal crop (%)',0,100,(0,100),key='htr_x')
            y=st.slider('Vertical crop (%)',0,100,(0,100),key='htr_y')
            region=(x[0],y[0],x[1],y[1])
            single=st.checkbox('Crop contains exactly one text line',value=False)
            if payload:
                try:
                    crop=crop_region(load_image(payload),region,rotation)
                    boxes=[(0,0,*crop.size)] if single else line_regions(crop)
                    from PIL import ImageDraw
                    marked=crop.copy(); draw=ImageDraw.Draw(marked)
                    for i,box in enumerate(boxes):
                        draw.rectangle((box[0],box[1],box[2]-1,box[3]-1),outline='#167bba',width=max(2,crop.width//400))
                        draw.text((box[0]+4,box[1]+3),str(i+1),fill='#167bba')
                    marked.thumbnail((900,700));st.image(marked,caption=f'Proposed line regions: {len(boxes)}. Check boundaries before recognition.')
                except OCRError as exc:
                    st.warning(str(exc))
            action='Extract handwritten text'
        else:
            c1,c2=st.columns(2)
            language=c1.selectbox('OCR language',['eng','eng+ben','ben'],format_func=lambda x:{'eng':'English','eng+ben':'English + Bangla','ben':'Bangla'}[x])
            psm=c2.selectbox('Text layout',[6,3,11],format_func=lambda x:{6:'Single text block',3:'Automatic page',11:'Scattered text'}[x])
            enhance=st.checkbox('Enhance image contrast and resolution',value=True)
            action='Extract text & analyze photo'
        if st.button(action,type='primary',disabled=not payload,use_container_width=True):
            st.session_state.pop('analysis_result',None);st.session_state.pop('ocr_result',None);st.session_state['rx_text']=''
            try:
                with st.spinner('Reading prescription locally...'):
                    ocr=recognize_handwriting(payload,region,rotation,single) if handwritten else recognize(payload,language,rotation,enhance,psm)
                st.session_state['ocr_result']=ocr;st.session_state['rx_text']=ocr['text'];auto_analyze=not handwritten
            except OCRError as exc:st.error(str(exc))
        ocr=st.session_state.get('ocr_result')
        if ocr:
            conf=ocr['mean_word_confidence']
            if ocr.get('engine')=='TrOCR':
                st.caption(f"TrOCR: {ocr['line_count']} proposed lines · {ocr['empty_lines']} empty · {ocr['word_count']} words. No calibrated OCR confidence available.")
                st.warning('Review every handwritten line, medicine name and number against the image. TrOCR can generate plausible but incorrect text. Edit the transcription, then click Analyze reviewed text. Do not guess unreadable words.')
            else:
                st.caption(f"Tesseract: {ocr['word_count']} words · Mean OCR word score: {conf if conf is not None else 'unavailable'}/100 (not a calibrated accuracy measure).")
                st.warning('Check OCR text against the photo. Handwriting and unclear characters can be misread, especially dosage numbers. Edit the text below and analyze again if necessary.')
    else:
        example=st.selectbox('Load an educational example',list(examples))
        if st.button('Load example'):st.session_state['rx_text']=examples[example];st.session_state.pop('analysis_result',None)
    text=st.text_area('Extracted text — review and edit before relying on results' if mode=='Prescription photo' else 'Prescription text (de-identified only)',height=175,max_chars=12000,key='rx_text')
    a,b=st.columns([1,1]);analyze=a.button('Analyze reviewed text',type='primary',use_container_width=True)
    if b.button('Clear input and results',use_container_width=True):
        st.session_state['clear_next']=True;st.rerun()
    if analyze or auto_analyze:
        st.session_state.pop('analysis_result',None)
        if not text.strip():st.warning('Enter or extract prescription text first.')
        else:
            try:
                f=ROOT/'artifacts'/selected/'metrics.json';model=get_model(selected,f.stat().st_mtime_ns,available[selected].get('config',{}).get('max_length',128))
                with st.spinner('Extracting entities locally...'):entities=kb.enrich(model.predict(text))
                st.session_state['analysis_result']={'text':text,'model':selected,'entities':entities}
            except ModuleNotFoundError as exc:
                st.error('Missing Python module: '+str(exc.name or 'unknown')+'. Install requirements-ml.txt in the app virtual environment.')
            except Exception as exc: st.error('Inference failed. Check dependencies, checkpoint and model configuration. Error type: '+type(exc).__name__)
    result=st.session_state.get('analysis_result')
    if result and result['text']==text and result['model']==selected:
        entities=result['entities'];c=st.columns(3);c[0].metric('Drug spans',sum(e['label']=='DRUG' for e in entities));c[1].metric('Dosage spans',sum(e['label']=='DOSAGE' for e in entities));c[2].metric('Drug spans needing review',sum(e['label']=='DRUG' and (e['status']!='valid' or e['confidence']<.75) for e in entities))
        st.subheader('Highlighted source text');
        if mode=='Prescription photo':st.caption('Offsets refer to the extracted/edited text, not pixel positions in the photograph. OCR and NER can both make mistakes.')
        st.markdown('<div class="legend"><span class="drug">DRUG</span> &nbsp; <span class="dose">DOSAGE</span> &nbsp; Dashed border: review needed</div>',unsafe_allow_html=True)
        parts=[];last=0
        for e in sorted(entities,key=lambda x:x['start']):
            parts.append(html.escape(text[last:e['start']]));cls='drug' if e['label']=='DRUG' else 'dose';review=' review' if (e['confidence']<.75 or e['label']=='DRUG' and e['status']!='valid') else '';parts.append(f'<span class="{cls}{review}">{html.escape(text[e["start"]:e["end"]])}</span>');last=e['end']
        parts.append(html.escape(text[last:]));st.markdown('<div class="spantext">'+''.join(parts)+'</div>',unsafe_allow_html=True)
        st.subheader('Structured entities')
        if entities:
            table=pd.DataFrame([{'Entity':e['text'],'Type':e['label'],'Confidence':e['confidence'],'Start':e['start'],'End':e['end'],'Lookup status':e['status'],'Candidate (not correction)':e['candidate'],'Similarity / 100':e['similarity']} for e in entities]);st.dataframe(table,use_container_width=True,hide_index=True,column_config={'Confidence':st.column_config.ProgressColumn(format='%.2f',min_value=0,max_value=1)})
            st.caption('Confidence is an uncalibrated model score. Valid means a name matched the local reference only; it does not verify treatment, identity, or dosage. Dosage spans are never medically validated.')
            st.download_button('Export entity JSON',json.dumps({'model':selected,'scope':available[selected].get('scope'),'entities':entities},ensure_ascii=False,indent=2),'entities.json','application/json')
            st.download_button('Export entity CSV',table.to_csv(index=False).encode('utf-8-sig'),'entities.csv','text/csv')
        else: st.info('No entities detected. This does not mean the text contains no medicine information.')
    elif result:st.caption('Text or model changed. Analyze again to update results.')

elif page=='Model & evaluation':
    st.header('Training and evaluation')
    st.caption('Measured metrics only. Demo and real-data runs are reported separately. Test data is reserved for final evaluation.')
    sel=st.selectbox('Select completed experiment',list(available));r=available[sel];st.info(r.get('scope',''))
    if sel=='demo':st.warning('Offline logistic regression — not BioBERT; trained on generated templates only.')
    test=r.get('test')
    if test:
        m=test['metrics']['overall'];c=st.columns(3);c[0].metric('Entity precision',f'{m["precision"]:.1%}');c[1].metric('Entity recall',f'{m["recall"]:.1%}');c[2].metric('Entity F1',f'{m["f1"]:.1%}')
        st.dataframe(pd.DataFrame(test['metrics']).T,use_container_width=True);st.subheader('Error analysis');st.bar_chart(pd.Series(test['errors'],name='Count'))
    else:st.info('Held-out test not evaluated yet. No test metrics available.')
    if r.get('history'):
        st.subheader('Epoch history');h=pd.DataFrame(r['history']).set_index('epoch');st.line_chart(h[['validation_f1','validation_precision','validation_recall']]);st.line_chart(h[['train_loss']]);st.write('Best epoch:',r.get('best_epoch'))
    else:st.caption('The offline model uses logistic regression, not neural training epochs.')
    st.subheader('Dataset partitions');st.dataframe(pd.DataFrame({k:{'records':v['records'],'tokens':v['tokens'],**v['entities']} for k,v in r['split_stats'].items()}).T,use_container_width=True)
    if r.get('config'):st.json(r['config'])
    st.subheader('Train BioBERT on reviewed local data');st.code('python -m clinical_ner.train --data data/local/reviewed.json --model biobert --skip-test\npython -m clinical_ner.evaluate_run --run artifacts/biobert --data data/local/reviewed.json --split data/local/split_v1.json',language='bash');st.caption('Run outside Streamlit on a GPU-enabled environment. The app picks up completed checkpoints on refresh. Use your saved BioBERT checkpoint in artifacts/.')

elif page=='Dataset & annotation review':
    st.header('Bangladesh data sources')
    st.markdown(f'**Prescription text:** [Image-to-Text Bilingual Dataset]({TRANSCRIPT}) · CC BY 4.0 · 1,000 source prescriptions. These are transcriptions, not entity-level gold labels.\n\n**Drug terminology:** [Bangladesh Medicine Dataset]({REF_REPO}) · pinned release; repository lists MIT. Verify upstream terms before redistribution.')
    st.code('python -m clinical_ner.sources download-reference\npython -m clinical_ner.sources columns data/local/annotations.csv',language='bash')
    st.caption('Download annotations.csv from the Mendeley page manually, then import the selected text column(s) using the README commands. Weak labels must be corrected before training.')
    st.subheader('Review pending annotations')
    st.warning('Open de-identified data only. Review all spans, missed entities and patient identifiers. Do not mark a record reviewed solely because proposals look plausible.')
    upload=st.file_uploader('Open pending or partly reviewed JSON',type='json')
    if upload:
        import hashlib
        digest=hashlib.sha256(upload.getvalue()).hexdigest()
        if st.session_state.get('review_digest')!=digest:
            try:
                data=json.loads(upload.getvalue());assert isinstance(data,list) and data
                for rr in data:validate(rr)
                st.session_state['review_rows']=data;st.session_state['review_digest']=digest
            except Exception:st.error('Invalid input annotation file. Check JSON schema and spans.');st.stop()
        rows=st.session_state['review_rows'];index=st.number_input('Record index',min_value=0,max_value=len(rows)-1,value=0,step=1,key='idx_'+digest[:12]);record=rows[index]
        st.write(f"Record {index+1} of {len(rows)} · {record.get('review_status','pending')}")
        st.text(record['text']);st.caption('Offsets are Python Unicode character indices (start inclusive, end exclusive). Use token table to determine exact boundaries.')
        words,tags=bio(record);st.dataframe(pd.DataFrame([{'token':w,'start':a,'end':b,'BIO':t} for (w,a,b),t in zip(words,tags)]),hide_index=True,use_container_width=True)
        version=st.session_state.get('review_version',0);key=f'{digest[:12]}_{index}_{version}'
        with st.form('review_'+key):
            edited=st.text_area('Edit entity spans (JSON list)',json.dumps(record['entities'],ensure_ascii=False,indent=2),height=200)
            confirmed=st.checkbox('I checked de-identification, corrected boundaries and added missed DRUG/DOSAGE mentions.')
            save=st.form_submit_button('Approve corrected record',type='primary')
        if save:
            if not confirmed:st.warning('Explicit reviewer confirmation is required.')
            else:
                try:
                    candidate=dict(record,entities=json.loads(edited),review_status='reviewed');validate(candidate);rows[index]=candidate;st.session_state['review_version']=version+1;st.rerun()
                except Exception:st.error('Invalid spans or labels. Correct them before approval.')
        count=sum(r.get('review_status')=='reviewed' for r in rows);st.progress(count/len(rows),text=f'{count}/{len(rows)} reviewed')
        st.download_button('Save review progress',json.dumps(rows,ensure_ascii=False,indent=2),'annotation_review_progress.json','application/json')
        if count==len(rows):st.download_button('Export reviewed corpus',json.dumps(rows,ensure_ascii=False,indent=2),'reviewed.json','application/json',type='primary')
        st.caption('Save the exported reviewed.json to data/local/reviewed.json. If any record contains identifiers, remove or de-identify it locally and recreate spans before importing again.')
    st.subheader('Bundled demonstration data');d=read_json(ROOT/'data/demo/synthetic_prescriptions.json');st.json(stats(d));st.caption('Generated examples only; not real prescriptions.')

else:
    st.header('Project architecture')
    st.markdown('**FYDP:** Named Entity Recognition of Drugs and Dosages in Clinical Prescriptions Using BioBERT. The original Phase-I engineering pipeline is preserved in `src/` and `scripts/`; the integrated workflow uses `clinical_ner/`.')
    st.graphviz_chart('''digraph { rankdir=LR; node [shape=box,style=rounded]; "Reviewed corpus" -> "BIO + subword alignment" -> "BioBERT / alternatives" -> "Best checkpoint"; "Prescription photo" -> "Tesseract / TrOCR" -> "Prescription text"; "Prescription text" -> "Tokenizer + inference"; "Best checkpoint" -> "Tokenizer + inference" -> "Span reconstruction" -> "Knowledge base" -> "Streamlit / JSON"; }''')
    st.subheader('Phase-II boundaries');st.write('The report documents 10 synthetic records, 96 BIO tokens and 116 prior tests. This bundle adds a separate offline demonstration model, a real-transcription review workflow, transformer training code, and an interface. The prior 116-test claim is historical, not a rerun in this environment.')
    st.markdown('**Safety:** Extract spans only; preserve source text; never silently replace fuzzy matches; clinician/pharmacist review is necessary. Clinical deployment, authentication, encryption, and external validation are outside this local research prototype.')
    st.download_button('Original FYDP report',(ROOT/'docs/FYDP_Phase_I_Report.pdf').read_bytes(),'FYDP_Phase_I_Report.pdf','application/pdf')
