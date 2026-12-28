"""Offline sentiment prediction and exact test/external prediction replay."""
import argparse,json
from pathlib import Path
import numpy as np,joblib
import tensorflow as tf
from tokenize_text import ROOT,WordPiece,encode_word,clean_text
from bert_model import BertEncoder,MaskedMean,ZeroPadding,MaskedMax
from model import predict
from prepare import LABELS
def load_selected(root=ROOT,model_key=None):
    meta=json.loads((root/'models/model_metadata.json').read_text());key=model_key or meta['selected_model']
    if key not in ('tfidf_logistic','text_cnn','bert_frozen','bert_finetuned'):raise ValueError(f'Unknown model: {key}')
    meta['inference_model']=key
    m=joblib.load(root/'models/tfidf_logistic.joblib') if key=='tfidf_logistic' else tf.keras.models.load_model(root/'models'/f'{key}.keras',compile=False)
    return m,meta
def probabilities(texts,root=ROOT,model_key=None):
    m,meta=load_selected(root,model_key);key=meta['inference_model'];texts=[clean_text(t) for t in texts];assert all(texts),'Input text is empty'
    if key=='tfidf_logistic':p=m.predict_proba(texts)
    elif key=='text_cnn':
        vocab=json.loads((root/'data/processed/train_word_vocabulary.json').read_text());p=predict(m,encode_word(texts,vocab))
    else:p=predict(m,WordPiece(root/'models/pretrained_bert/vocab.txt').batch(texts)[0])
    return p,meta
def classify(text,root=ROOT,model_key=None):
    p,meta=probabilities([text],root,model_key);row=p[0]
    return {'text':text,'model':meta['inference_model'],'prediction':LABELS[int(row.argmax())],'scores':dict(zip(LABELS,[float(v) for v in row])),
            'warning':'Binary English review-sentence benchmark; neutral, mixed, sarcasm and new domains are not reliably validated. Scores are model estimates, not certainty.'}
def replay(root=ROOT):
    import pandas as pd
    f=pd.read_csv(root/'data/processed/review_manifest.csv',keep_default_na=False);d=np.load(root/'data/processed/encoded_reviews.npz')
    m,meta=load_selected(root);key=meta['selected_model'];result=[]
    for split in ['test','external']:
        texts=f.iloc[d['idx_'+split]].clean_text.tolist()
        if key=='tfidf_logistic':p=m.predict_proba(texts)
        else:p=predict(m,d[('word_' if key=='text_cnn' else 'bert_')+split])
        saved=np.load(root/'reports'/f'{key}_{split}_probabilities.npz')['probabilities']
        np.testing.assert_allclose(p,saved,atol=.0003,rtol=.001)
        result.append({'split':split,'reviews':len(p),'accuracy':float((p.argmax(1)==d['y_'+split]).mean()),'max_probability_difference':float(np.abs(p-saved).max()),'replay':'PASS'})
    return {'selected_model':key,'results':result}
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--text');a.add_argument('--replay',action='store_true');a.add_argument('--model',choices=['tfidf_logistic','text_cnn','bert_frozen','bert_finetuned'],help='Override default validation-selected model for a single prediction.');x=a.parse_args()
    if x.replay and x.model:a.error('--replay checks the validation-selected model; omit --model')
    if x.replay:r=replay()
    elif x.text and x.text.strip():r=classify(x.text,model_key=x.model)
    else:a.error('Pass --text "review sentence" or --replay')
    print(json.dumps(r,ensure_ascii=False,indent=2))
