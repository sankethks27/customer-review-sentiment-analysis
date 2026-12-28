"""Verify the original review archive; preserve 3,000 source rows and avoid duplicate leakage."""
from pathlib import Path
import zipfile,json,hashlib
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from tokenize_text import ROOT,clean_text,WordPiece,MAX_LEN,fit_word_vocab,encode_word,word_tokens
SEED=42
SOURCES={'Amazon':'amazon_cells_labelled.txt','Yelp':'yelp_labelled.txt','IMDb':'imdb_labelled.txt'}
LABELS=['Negative','Positive']
def sha(b):return hashlib.sha256(b).hexdigest()
def prepare(root=ROOT):
    raw=root/'data/original/Sentiment_Labelled_Sentences_Original.zip';out=root/'data/processed';out.mkdir(exist_ok=True)
    tok=WordPiece(root/'models/pretrained_bert/vocab.txt')
    records=[];file_info=[]
    with zipfile.ZipFile(raw) as z:
        assert z.testzip() is None
        for source,file in SOURCES.items():
            member='sentiment labelled sentences/'+file;data=z.read(member)
            file_info.append({'member':member,'sha256':sha(data),'bytes':len(data)})
            # Deliberately split physical LF records, not Unicode splitlines (IMDb contains Unicode separators).
            lines=[line.rstrip('\r') for line in data.decode('utf-8-sig').split('\n') if line.strip()]
            assert len(lines)==1000
            for i,line in enumerate(lines):
                text,label=line.rsplit('\t',1);label=int(label.strip());assert label in (0,1) and text.strip()
                rec={'row_id':f'{source.lower()}-{i+1:04d}','source':source,'line_number':i+1,'text':text,'clean_text':clean_text(text),
                     'label':label,'sentiment':LABELS[label]}; records.append(rec)
            assert sum(r['label'] for r in records if r['source']==source)==500
    f=pd.DataFrame(records);x_bert,length=tok.batch(f.clean_text.tolist())
    f['normalized_text_sha256']=[sha(s.casefold().encode()) for s in f.clean_text]
    f['bert_token_sha256']=[sha(s.astype('<i4').tobytes()) for s in x_bert]
    f['word_count']=f.clean_text.map(lambda s:len(word_tokens(s)))
    f['bert_tokens_including_special']=length;f['bert_truncated']=length>MAX_LEN
    f['negation_present']=f.clean_text.str.contains(r"\b(?:not|never|no|nothing|neither|nor|cannot)\b|n['’]t\b",case=False,regex=True)
    # Unite exact normalized texts or identical (including truncation) BERT input sequences.
    parent=np.arange(len(f))
    def find(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return int(a)
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for c in ['normalized_text_sha256','bert_token_sha256']:
        seen={}
        for i,key in enumerate(f[c]):
            if key in seen:union(i,seen[key])
            else:seen[key]=i
    f['duplicate_group']=[str(find(i)) for i in range(len(f))]
    f['split']='excluded';f['exclusion_reason']=''
    kept=[]
    for _,g in f.groupby('duplicate_group',sort=False):
        if g.label.nunique()>1:
            f.loc[g.index,'exclusion_reason']='conflicting_source_labels_in_duplicate_group';continue
        # Prefer customer-domain examples to keep a truly separate, deduplicated IMDb probe.
        chosen=g[g.source!='IMDb'].index
        chosen=int(chosen[0] if len(chosen) else g.index[0])
        kept.append(chosen)
        f.loc[g.index,'exclusion_reason']='redundant_normalized_or_token_duplicate'
        f.loc[chosen,'exclusion_reason']=''
    main=np.array([i for i in kept if f.loc[i,'source']!='IMDb'])
    external=np.array([i for i in kept if f.loc[i,'source']=='IMDb'])
    strat=(f.source+'_'+f.label.astype(str)).to_numpy()
    dev,test=train_test_split(main,test_size=.15,random_state=SEED,stratify=strat[main])
    train,val=train_test_split(dev,test_size=.15/.85,random_state=SEED+1,stratify=strat[dev])
    for split,idx in [('train',train),('validation',val),('test',test),('external_imdb',external)]:f.loc[idx,'split']=split
    active=f[f.split!='excluded'];assert active.duplicate_group.nunique()==len(active)
    for c in ['normalized_text_sha256','bert_token_sha256']:assert active.groupby(c).split.nunique().max()==1
    vocab=fit_word_vocab(f.loc[train,'clean_text'].tolist());x_word=encode_word(f.clean_text.tolist(),vocab)
    (out/'train_word_vocabulary.json').write_text(json.dumps(vocab,ensure_ascii=False,indent=2))
    f.to_csv(out/'review_manifest.csv',index=False)
    active.to_csv(out/'clean_model_reviews.csv',index=False)
    for name,idx in [('train',train),('validation',val),('test',test),('external_imdb',external)]:
        f.loc[idx].to_csv(out/(name+'_reviews.csv'),index=False)
    arrays={}
    for name,idx in [('train',train),('val',val),('test',test),('external',external)]:
        arrays.update({f'bert_{name}':x_bert[idx],f'word_{name}':x_word[idx],f'y_{name}':f.loc[idx,'label'].to_numpy(np.int64),f'idx_{name}':idx})
    np.savez_compressed(out/'encoded_reviews.npz',**arrays)
    counts=f.groupby(['split','source','sentiment']).size().rename('reviews').reset_index();counts.to_csv(out/'split_counts.csv',index=False)
    audit={'original_rows':len(f),'source_counts':f.source.value_counts().to_dict(),'original_labels':f.sentiment.value_counts().to_dict(),
           'train':len(train),'validation':len(val),'test':len(test),'external_imdb':len(external),'excluded':int((f.split=='excluded').sum()),
           'exclusion_reasons':f[f.split=='excluded'].exclusion_reason.value_counts().to_dict(),'duplicate_groups':int(f.duplicate_group.nunique()),
           'split_overlap':0,'max_token_length':MAX_LEN,'bert_truncated_active':int(active.bert_truncated.sum()),'train_word_vocab_size':len(vocab),
           'archive_sha256':sha(raw.read_bytes()),'original_members':file_info,'seed':SEED}
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2),flush=True);print(counts.to_string(index=False),flush=True)
    return audit
if __name__=='__main__':prepare()
