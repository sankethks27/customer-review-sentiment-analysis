"""Train TF-IDF, scratch TextCNN, frozen and partially fine-tuned pretrained BERT."""
import os,json,hashlib,time,platform
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np,pandas as pd,joblib
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,precision_score,recall_score,roc_auc_score,average_precision_score,log_loss,classification_report,confusion_matrix
import tensorflow as tf
from tokenize_text import ROOT,MAX_LEN
from bert_model import BertEncoder,MaskedMean,ZeroPadding,MaskedMax,initialize
from prepare import SEED,LABELS
BATCH=64;L=tf.keras.layers
MODEL_ORDER=['class_prior','tfidf_logistic','text_cnn','bert_frozen','bert_finetuned']
def dataset(x,y,training=False):
    d=tf.data.Dataset.from_tensor_slices((x,y))
    if training:d=d.shuffle(len(x),seed=SEED,reshuffle_each_iteration=True)
    opt=tf.data.Options();opt.threading.private_threadpool_size=2;opt.threading.max_intra_op_parallelism=1
    return d.batch(BATCH).with_options(opt).prefetch(1)
def predict(m,x):
    return np.concatenate([m(x[i:i+BATCH],training=False).numpy() for i in range(0,len(x),BATCH)])
def metrics(name,y,p):
    pred=p.argmax(1)
    return {'model':name,'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),
            'macro_f1':f1_score(y,pred,average='macro',labels=[0,1]),'positive_precision':precision_score(y,pred,zero_division=0),
            'positive_recall':recall_score(y,pred,zero_division=0),'negative_recall':recall_score(y,pred,pos_label=0,zero_division=0),
            'roc_auc':roc_auc_score(y,p[:,1]),'average_precision':average_precision_score(y,p[:,1]),'log_loss':log_loss(y,p,labels=[0,1])}
def classical_pipeline(c):
    feats=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=18000,sublinear_tf=True,token_pattern=r"(?u)\b\w[\w'’]*\b")),
                        ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=24000,sublinear_tf=True))])
    return Pipeline([('tfidf',feats),('logistic',LogisticRegression(C=c,max_iter=800,random_state=SEED))])
def textcnn(vocab_size):
    tf.keras.utils.set_random_seed(SEED)
    ids=L.Input((MAX_LEN,),dtype='int32',name='word_token_ids')
    x=ZeroPadding()([L.Embedding(vocab_size,64,name='scratch_word_embedding')(ids),ids])
    x=L.SpatialDropout1D(.2)(x)
    parts=[]
    for width in [3,5]:
        z=L.Conv1D(64,width,padding='same',activation='relu',name=f'ngram_{width}')(x)
        parts.append(MaskedMax()([z,ids]))
    x=L.Concatenate()(parts);x=L.Dense(48,activation='relu')(x);x=L.Dropout(.35,seed=SEED)(x)
    return tf.keras.Model(ids,L.Dense(2,activation='softmax',name='sentiment_probabilities')(x),name='scratch_text_cnn')
def make_bert(root=ROOT):
    tf.keras.utils.set_random_seed(SEED)
    ids=L.Input((MAX_LEN,),dtype='int32',name='wordpiece_ids')
    encoder=BertEncoder(name='pretrained_bert')
    x=encoder(ids);x=MaskedMean()([x,ids]);x=L.Dense(64,activation='relu',name='classification_hidden')(x);x=L.Dropout(.25,seed=SEED)(x)
    m=tf.keras.Model(ids,L.Dense(2,activation='softmax',name='sentiment_probabilities')(x),name='bert_tiny_classifier')
    audit=initialize(encoder,root/'models/pretrained_bert')
    encoder.trainable=False
    return m,audit
class MacroF1(tf.keras.callbacks.Callback):
    def __init__(self,x,y):super().__init__();self.x=x;self.y=y
    def on_epoch_end(self,epoch,logs=None):
        logs['val_macro_f1']=f1_score(self.y,predict(self.model,self.x).argmax(1),average='macro',labels=[0,1])
def train(root=ROOT,cnn_epochs=12,head_epochs=6,fine_epochs=8):
    r=root/'reports';models=root/'models';data=root/'data/processed';d=np.load(data/'encoded_reviews.npz')
    f=pd.read_csv(data/'review_manifest.csv',keep_default_na=False);y=d['y_train'];yv=d['y_val']
    txt=f.iloc[d['idx_train']].clean_text.tolist();tv=f.iloc[d['idx_val']].clean_text.tolist()
    rows=[];history=[];times={};trials=[]
    start=time.time();best=None;best_c=None;best_f1=-1
    for c in [.5,2.,8.]:
        pipe=classical_pipeline(c);pipe.fit(txt,y);p=pipe.predict_proba(tv);row=metrics('tfidf_logistic',yv,p);row['C']=c;trials.append(row)
        if row['macro_f1']>best_f1:best,best_c,best_f1=pipe,c,row['macro_f1']
    times['tfidf_logistic']=round(time.time()-start,2)
    pd.DataFrame(trials).to_csv(r/'tfidf_validation_trials.csv',index=False)
    joblib.dump(best,models/'tfidf_logistic.joblib',compress=3)
    row=metrics('tfidf_logistic',yv,best.predict_proba(tv));row.update({'parameters':int(best.named_steps['logistic'].coef_.size+1),'trainable_parameters':int(best.named_steps['logistic'].coef_.size+1),'best_epoch':0});rows.append(row)
    print('TFIDF VALIDATION',row,'C',best_c,flush=True)
    # Feature coefficients are fit only on the training partition.
    feature=best.named_steps['tfidf'].get_feature_names_out();coef=best.named_steps['logistic'].coef_[0];order=np.argsort(coef)
    inds=np.r_[order[:25],order[-25:][::-1]]
    pd.DataFrame({'feature':feature[inds],'coefficient':coef[inds],'direction':np.where(coef[inds]>0,'Positive','Negative')}).to_csv(r/'tfidf_top_features.csv',index=False)
    def fit(m,key,xtrain,xval,epochs,lr):
        m.compile(optimizer=tf.keras.optimizers.Adam(lr),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
        path=models/f'{key}.keras'
        with (models/f'{key}_architecture.txt').open('w') as fsum:m.summary(print_fn=lambda s:fsum.write(s+'\n'),expand_nested=True)
        ntrain=sum(int(np.prod(v.shape)) for v in m.trainable_weights)
        callback=[MacroF1(xval,yv),tf.keras.callbacks.ModelCheckpoint(str(path),monitor='val_macro_f1',mode='max',save_best_only=True),
                  tf.keras.callbacks.EarlyStopping(monitor='val_macro_f1',mode='max',patience=3,start_from_epoch=2),tf.keras.callbacks.TerminateOnNaN()]
        print(f'TRAIN {key}: trainable parameters {ntrain}; max epochs {epochs}',flush=True)
        start=time.time();h=m.fit(dataset(xtrain,y,True),validation_data=dataset(xval,yv),epochs=epochs,verbose=2,callbacks=callback,shuffle=False)
        times[key]=round(time.time()-start,2);tab=pd.DataFrame(h.history).assign(model=key,epoch=np.arange(1,len(h.epoch)+1));history.append(tab)
        saved=tf.keras.models.load_model(path,compile=False);row=metrics(key,yv,predict(saved,xval))
        row.update({'parameters':saved.count_params(),'trainable_parameters':ntrain,'best_epoch':int(tab.loc[tab.val_macro_f1.idxmax(),'epoch'])});rows.append(row)
        print('VALIDATION',row,flush=True);return saved
    vocab=json.loads((data/'train_word_vocabulary.json').read_text())
    tf.keras.backend.clear_session();fit(textcnn(len(vocab)),'text_cnn',d['word_train'],d['word_val'],cnn_epochs,.0015)
    tf.keras.backend.clear_session();m,audit=make_bert(root)
    warm=fit(m,'bert_frozen',d['bert_train'],d['bert_val'],head_epochs,.001)
    # Fine-tune only the final Transformer block, plus the classifier; no training from scratch.
    enc=warm.get_layer('pretrained_bert');enc.trainable=True
    for layer in [enc.word,enc.position,enc.segment,enc.norm,enc.blocks[0]]:layer.trainable=False
    enc.blocks[-1].trainable=True
    fit(warm,'bert_finetuned',d['bert_train'],d['bert_val'],fine_epochs,.0001)
    val=pd.DataFrame(rows).sort_values(['macro_f1','parameters','model'],ascending=[False,True,True]);winner=str(val.iloc[0].model)
    val.to_csv(r/'validation_metrics.csv',index=False);pd.concat(history,ignore_index=True).to_csv(r/'training_history.csv',index=False)
    meta={'selected_model':winner,'selection_rule':'highest validation macro F1; fewer parameters then model name break exact ties',
          'labels':LABELS,'seed':SEED,'sequence_length':MAX_LEN,'batch_size':BATCH,'tfidf_C':best_c,'training_seconds':times,
          'max_epochs':{'text_cnn':cnn_epochs,'bert_frozen':head_epochs,'bert_finetuned':fine_epochs},
          'tensorflow_version':tf.__version__,'python_version':platform.python_version(),'numpy_version':np.__version__,'pretrained_sha256':audit['sha256'],'pretrained_encoder_tensors':audit['verified_encoder_tensors'],
          'main_test':'held-out Amazon/Yelp','external':'held-out unique IMDb reviews, not used for fit or selection'}
    (models/'model_metadata.json').write_text(json.dumps(meta,indent=2));print('SELECTED ON VALIDATION',winner,flush=True)
    # After selection is frozen, evaluate equally across both test partitions.
    prior=np.bincount(y,minlength=2)/len(y);test_rows=[];external_rows=[];domains=[]
    for key in MODEL_ORDER:
        net=None
        if key not in ['class_prior','tfidf_logistic']:net=tf.keras.models.load_model(models/f'{key}.keras',compile=False)
        for split,results in [('test',test_rows),('external',external_rows)]:
            idx=d['idx_'+split];labels=d['y_'+split];frame=f.iloc[idx].reset_index(drop=True);texts=frame.clean_text.tolist()
            if key=='class_prior':p=np.broadcast_to(prior,(len(labels),2)).copy()
            elif key=='tfidf_logistic':p=best.predict_proba(texts)
            else:p=predict(net,d[('word_' if key=='text_cnn' else 'bert_')+split])
            row=metrics(key,labels,p);results.append(row);pred=p.argmax(1)
            np.savez_compressed(r/f'{key}_{split}_probabilities.npz',probabilities=p,y_true=labels,manifest_indices=idx)
            pd.DataFrame(classification_report(labels,pred,labels=[0,1],target_names=LABELS,output_dict=True,zero_division=0)).T.to_csv(r/f'{key}_{split}_classification_report.csv')
            pd.DataFrame(confusion_matrix(labels,pred,labels=[0,1]),index=LABELS,columns=LABELS).to_csv(r/f'{key}_{split}_confusion_matrix.csv')
            for source in frame.source.unique():
                mask=frame.source.to_numpy()==source;domains.append({'source':source,'split':split,'reviews':int(mask.sum()),**metrics(key,labels[mask],p[mask])})
            if key==winner:
                cols=['row_id','source','text','label','sentiment','word_count','negation_present','bert_tokens_including_special','bert_truncated']
                out=frame[cols].copy().assign(predicted_label=pred,predicted_sentiment=np.array(LABELS)[pred],probability_negative=p[:,0],probability_positive=p[:,1],confidence=p.max(1),correct=pred==labels)
                out.to_csv(r/f'selected_{split}_predictions.csv',index=False)
                if split=='test':
                    c=[]
                    for i in range(10):
                        mask=np.minimum((p.max(1)*10).astype(int),9)==i
                        if mask.any():c.append({'lower':i/10,'upper':(i+1)/10,'n':int(mask.sum()),'accuracy':float((pred[mask]==labels[mask]).mean()),'mean_confidence':float(p[mask].max(1).mean())})
                    c=pd.DataFrame(c);c.to_csv(r/'calibration.csv',index=False)
                    meta['ece']=float((c.n/len(labels)*(c.accuracy-c.mean_confidence).abs()).sum());meta['mean_test_confidence']=float(p.max(1).mean())
                    (models/'model_metadata.json').write_text(json.dumps(meta,indent=2))
    pd.DataFrame(test_rows).to_csv(r/'test_metrics.csv',index=False);pd.DataFrame(external_rows).to_csv(r/'external_imdb_metrics.csv',index=False);pd.DataFrame(domains).to_csv(r/'domain_metrics.csv',index=False)
    print('MAIN TEST\n',pd.DataFrame(test_rows).to_string(index=False),flush=True);print('EXTERNAL IMDb\n',pd.DataFrame(external_rows).to_string(index=False),flush=True)
if __name__=='__main__':train()
