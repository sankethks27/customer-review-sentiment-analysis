"""Twelve reproducible plots plus error slices and inference examples."""
import json
from collections import Counter
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve,precision_recall_curve
from tokenize_text import ROOT,word_tokens
INK='#22374B';BLUE='#2B77B3';TEAL='#168B80';GOLD='#D6A13A';RED='#C45750';GRAY='#758696';PURPLE='#735AA7'
NAMES={'class_prior':'Class prior','tfidf_logistic':'TF-IDF + LR','text_cnn':'TextCNN','bert_frozen':'BERT frozen','bert_finetuned':'BERT fine-tuned'}
COLORS=[GRAY,BLUE,PURPLE,TEAL,GOLD]
plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'font.size':11,'axes.titleweight':'bold','text.color':INK,'axes.titlecolor':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK})
def main(root=ROOT):
    r=root/'reports';figs=r/'figures';figs.mkdir(exist_ok=True);d=root/'data/processed'
    frame=pd.read_csv(d/'review_manifest.csv',keep_default_na=False);audit=json.loads((d/'data_audit.json').read_text());meta=json.loads((root/'models/model_metadata.json').read_text());winner=meta['selected_model']
    test=pd.read_csv(r/'test_metrics.csv');external=pd.read_csv(r/'external_imdb_metrics.csv');val=pd.read_csv(r/'validation_metrics.csv')
    domains=pd.read_csv(r/'domain_metrics.csv');history=pd.read_csv(r/'training_history.csv');pred=pd.read_csv(r/'selected_test_predictions.csv',keep_default_na=False);extpred=pd.read_csv(r/'selected_external_predictions.csv',keep_default_na=False)
    cal=pd.read_csv(r/'calibration.csv')
    def save(fig,name):fig.savefig(figs/name,dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12.2,4.8))
    frame.groupby(['source','sentiment']).size().unstack().loc[['Amazon','Yelp','IMDb']].plot.bar(ax=ax[0],color=[RED,TEAL]);ax[0].set_title('Original reviews by source and label');ax[0].set_xlabel('');ax[0].tick_params(axis='x',rotation=0);ax[0].legend(frameon=False)
    names=['Train','Validation','Customer test','IMDb external','Excluded'];vals=[audit[k] for k in ['train','validation','test','external_imdb','excluded']]
    b=ax[1].barh(names,vals,color=[BLUE,TEAL,GOLD,PURPLE,GRAY]);ax[1].invert_yaxis();ax[1].bar_label(b,padding=3);ax[1].set_xlim(0,max(vals)*1.17);ax[1].set_title('Complete 3,000-row split accounting')
    fig.tight_layout();save(fig,'01_source_and_split.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.7))
    train=frame[frame.split=='train']
    for s,c in [('Amazon',BLUE),('Yelp',TEAL),('IMDb',PURPLE)]:
        f=frame[(frame.source==s)&(frame.split!='excluded')]
        ax[0].hist(f.word_count,bins=np.arange(0,90,3),alpha=.55,color=c,label=s)
    ax[0].set(xlabel='Token count (word/punctuation)',ylabel='Reviews',title='Review length by source (up to 90 tokens)');ax[0].legend(frameon=False)
    for s,c in [('Negative',RED),('Positive',TEAL)]:
        f=train[train.sentiment==s];ax[1].hist(f.bert_tokens_including_special,bins=np.arange(0,70,2),color=c,label=s,alpha=.55)
    ax[1].axvline(64,ls='--',color=GRAY,label='BERT sequence limit');ax[1].set(xlabel='WordPiece tokens incl. specials',ylabel='Training reviews',title='Sequence length and truncation');ax[1].legend(frameon=False,fontsize=9)
    fig.tight_layout();save(fig,'02_text_length.png')
    fig,ax=plt.subplots(1,2,figsize=(11,5.8));stop=set('a an and are as at be but by for from had has have i in is it its me my of on or our so that the their them then this to very was we were with you your'.split())
    for a,s,c in zip(ax,['Negative','Positive'],[RED,TEAL]):
        freq=Counter(t for text in train[train.sentiment==s].clean_text for t in word_tokens(text) if t.isalpha() and t not in stop)
        top=freq.most_common(15);q=a.barh([k for k,_ in top],[n for _,n in top],color=c);a.invert_yaxis();a.bar_label(q,padding=2,fontsize=8);a.set_title(f'{s} training token counts');a.set_xlim(0,max(n for _,n in top)*1.15)
    fig.suptitle('Frequent training words | display-only common words omitted',fontweight='bold');fig.tight_layout();save(fig,'03_training_words.png')
    coef=pd.read_csv(r/'tfidf_top_features.csv');fig,ax=plt.subplots(1,2,figsize=(12,6))
    for a,s,c in zip(ax,['Negative','Positive'],[RED,TEAL]):
        q=coef[coef.direction==s].copy();q=q.sort_values('coefficient',ascending=(s=='Negative')).head(12)
        a.barh(q.feature.str.replace('word__','word: ',regex=False).str.replace('char__','char: ',regex=False),q.coefficient,color=c);a.invert_yaxis();a.set_title(f'{s} | large TF-IDF LR coefficients');a.set_xlabel('Logistic regression coefficient')
    fig.tight_layout();save(fig,'04_tfidf_coefficients.png')
    fig,ax=plt.subplots(2,3,figsize=(15,7.6),sharex='col')
    for j,k in enumerate(['text_cnn','bert_frozen','bert_finetuned']):
        h=history[history.model==k];b=int(val[val.model==k].best_epoch.iloc[0]);a=ax[0,j]
        a.plot(h.epoch,h.accuracy,'o-',color=BLUE,label='Train accuracy');a.plot(h.epoch,h.val_accuracy,'o-',color=TEAL,label='Val accuracy');a.plot(h.epoch,h.val_macro_f1,'o--',color=GOLD,label='Val macro F1');a.axvline(b,ls=':',color=GRAY);a.yaxis.set_major_formatter(PercentFormatter(1));a.set_title(NAMES[k]);a.legend(frameon=False,fontsize=8)
        a=ax[1,j];a.plot(h.epoch,h.loss,'o-',color=BLUE,label='Train loss');a.plot(h.epoch,h.val_loss,'o-',color=TEAL,label='Val loss');a.axvline(b,ls=':',color=GRAY);a.set_title('Cross-entropy');a.set_xlabel('Epoch');a.legend(frameon=False,fontsize=8)
    fig.tight_layout();save(fig,'05_training_curves.png')
    fig,a=plt.subplots(figsize=(11.5,5));i=np.arange(len(test));b=a.bar(i-.18,test.macro_f1,.36,color=TEAL,label='Amazon/Yelp test');c=a.bar(i+.18,external.macro_f1,.36,color=PURPLE,label='External IMDb')
    a.bar_label(b,labels=[f'{v:.3f}' for v in test.macro_f1],padding=3,fontsize=9);a.bar_label(c,labels=[f'{v:.3f}' for v in external.macro_f1],padding=3,fontsize=9);a.set_xticks(i,[NAMES[k] for k in test.model],rotation=12);a.set_ylim(0,1.13);a.set_ylabel('Macro F1');a.set_title('Held-out customer reviews vs external review domain');a.legend(frameon=False);save(fig,'06_model_comparison.png')
    fig,ax=plt.subplots(1,2,figsize=(9.2,4.5))
    for a,s,title in zip(ax,['test','external'],['Customer test','External IMDb']):
        cm=pd.read_csv(r/f'{winner}_{s}_confusion_matrix.csv',index_col=0).to_numpy();a.imshow(cm,cmap='Blues')
        for i in range(2):
            for j in range(2):a.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=15,color='white' if cm[i,j]>cm.max()*.5 else INK)
        a.set_xticks([0,1],['Negative','Positive']);a.set_yticks([0,1],['Negative','Positive']);a.set(xlabel='Predicted',ylabel='Actual',title=title)
    fig.suptitle(f'{NAMES[winner]} | confusion matrices',fontweight='bold');fig.tight_layout();save(fig,'07_confusion_matrices.png')
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for key,c in zip(test.model,COLORS):
        z=np.load(r/f'{key}_test_probabilities.npz');y=z['y_true'];p=z['probabilities'][:,1]
        fp,tp,_=roc_curve(y,p);prec,rec,_=precision_recall_curve(y,p);row=test[test.model==key].iloc[0]
        ax[0].plot(fp,tp,color=c,label=f'{NAMES[key]} ({row.roc_auc:.3f})');ax[1].plot(rec,prec,color=c,label=f'{NAMES[key]} ({row.average_precision:.3f})')
    ax[0].plot([0,1],[0,1],'--',color=GRAY);ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Customer test ROC (AUC)')
    ax[1].set(xlabel='Positive recall',ylabel='Positive precision',title='Customer test PR (AP)')
    for a in ax:a.legend(frameon=False,fontsize=8,loc='lower right');a.set_xlim(0,1.01);a.set_ylim(0,1.03)
    fig.tight_layout();save(fig,'08_roc_and_pr.png')
    fig,a=plt.subplots(figsize=(10,5.3));piv=domains.pivot(index='model',columns='source',values='macro_f1').loc[test.model,['Amazon','Yelp','IMDb']];m=piv.to_numpy()
    a.imshow(m,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):a.text(j,i,f'{m[i,j]:.3f}',ha='center',va='center',color='white' if m[i,j]>.6 else INK,fontsize=13)
    a.set_xticks(range(3),['Amazon test','Yelp test','IMDb external']);a.set_yticks(range(len(piv)),[NAMES[k] for k in piv.index]);a.set_title('Macro F1 by source | independent IMDb probe');fig.tight_layout();save(fig,'09_domain_performance.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.8));a=ax[0];a.plot([0,1],[0,1],'--',color=GRAY,label='Perfect calibration');a.scatter(cal.mean_confidence,cal.accuracy,s=np.sqrt(cal.n)*10,color=TEAL);a.set(xlim=(0,1.04),ylim=(0,1.02),xlabel='Mean max confidence',ylabel='Observed accuracy',title=f'Customer test reliability | ECE {meta["ece"]:.2%}');a.legend(frameon=False)
    a=ax[1];bins=np.linspace(.5,1,21);a.hist(pred[pred.correct].confidence,bins=bins,color=TEAL,alpha=.7,label='Correct');a.hist(pred[~pred.correct].confidence,bins=bins,color=RED,alpha=.8,label='Incorrect');a.set(xlabel='Max class probability',ylabel='Reviews',title='Confidence by correctness');a.legend(frameon=False);fig.tight_layout();save(fig,'10_confidence.png')
    # Disjoint or explicitly named diagnostic slices, not tuning.
    slices=[]
    for name,mask in [('Negation present',pred.negation_present),('No negation',~pred.negation_present),('Short (≤5 tokens)',pred.word_count<=5),('Medium (6–15)',pred.word_count.between(6,15)),('Long (>15)',pred.word_count>15)]:
        sub=pred[mask];slices.append({'slice':name,'reviews':len(sub),'correct':int(sub.correct.sum()),'accuracy':float(sub.correct.mean()) if len(sub) else None})
    sl=pd.DataFrame(slices);sl.to_csv(r/'test_error_slices.csv',index=False)
    fig,a=plt.subplots(figsize=(9,5));b=a.barh(sl['slice'],sl.accuracy,color=[GOLD,BLUE,TEAL,TEAL,TEAL]);a.invert_yaxis();a.bar_label(b,labels=[f'{v:.1%}  (n={n})' for v,n in zip(sl.accuracy,sl.reviews)],padding=3);a.set_xlim(0,1.22);a.xaxis.set_major_formatter(PercentFormatter(1));a.set_title('Diagnostic test slices | sample sizes shown');save(fig,'11_error_slices.png')
    # Actual test examples plus high-confidence errors; do not present them as new independent validation.
    examples=[]
    for source in ['Amazon','Yelp']:
        for label in [0,1]:
            row=pred[(pred.source==source)&(pred.label==label)].iloc[0]
            examples.append(row)
    pd.DataFrame(examples).to_csv(root/'examples/actual_test_examples.csv',index=False)
    pred[~pred.correct].sort_values('confidence',ascending=False).to_csv(r/'test_misclassifications.csv',index=False)
    extpred[~extpred.correct].sort_values('confidence',ascending=False).to_csv(r/'external_misclassifications.csv',index=False)
    # Display concise KPI and four charts without pretending external accuracy is customer performance.
    row=test[test.model==winner].iloc[0];out=external[external.model==winner].iloc[0];fig=plt.figure(figsize=(14,9.5));fig.suptitle('CUSTOMER REVIEW SENTIMENT ANALYSIS',x=.04,y=.975,ha='left',fontsize=25,fontweight='bold')
    fig.text(.04,.93,f'Project 20  |  Amazon + Yelp customer test  |  {NAMES[winner]} selected on validation',fontsize=12,color=GRAY)
    for j,(k,v) in enumerate([('CUSTOMER ACCURACY',f'{row.accuracy:.2%}'),('CUSTOMER MACRO F1',f'{row.macro_f1:.4f}'),('CORRECT / TEST',f'{pred.correct.sum()} / {len(pred)}'),('IMDb EXTERNAL F1',f'{out.macro_f1:.4f}')]):
        xx=.045+j*.246;fig.text(xx,.875,k,fontweight='bold',color=GRAY,fontsize=10);fig.text(xx,.82,v,fontweight='bold',fontsize=25,color=TEAL if j==0 else INK)
    gs=fig.add_gridspec(2,2,left=.13,right=.97,bottom=.125,top=.755,hspace=.48,wspace=.42)
    a=fig.add_subplot(gs[0,0]);b=a.barh([NAMES[k] for k in test.model],test.macro_f1,color=COLORS);a.invert_yaxis();a.bar_label(b,labels=[f'{v:.3f}' for v in test.macro_f1],padding=3,fontsize=9);a.set_xlim(0,1.12);a.set_title('Main test macro F1',loc='left')
    a=fig.add_subplot(gs[0,1]);dom=domains[domains.model==winner].set_index('source').loc[['Amazon','Yelp','IMDb']];b=a.barh(['Amazon test','Yelp test','IMDb external'],dom.accuracy,color=[BLUE,TEAL,PURPLE]);a.invert_yaxis();a.bar_label(b,labels=[f'{v:.1%}' for v in dom.accuracy],padding=3);a.xaxis.set_major_formatter(PercentFormatter(1));a.set_xlim(0,1.13);a.set_title('Accuracy by review source',loc='left')
    a=fig.add_subplot(gs[1,0]);cm=pd.read_csv(r/f'{winner}_test_confusion_matrix.csv',index_col=0).to_numpy();a.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2):a.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()*.5 else INK,fontsize=15)
    a.set_xticks([0,1],['Negative','Positive']);a.set_yticks([0,1],['Negative','Positive']);a.set(xlabel='Predicted',ylabel='Actual',title='Customer test confusion matrix')
    a=fig.add_subplot(gs[1,1]);a.plot([0,1],[0,1],'--',color=GRAY);a.scatter(cal.mean_confidence,cal.accuracy,s=np.sqrt(cal.n)*11,color=TEAL);a.set(xlim=(0,1.04),ylim=(0,1.02),xlabel='Mean confidence',ylabel='Observed accuracy',title=f'Reliability | ECE {meta["ece"]:.2%}')
    fig.text(.04,.025,'Source: Kotzias (2015), UCI Sentiment Labelled Sentences, CC BY 4.0. English binary sentence benchmark; no neutral category.',color=GRAY,fontsize=10)
    save(fig,'12_sentiment_analysis_overview.png')
    print('Created',len(list(figs.glob('*.png'))),'figures and real held-out examples.',flush=True)
if __name__=='__main__':main()
