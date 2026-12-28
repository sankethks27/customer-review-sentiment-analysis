"""Build genuine executed sentiment notebook and portable HTML."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from tokenize_text import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 20 — Customer Review Sentiment Analysis

**Phase 21 | Advanced portfolio | Python · NLP · Machine Learning · Deep Learning · Transformers**

**Business problem:** Classify actual English customer-review sentences as positive or negative. Compare TF-IDF logistic regression, scratch TextCNN, and genuine pretrained BERT-Tiny on unseen customer reviews and a distinct review domain.

**Source:** [UCI Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), Kotzias (2015), CC BY 4.0. The dataset contains 3,000 real sentences from Amazon, Yelp and IMDb, balanced binary labels by source. Amazon/Yelp are the main customer task; IMDb is an external movie-review domain probe. No neutral or synthetic training examples. All raw rows are included.

**Transformer:** [Google BERT-Tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2), 2 blocks, 128 hidden units, 2 attention heads, 30,522-token WordPiece vocabulary. The official numeric weights, config, vocabulary and Apache 2.0 license are provided. Native Keras encoder loads 37 original contextual tensors exactly, with dense kernels transposed; masked mean pooling, not original pretraining heads. Default notebook replays existing trained checkpoints and reports. Set RETRAIN=True to train again."""),
code("""from pathlib import Path
import sys,json
ROOT=Path.cwd()
if not (ROOT/'src').exists():ROOT=ROOT.parent
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import display,Image
from prepare import prepare,LABELS
from tokenize_text import WordPiece,word_tokens
from verify_sources import verify
from bert_model import BertEncoder,MaskedMean,ZeroPadding,MaskedMax
from model import train
from visualize import main as charts
from summarize import main as summarize
from predict import replay,classify
RETRAIN=False
if RETRAIN:
    prepare()
    verify()
    train(cnn_epochs=12,head_epochs=6,fine_epochs=8)
    charts()
    summarize()
P=ROOT/'reports';D=ROOT/'data/processed'
def table(name):display(pd.read_csv(P/name,keep_default_na=False))
def chart(name):display(Image(filename=str(P/'figures'/name)))
print('TensorFlow',tf.__version__,'NumPy',np.__version__)
print(verify())
audit=json.loads((D/'data_audit.json').read_text())
d=np.load(D/'encoded_reviews.npz',allow_pickle=False)
meta=json.loads((ROOT/'models/model_metadata.json').read_text())
display(pd.Series(audit).to_frame('value'))"""),
md("""## 1. Integrity, cleaning and source split
Parse physical LF-separated UTF-8 TSV records, preserving raw review text. Unicode NFKC and whitespace normalization only; retain punctuation and negations. Union duplicate groups by exact normalized-casefolded text and exact 64-token BERT input signature. Exclude 21 redundant records (no conflicting label group); keep all 3,000 originals. Use 1,387 train, 298 validation, 298 customer test, plus 996 distinct IMDb external. Stratify customer splits by source and label. No exact duplicate overlap; approximate duplicates and same-customer/product grouping are unknown. Balanced labels are not the prevalence of real business sentiment."""),
code("""frame=pd.read_csv(D/'review_manifest.csv',keep_default_na=False)
display(frame[['row_id','source','label','sentiment','split','exclusion_reason','word_count','bert_tokens_including_special']].head(10))
display(pd.read_csv(D/'split_counts.csv'))
active=frame[frame.split!='excluded']
for c in ['normalized_text_sha256','bert_token_sha256','duplicate_group']:
    assert active.groupby(c).split.nunique().max()==1
assert set(frame[frame.split=='external_imdb'].source)=={'IMDb'}
for split in ['train','val','test','external']:
    print(split,d['bert_'+split].shape,np.bincount(d['y_'+split]))
print('Duplicate and split integrity checks: PASS')
chart('01_source_and_split.png')
chart('02_text_length.png')
chart('03_training_words.png')"""),
md("""## 2. NLP representations and TF-IDF baseline
Word unigrams/bigrams and character 3–5 grams form a train-only TF-IDF representation. Logistic regularization C selected on validation from 0.5, 2 and 8. Coefficients reflect model associations, not causal drivers. Scratch TextCNN uses train-only regex token vocabulary. BERT uses original uncased WordPiece vocabulary, accent stripping/lowercase, punctuation splitting and special [CLS]/[SEP]; fixed length 64 with right padding, 5 active rows truncated. Negation retained. Char ngrams learn spelling and local patterns; no stopword removal for modeling."""),
code("""tok=WordPiece(ROOT/'models/pretrained_bert/vocab.txt')
sentence='The product is not good.'
ids,n=tok.encode(sentence)
print('Illustrative sentence only:',sentence)
print('Word tokens:',word_tokens(sentence))
print('WordPiece:',tok.tokenize(sentence))
print('BERT IDs incl. CLS/SEP:',ids[:min(n,64)])
print('Selected logistic C:',meta['tfidf_C'])
table('tfidf_validation_trials.csv')
chart('04_tfidf_coefficients.png')"""),
md("""## 3. Deep learning and pretrained BERT
TextCNN learns word embeddings from train, uses width-3/5 temporal convolution, masked max pooling, dense and dropout. BERT uses original embeddings and two Transformer layers with masked scaled dot-product attention, residual LayerNorm, GELU feed-forward and masked mean pooling. Initialize 37 verified encoder tensors from original safe numeric weights. Frozen BERT trains classifier head only; partially fine-tuned BERT begins with best frozen checkpoint and trains final encoder block plus head. Embeddings and first block stay frozen. Checkpoints selected by validation macro F1; exact ties favor fewer parameters then model name. The class-prior baseline has no text input. No test or IMDb labels are used for model selection."""),
code("""init=json.loads((ROOT/'models/pretrained_bert/initialization_audit.json').read_text())
display(pd.Series({k:v for k,v in init.items() if k not in ['encoder_tensor_names','intentionally_unused_pretraining_tensors']}).to_frame('value'))
print('Unused pretraining heads:',init['intentionally_unused_pretraining_tensors'])
for key in ['text_cnn','bert_frozen','bert_finetuned']:
    model=tf.keras.models.load_model(ROOT/'models'/f'{key}.keras',compile=False)
    print(key,'total parameters',model.count_params())
    model.summary()
table('validation_metrics.csv')
print('Validation-selected:',meta['selected_model'])
print('Recorded training seconds:',meta['training_seconds'])
chart('05_training_curves.png')"""),
md("""## 4. Held-out customer performance
Accuracy measures the fraction of correct sentences. Macro F1 weights the two classes equally. Positive precision/recall, negative recall, ROC-AUC, average precision and log loss examine different aspects of the model. Test metrics are final descriptive evidence, not a model-selection mechanism. If a different candidate has higher test accuracy, preserve the original validation-selected checkpoint."""),
code("""table('test_metrics.csv')
selected=meta['selected_model']
display(pd.read_csv(P/f'{selected}_test_classification_report.csv',index_col=0).round(4))
display(pd.read_csv(P/f'{selected}_test_confusion_matrix.csv',index_col=0))
chart('08_roc_and_pr.png')"""),
md("""## 5. Domain-shift evaluation
IMDb was held aside from fit, learned word vocabulary, candidate selection, threshold selection and tuning. It represents a movie-review domain rather than an external customer validation corpus. Pretrained BERT's exact historical corpus membership cannot be independently ruled out. Compare accuracy and macro F1 separately for Amazon test, Yelp test and IMDb external."""),
code("""table('external_imdb_metrics.csv')
table('domain_metrics.csv')
display(pd.read_csv(P/f'{selected}_external_classification_report.csv',index_col=0).round(4))
chart('06_model_comparison.png')
chart('07_confusion_matrices.png')
chart('09_domain_performance.png')"""),
md("""## 6. Error slices and confidence
Review examples of errors, including negated text and length groups; this is diagnostic after selection, not tuning. Slices overlap and contain finite samples. Reliability groups max model confidence into ten equal-width bins, comparing observed accuracy and mean confidence. ECE describes the weighted gap, not certainty; calibration has not been fit or validated externally. Raw error tables retain authentic source review texts."""),
code("""table('test_error_slices.csv')
table('calibration.csv')
print('Customer test ECE:',meta['ece'])
display(pd.read_csv(P/'test_misclassifications.csv',keep_default_na=False)[['row_id','source','text','sentiment','predicted_sentiment','confidence']].head(8))
chart('10_confidence.png')
chart('11_error_slices.png')"""),
md("""## 7. Offline prediction and reproducibility
Use src/predict.py with --text for single review inference, --model bert_finetuned for an explicit Transformer prediction, or --replay for all customer-test and external scores. Example rows are genuine held-out reviews, not novel benchmark data. Neutral or mixed text is forced into a binary label; do not infer guaranteed real-world sentiment from model confidence."""),
code("""display(pd.read_csv(ROOT/'examples/actual_test_examples.csv',keep_default_na=False))
print('Validation-selected inference:')
print(json.dumps(classify('The product exceeded my expectations.'),indent=2))
print('Explicit fine-tuned Transformer inference:')
print(json.dumps(classify('The product exceeded my expectations.',model_key='bert_finetuned'),indent=2))
result=replay();print(result)
for item in result['results']:
    metric_file='test_metrics.csv' if item['split']=='test' else 'external_imdb_metrics.csv'
    row=pd.read_csv(P/metric_file).query('model == @selected').iloc[0]
    assert np.isclose(item['accuracy'],row.accuracy) and item['replay']=='PASS'
assert audit['split_overlap']==0 and len(frame)==3000
print('All notebook reconciliation checks: PASS')
chart('12_sentiment_analysis_overview.png')"""),
md("""## 8. Conclusion
The most recent or largest architecture is not automatically the best. Preserve validation selection and report actual main test and external domain metrics. Study lexical coefficients, model errors, confidence and overfitting. This historical, deliberately polarized, binary English sentence corpus does not represent neutral reviews or current customer sentiment prevalence. Collect full representative reviews with neutral/mixed labels and customer/product/time group splits, test robustly across languages and changing domains, calibrate on independent development data and include human review before deployment. Complete ZIP contains all original reviews, encoded arrays, four learned models, authentic pretrained BERT weights, executed notebook/HTML, 12 charts, source code, docs and tests.""")
    ]
    return nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','file_extension':'.py','mimetype':'text/x-python'}})
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success:raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell; genuine saved cell outputs; external kernel sockets unavailable in builder."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/Customer_Review_Sentiment_Analysis.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"Customer_Review_Sentiment_Analysis"}})
        (ROOT/"reports/Customer_Review_Sentiment_Analysis.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
