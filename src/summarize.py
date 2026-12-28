"""Render findings directly from measured metrics."""
import json
import pandas as pd
from tokenize_text import ROOT
from visualize import NAMES
def main(root=ROOT):
    r=root/'reports';meta=json.loads((root/'models/model_metadata.json').read_text());winner=meta['selected_model']
    v=pd.read_csv(r/'validation_metrics.csv');t=pd.read_csv(r/'test_metrics.csv');e=pd.read_csv(r/'external_imdb_metrics.csv');d=pd.read_csv(r/'domain_metrics.csv')
    p=pd.read_csv(r/'selected_test_predictions.csv');ep=pd.read_csv(r/'selected_external_predictions.csv');w=t[t.model==winner].iloc[0];external=e[e.model==winner].iloc[0]
    test_best=t.sort_values(['macro_f1','model'],ascending=[False,True]).iloc[0];
    tfidf=t[t.model=='tfidf_logistic'].iloc[0];ft=t[t.model=='bert_finetuned'].iloc[0];fr=t[t.model=='bert_frozen'].iloc[0]
    ts='\n'.join(f"| {NAMES[a.model]} | {a.accuracy:.2%} | {a.macro_f1:.4f} | {a.roc_auc:.4f} | {e.loc[e.model==a.model,'accuracy'].iloc[0]:.2%} | {e.loc[e.model==a.model,'macro_f1'].iloc[0]:.4f} |" for a in t.itertuples())
    vs='\n'.join(f"| {NAMES[a.model]} | {a.accuracy:.2%} | {a.macro_f1:.4f} | {a.best_epoch if a.best_epoch else 'N/A'} | {a.trainable_parameters:,} |" for a in v.itertuples())
    ds='\n'.join(f"| {a.source} | {a.reviews} | {a.accuracy:.2%} | {a.macro_f1:.4f} |" for a in d[d.model==winner].itertuples())
    slices=pd.read_csv(r/'test_error_slices.csv');ss='\n'.join(f"| {a.slice} | {a.reviews} | {a.accuracy:.2%} |" for a in slices.itertuples())
    info=f"""# Findings — Customer Review Sentiment Analysis

## Executive result
**{NAMES[winner]}** was chosen using validation macro F1 only. On the 298 deduplicated held-out Amazon/Yelp customer-review sentences, it classified **{int(p.correct.sum())}/{len(p)} correctly ({w.accuracy:.2%})**, macro F1 **{w.macro_f1:.4f}**, ROC-AUC **{w.roc_auc:.4f}**. Separately it classified **{int(ep.correct.sum())}/{len(ep)} IMDb movie-review sentences correctly ({external.accuracy:.2%})**, macro F1 **{external.macro_f1:.4f}**. IMDb is an external source-specific domain-shift probe, not part of training/model selection and not a customer-domain performance claim.

## Validation selection
| Model | Accuracy | Macro F1 | Best epoch (phase) | Trainable parameters |
|---|---:|---:|---:|---:|
{vs}

TF-IDF C was selected on validation from 0.5, 2, 8; selected C = {meta['tfidf_C']}. The TextCNN uses a training-only word vocabulary. BERT-Tiny uses 37 actual verified Google encoder tensors, with safe numeric parsing, original uncased WordPiece vocabulary and masked multi-head attention. Frozen BERT trains a head and fine-tuned BERT unfreezes only the last block plus the head; chosen fine-tune initial weights are the best frozen phase. BERT pooler and pretraining heads (MLM/NSP) are intentionally unused; masked mean of token representations is used.

## Final test comparison
| Model | Customer accuracy | Customer macro F1 | Customer ROC-AUC | IMDb external accuracy | IMDb external macro F1 |
|---|---:|---:|---:|---:|---:|
{ts}

Highest observed customer test macro F1: **{NAMES[test_best.model]}** ({test_best.macro_f1:.4f}). This is reported as a descriptive comparison, not used to replace the validation-selected **{NAMES[winner]}**.

Fine-tuned BERT − frozen BERT customer macro F1: {ft.macro_f1-fr.macro_f1:+.4f}. Fine-tuned BERT − TF-IDF customer macro F1: {ft.macro_f1-tfidf.macro_f1:+.4f}. These are final descriptive comparisons, not a basis to replace the validation-selected checkpoint.

## Source-level diagnostic scores (selected model)
| Source | Reviews | Accuracy | Macro F1 |
|---|---:|---:|---:|
{ds}

## Customer test slices (selected model)
| Slice | Reviews | Accuracy |
|---|---:|---:|
{ss}

Negation-based and length-based slices overlap with one another; they are diagnostic only, not separately independent. Review test_misclassifications.csv for actual examples, and inspect model confidence and lexical coefficients. Coefficients indicate model associations, not causal sentiment drivers. Expected calibration error (ten equal-width bins): **{meta['ece']:.2%}**; mean confidence {meta['mean_test_confidence']:.2%}. Confidence neither guarantees review correctness nor measures customer satisfaction. IMDb is a different task domain and its scores may differ.

## Recommendations for a portfolio or real customer-feedback workflow
Use the reproducible benchmark for learning. In deployment research gather representative full customer reviews, including neutral/mixed sentiment, language diversity, product/customer/time groups, class prevalence, and recent unseen labels. Measure data leakage via group/time split and performance by relevant subgroups, confidence calibration, false positive/negative costs, and human review. Do not infer real customer sentiment prevalence from the intentionally balanced, clearly polarized source sentences; no production monitoring or real-world decision validity established. No synthetic sentences were used in training or evaluation.
"""
    (r/'FINDINGS.md').write_text(info,encoding='utf-8');print(info,flush=True)
if __name__=='__main__':main()
