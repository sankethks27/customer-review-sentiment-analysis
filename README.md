# Phase 21 · Project 20 — Customer Review Sentiment Analysis

## Project Results

### Customer Review Sentiment Analysis

![Sentiment Analysis Dashboard](reports/figures/12_sentiment_analysis_overview.png)

## Streamlit Live Application

https://sanketh-customer-review-sentiment-analysis.streamlit.app/

**Advanced | Python · NLP · Deep Learning · Transformers · TensorFlow/Keras · scikit-learn**

## Business question
Can a text classifier suggest positive/negative sentiment for English customer-review sentences, and how well does it transfer to a distinct review source without seeing its labels during training? Compare a class-prior baseline, TF-IDF logistic regression, scratch TextCNN, frozen pretrained BERT-Tiny and partially fine-tuned BERT-Tiny. Pick using validation macro F1, not test accuracy. This is a controlled binary benchmark and is not a production customer-feedback system.

## Start here
Extract the complete outer ZIP. Original UCI data, local pretrained BERT weights/vocabulary/license, processed data and all trained checkpoints are supplied. Only Python package installation requires internet if dependencies are not already installed.
- reports/Customer_Review_Sentiment_Analysis.html: executed notebook viewable without Jupyter.
- reports/figures/12_sentiment_analysis_overview.png: results dashboard.
- reports/FINDINGS.md, MODEL_CARD.md and data/README.md: methodology and limitations.

### Windows PowerShell (Python 3.12 recommended)
From extracted project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Open notebooks/Customer_Review_Sentiment_Analysis.ipynb and Run All. Notebook replays actual trained outputs by default; set RETRAIN=True to rebuild. Direct venv Python avoids activation/PowerShell policy and PATH issues. Tested on Linux CPU with Python 3.12, TF 2.20.0; native Windows recent TF runs CPU. Wheels/version compatibility varies by OS/architecture.

Linux/macOS:
```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

## Predict a review
```powershell
.\.venv\Scripts\python.exe src/predict.py --text "The product exceeded my expectations."
.\.venv\Scripts\python.exe src/predict.py --text "The product exceeded my expectations." --model bert_finetuned
.\.venv\Scripts\python.exe src/predict.py --replay
```

The first CLI uses the validation-selected checkpoint, the second demonstrates the fine-tuned Transformer explicitly, and either can be overridden with --model tfidf_logistic, text_cnn, bert_frozen or bert_finetuned. Each returns predicted sentiment and both probabilities. This input is simply a demonstration, not training data. Replay regenerates all customer-test and IMDb external probabilities and compares them against the original saved scores. Neutral, mixed or arbitrary languages are forced into two labels; do not treat a confident binary output as a reliable real-world diagnosis.

## Rebuild from scratch
```powershell
.\.venv\Scripts\python.exe src/verify_sources.py
.\.venv\Scripts\python.exe run_project.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src/build_notebook.py --execute
```

Maximum epochs: 12 scratch TextCNN, 6 frozen BERT, 8 fine-tune. Early stopping may shorten learning. CPU training can take several minutes or longer and exact scores may differ on other TF/backends. Retraining overwrites outputs; retain the original ZIP. Rebuild notebook after retraining. If external kernel sockets are unavailable run normally in JupyterLab or use --execute --in-process.

## Project structure
```
README.md / MODEL_CARD.md / requirements.txt / run_project.py
data/
  README.md                      Attribution, dictionary and split protocol
  original/                      Full original UCI 3,000-sentence archive
  processed/                     3,000-row manifest, all splits, token arrays, audit and training vocab
models/
  pretrained_bert/               Original model.safetensors, vocabulary, config, card, LICENSE, upstream hashes, initialization audit
  tfidf_logistic.joblib          Trained classical pipeline
  text_cnn.keras                 Trained word-embedding TextCNN
  bert_frozen.keras              Head trained on frozen BERT encoder
  bert_finetuned.keras           Best partially fine-tuned checkpoint
  *_architecture.txt             Model summaries
  model_metadata.json            Selection, seeds, source hashes, versions, times
src/
  tokenize_text.py               BERT-compatible WordPiece, scratch tokens/vocab
  prepare.py                     ZIP parsing, source integrity, dedup, split, tokenize
  verify_sources.py              Verify original archive and BERT files
  bert_model.py                  Compact BERT architecture, exact pretrained mapping
  model.py                       Training/validation and final independent evaluations
  visualize.py                   Twelve figures, error slices, review examples
  summarize.py                   Findings
  predict.py                     Single review inference + full replay
  build_notebook.py              Executed notebook / HTML exporter
notebooks/
  Customer_Review_Sentiment_Analysis.ipynb
examples/
  actual_test_examples.csv       Sample real test sentences and model predictions
reports/
  Customer_Review_Sentiment_Analysis.html
  FINDINGS.md
  validation_metrics.csv / tfidf_validation_trials.csv
  training_history.csv / training_log.txt
  test_metrics.csv / external_imdb_metrics.csv / domain_metrics.csv
  *_test_probabilities.npz / *_external_probabilities.npz
  *_classification_report.csv / *_confusion_matrix.csv
  selected_test_predictions.csv / selected_external_predictions.csv
  test_misclassifications.csv / external_misclassifications.csv
  calibration.csv / tfidf_top_features.csv / test_error_slices.csv
  test_log.txt / execution_log.txt
  figures/                        12 PNG figures
tests/test_project.py
PROJECT_MANIFEST.sha256
```

## Real source and workflow
UCI Sentiment Labelled Sentences (Kotzias, 2015, CC BY 4.0; doi:10.24432/C57604). 3,000 original genuine review excerpts: Amazon, Yelp, IMDb. All included. Scope main customer-domain model to Amazon/Yelp: 1,387 train, 298 validation, 298 test (21 original duplicates across all domains excluded: 17 customer and 4 IMDb). 996 deduplicated IMDb reviews are an auxiliary held-out domain evaluation. Dedup normalized exact text and token signature; all model partitions disjoint. WordPiece sequence length 64; 5 active rows truncated. No neutral or synthetic labels.

TF-IDF features word/char ngrams, LR C chosen from 0.5/2/8 via validation. Scratch TextCNN learns train-only word embeddings and masked convolutional pooling. BERT-Tiny architecture matches official Google 2-layer, 128 hidden, 2-head encoder and loads every encoder parameter from verified original safetensors. Uses original uncased WordPiece vocabulary; mean pooling ignores padding; classifier head trained first with backbone frozen, then final Transformer block unfreezed and head fine-tuned at lower learning rate. Original MLM/NSP/pooler heads unused. Original base weights and license included; native Keras implementation avoids requiring PyTorch or Transformers package. Full fine-tuning is not claimed. All models selected and checkpoints saved on validation before test scores.

## Limitations
Binary clear-polarity English sentence labels, exactly balanced source samples, limited historical domains; no neutral/mixed class; no user/product/time IDs; near-duplicate semantics unknown; no representative external business validation, arbitrary smartphone/multilingual/sarcastic reviews, spam, drift, fairness subgroup data, or full review length. IMDb external is only a domain probe. Confidence and diagnostic scores do not prove real customer satisfaction. Original BERT pretraining membership unknown; no label leakage from project IMDb rows. Consult MODEL_CARD.md.
