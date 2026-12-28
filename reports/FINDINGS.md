# Findings — Customer Review Sentiment Analysis

## Executive result
**TextCNN** was chosen using validation macro F1 only. On the 298 deduplicated held-out Amazon/Yelp customer-review sentences, it classified **239/298 correctly (80.20%)**, macro F1 **0.8020**, ROC-AUC **0.9073**. Separately it classified **732/996 IMDb movie-review sentences correctly (73.49%)**, macro F1 **0.7340**. IMDb is an external source-specific domain-shift probe, not part of training/model selection and not a customer-domain performance claim.

## Validation selection
| Model | Accuracy | Macro F1 | Best epoch (phase) | Trainable parameters |
|---|---:|---:|---:|---:|
| TextCNN | 86.58% | 0.8658 | 11 | 211,090 |
| TF-IDF + LR | 82.55% | 0.8255 | N/A | 23,007 |
| BERT fine-tuned | 80.87% | 0.8087 | 8 | 206,658 |
| BERT frozen | 76.17% | 0.7617 | 2 | 8,386 |

TF-IDF C was selected on validation from 0.5, 2, 8; selected C = 8.0. The TextCNN uses a training-only word vocabulary. BERT-Tiny uses 37 actual verified Google encoder tensors, with safe numeric parsing, original uncased WordPiece vocabulary and masked multi-head attention. Frozen BERT trains a head and fine-tuned BERT unfreezes only the last block plus the head; chosen fine-tune initial weights are the best frozen phase. BERT pooler and pretraining heads (MLM/NSP) are intentionally unused; masked mean of token representations is used.

## Final test comparison
| Model | Customer accuracy | Customer macro F1 | Customer ROC-AUC | IMDb external accuracy | IMDb external macro F1 |
|---|---:|---:|---:|---:|---:|
| Class prior | 50.00% | 0.3333 | 0.5000 | 50.00% | 0.3333 |
| TF-IDF + LR | 81.21% | 0.8121 | 0.9014 | 73.80% | 0.7351 |
| TextCNN | 80.20% | 0.8020 | 0.9073 | 73.49% | 0.7340 |
| BERT frozen | 66.44% | 0.6644 | 0.7476 | 67.87% | 0.6785 |
| BERT fine-tuned | 76.85% | 0.7681 | 0.8217 | 72.69% | 0.7235 |

Highest observed customer test macro F1: **TF-IDF + LR** (0.8121). This is reported as a descriptive comparison, not used to replace the validation-selected **TextCNN**.

Fine-tuned BERT − frozen BERT customer macro F1: +0.1038. Fine-tuned BERT − TF-IDF customer macro F1: -0.0439. These are final descriptive comparisons, not a basis to replace the validation-selected checkpoint.

## Source-level diagnostic scores (selected model)
| Source | Reviews | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Amazon | 148 | 82.43% | 0.8243 |
| Yelp | 150 | 78.00% | 0.7800 |
| IMDb | 996 | 73.49% | 0.7340 |

## Customer test slices (selected model)
| Slice | Reviews | Accuracy |
|---|---:|---:|
| Negation present | 61 | 72.13% |
| No negation | 237 | 82.28% |
| Short (≤5 tokens) | 41 | 82.93% |
| Medium (6–15) | 170 | 81.76% |
| Long (>15) | 87 | 75.86% |

Negation-based and length-based slices overlap with one another; they are diagnostic only, not separately independent. Review test_misclassifications.csv for actual examples, and inspect model confidence and lexical coefficients. Coefficients indicate model associations, not causal sentiment drivers. Expected calibration error (ten equal-width bins): **14.69%**; mean confidence 94.89%. Confidence neither guarantees review correctness nor measures customer satisfaction. IMDb is a different task domain and its scores may differ.

## Recommendations for a portfolio or real customer-feedback workflow
Use the reproducible benchmark for learning. In deployment research gather representative full customer reviews, including neutral/mixed sentiment, language diversity, product/customer/time groups, class prevalence, and recent unseen labels. Measure data leakage via group/time split and performance by relevant subgroups, confidence calibration, false positive/negative costs, and human review. Do not infer real customer sentiment prevalence from the intentionally balanced, clearly polarized source sentences; no production monitoring or real-world decision validity established. No synthetic sentences were used in training or evaluation.
