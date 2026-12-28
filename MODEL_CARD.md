# Model card — binary sentiment classifier

## Scope
Positive/negative classification of English review sentences on Amazon products and Yelp restaurants. IMDb movie review sentences are separate external evaluation. The user requested real reviews, NLP, deep learning and Transformers; this project specifically chooses the UCI benchmark and compact pretrained BERT for CPU reproduction. No neutral class. No real-time customer data or generated reviews used.

## Source
Kotzias (2015), UCI Sentiment Labelled Sentences, CC BY 4.0, doi:10.24432/C57604. Original unchanged zip of 3,000 rows, 500 positives/500 negatives per source. Main split 1,387 train / 298 validation / 298 test, external 996 IMDb, 21 redundant exact duplicate rows excluded from model fit/eval, all 3,000 remain in original/manifest. Exact normalized text and BERT encoded signature duplicate groups held disjoint. Group IDs for individual customers/products or review time unavailable.

## Candidates
1. Image/text-agnostic class prior.
2. Word+character TF-IDF logistic regression with validation C grid, train-only vectorizer.
3. Scratch TextCNN, word embeddings learned only from train vocabulary; width-3/5 1D convolutions and padding-aware max pooling.
4. Frozen Google BERT-Tiny (google/bert_uncased_L-2_H-128_A-2, Apache 2.0): 2 layers, hidden 128, 2 attention heads, intermediate 512, 30,522 WordPiece vocab. Official source safetensors and config/vocab included. Confirmed official LFS SHA-256 and mapped 37 contextual encoder tensors exactly into custom Keras implementation (PyTorch dense kernels transposed). Segment IDs all zero; 64-token limit; padding attention masks; special tokens and masked mean pooled encoder representation. Original pooler and MLM/NSP heads intentionally not used.
5. Partially fine-tuned BERT-Tiny: initialize from best frozen checkpoint, embeddings and first block frozen, final block + classifier trainable; lower LR. Not full BERT fine-tuning.

Selection: highest main validation macro F1; fewer parameters and model name break exact ties, early-stopping/checkpoint by val macro F1. Test and IMDb results reported only after selection. Probabilities represent model scores, not guaranteed correctness; ECE is descriptive. Verify with source code and recorded metadata.

## Intended use
Education, offline portfolio, benchmark comparison. No real-world decision automation, customer ranking, individual profiling, or production readiness.

## Limitations
- Source samples intentionally balanced and overtly polarized; data cannot estimate true customer sentiment prevalence or identify a neutral/mixed class. Class labels and provenance are supplied by UCI.
- Sentence excerpts, not full documents; ambiguous, sarcastic, negated, multilingual, long or new-domain reviews may fail.
- No time/customer/product group fields, no near-semantic duplicate audit or reviewer-level independence assessment. Pretraining data membership cannot be proved absent.
- Source domain differences and limited labels limit generalization; no independent recent business reviews or real-world fairness audit. IMDb probe is a movie domain, not external customer validation.
- BERT 64-token input truncates longer sentences (five active examples); OOV words possible. Models can exploit lexical shortcuts. Coefficients are associations, not causal interpretations.
- No sentiment intensity or confidence threshold validated; binary decision forced.
- Treat metrics as offline benchmark evidence only. Collect representative consented data including neutral/mixed, grouped time/customer/product splits, calibration, human review, error cost analysis and drift evaluation before production use.

## Pretrained model citation
Google BERT Miniatures: Turc et al. (2019), “Well-Read Students Learn Better: On the Importance of Pre-training Compact Models,” https://arxiv.org/abs/1908.08962 ; source https://huggingface.co/google/bert_uncased_L-2_H-128_A-2 ; license Apache 2.0. Bert source notices supplied in models/pretrained_bert/LICENSE.txt and original model card.
