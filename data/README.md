# Original customer review dataset and processed data

## Source and attribution

Dimitrios Kotzias (2015). **Sentiment Labelled Sentences** [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57604 ; https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences. Direct original archive: https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip. License: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/. Research paper: Kotzias et al., “From Group to Individual Labels using Deep Features,” KDD 2015. Attribution is retained in the original bundled readme.

3,000 real source review sentences (1,000 each Amazon cell-phone/product reviews, Yelp restaurant reviews, IMDb movie reviews), balanced positive/negative labels per source. 0 = Negative, 1 = Positive. Source creators selected sentences with clear polarity, rather than neutral/mixed sentences. These are review excerpts/sentences, not necessarily entire reviews, customer accounts, ratings or population samples. No synthetic reviews were generated or used in fit/evaluation.

## Split and cleaning
- Original source ZIP included unchanged. SHA-256 of the archive and each text member recorded in data_audit.json.
- Parse physical newline-delimited UTF-8 rows using the final TAB separator. Keep raw text and original row ID; Unicode NFKC/whitespace cleaning only. Preserve punctuation and negations.
- Deduplication: union normalized casefolded text and exact 64-token padded/truncated BERT input hashes. Exclude conflicting-label groups if they exist (none found here), keep one representative per exact duplicate group, prioritize Amazon/Yelp if a group spans the auxiliary source. 21 redundant source rows excluded from modeling but preserved in the manifest and original archive. No grouping by product, restaurant, reviewer or time is possible from the supplied fields; approximate semantic duplicates not assessed.
- Stratify customer review splits by source+label using fixed seeds 42/43. 1,387 train, 298 validation, 298 main customer test. 996 unique IMDb rows used only as external evaluation. Selection solely on Amazon/Yelp validation; no IMDb labeled training or selection. 21 excluded + 2,979 model rows = 3,000 original.
- For TF-IDF word/character ngrams and scratch TextCNN, learned vocabulary/weights use only training data. The original BERT WordPiece vocabulary was obtained with the official pretrained weights; lowercased, accent-stripped, punctuation-aware greedy tokenization. IDs [PAD]=0, [UNK]=100, [CLS]=101, [SEP]=102. 64-token maximum including special tokens, right padding/truncation; exact masks discard padding from attention/pooling. Five active source examples exceed the BERT cap. Negation flags and word counts are diagnostic only, not extra model features.
- The independent IMDb probe is a source-domain shift, not additional customer-domain test data.

## Files
| File | Contents |
|---|---|
| original/Sentiment_Labelled_Sentences_Original.zip | Full original UCI archive, text files and readme |
| processed/review_manifest.csv | One row per original source sentence, including exclusions and reason |
| processed/clean_model_reviews.csv | All active model rows and their split assignments |
| processed/train_reviews.csv, validation_reviews.csv, test_reviews.csv | Customer partitions |
| processed/external_imdb_reviews.csv | External source evaluation only |
| processed/encoded_reviews.npz | Encoded WordPiece IDs, scratch word IDs, labels, manifest indices per split |
| processed/train_word_vocabulary.json | Scratch TextCNN word vocabulary fitted only on training reviews |
| processed/split_counts.csv | Counts by split/source/sentiment |
| processed/data_audit.json | Integrity, original file hashes, counts, overlap and truncation |

### Manifest dictionary
- row_id, source, line_number: stable source key (1-based physical record number excluding blank lines).
- text, clean_text: source string and normalized text; original archive authoritative.
- label, sentiment: binary supplied label/name.
- normalized_text_sha256, bert_token_sha256, duplicate_group: exact-content grouping keys.
- word_count: regex token count (includes punctuation), bert_tokens_including_special: untruncated WordPiece count plus CLS/SEP.
- bert_truncated: >64 pieces including specials; negation_present: basic lexical indicator.
- split: train/validation/test/external_imdb/excluded; exclusion_reason: empty for active row, explicit reason for excluded row.

NC: balanced positive/negative review selection does not represent actual real-world business sentiment prevalence.
