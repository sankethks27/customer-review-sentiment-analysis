"""Dataset integrity, pretrained transfer integrity, splits, metrics and inference tests."""
import sys,json,unittest
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import tensorflow as tf
from verify_sources import verify
from tokenize_text import WordPiece,fit_word_vocab,MAX_LEN,encode_word
from bert_model import safe_tensors,BertEncoder,MaskedMean
from predict import replay,classify
from prepare import LABELS
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=pd.read_csv(ROOT/'data/processed/review_manifest.csv',keep_default_na=False)
        cls.d=np.load(ROOT/'data/processed/encoded_reviews.npz')
        cls.meta=json.loads((ROOT/'models/model_metadata.json').read_text());cls.winner=cls.meta['selected_model']
    def test_source_files(self):
        self.assertEqual(verify()['official_pretrained_files_verified'],4);self.assertEqual(len(self.f),3000)
        self.assertEqual(self.f.source.value_counts().to_dict(),{'Amazon':1000,'Yelp':1000,'IMDb':1000})
        self.assertEqual(self.f.sentiment.value_counts().to_dict(),{'Negative':1500,'Positive':1500})
    def test_split_isolation(self):
        f=self.f[self.f.split!='excluded']
        self.assertEqual(f.duplicate_group.nunique(),len(f))
        for c in ['bert_token_sha256','normalized_text_sha256','duplicate_group']:self.assertEqual(f.groupby(c).split.nunique().max(),1)
        self.assertEqual(set(f[f.split=='external_imdb'].source),{'IMDb'})
        self.assertEqual(set(f[f.split.isin(['train','validation','test'])].source),{'Amazon','Yelp'})
        self.assertEqual(self.f.split.value_counts().to_dict(),{'train':1387,'external_imdb':996,'test':298,'validation':298,'excluded':21})
    def test_wordpiece_correctness(self):
        tok=WordPiece(ROOT/'models/pretrained_bert/vocab.txt');ids,n=tok.encode('Hello, world!')
        self.assertEqual(ids[:6].tolist(),[101,7592,1010,2088,999,102]);self.assertTrue((ids[6:]==0).all());self.assertEqual(n,6)
        self.assertEqual(len(tok.tokens),30522)
        for split,n in [('train',1387),('val',298),('test',298),('external',996)]:
            a=self.d['bert_'+split];self.assertEqual(a.shape,(n,MAX_LEN));self.assertTrue((a[:,0]==101).all());self.assertTrue(np.all(np.any(a==102,axis=1)))
    def test_training_vocabulary(self):
        actual=json.loads((ROOT/'data/processed/train_word_vocabulary.json').read_text())
        self.assertEqual(actual,fit_word_vocab(self.f.iloc[self.d['idx_train']].clean_text.tolist()))
        np.testing.assert_array_equal(self.d['word_test'],encode_word(self.f.iloc[self.d['idx_test']].clean_text.tolist(),actual))
    def test_selection(self):
        v=pd.read_csv(ROOT/'reports/validation_metrics.csv').sort_values(['macro_f1','parameters','model'],ascending=[False,True,True])
        self.assertEqual(v.iloc[0].model,self.winner)
        self.assertEqual(set(v.model),{'tfidf_logistic','text_cnn','bert_frozen','bert_finetuned'})
        self.assertLess(v.loc[v.model=='bert_frozen','trainable_parameters'].iloc[0],v.loc[v.model=='bert_finetuned','trainable_parameters'].iloc[0])
    def test_bert_transfer_weights(self):
        raw=safe_tensors(ROOT/'models/pretrained_bert/model.safetensors')
        f=tf.keras.models.load_model(ROOT/'models/bert_frozen.keras',compile=False).get_layer('pretrained_bert')
        t=tf.keras.models.load_model(ROOT/'models/bert_finetuned.keras',compile=False).get_layer('pretrained_bert')
        np.testing.assert_array_equal(f.word.get_weights()[0],raw['bert.embeddings.word_embeddings.weight'])
        np.testing.assert_array_equal(t.word.get_weights()[0],f.word.get_weights()[0])
        np.testing.assert_array_equal(t.blocks[0].q.get_weights()[0],f.blocks[0].q.get_weights()[0])
        self.assertGreater(float(np.abs(t.blocks[1].q.get_weights()[0]-f.blocks[1].q.get_weights()[0]).max()),1e-8)
        self.assertEqual(self.meta['pretrained_encoder_tensors'],37)
    def test_metrics(self):
        for split,file in [('test','test_metrics.csv'),('external','external_imdb_metrics.csv')]:
            pp=np.load(ROOT/'reports'/f'{self.winner}_{split}_probabilities.npz');p=pp['probabilities'];y=pp['y_true']
            np.testing.assert_allclose(p.sum(1),1,atol=1e-5);self.assertTrue(np.isfinite(p).all())
            q=p.argmax(1);s=pd.read_csv(ROOT/'reports'/file);row=s[s.model==self.winner].iloc[0]
            self.assertAlmostEqual(accuracy_score(y,q),row.accuracy,places=10);self.assertAlmostEqual(f1_score(y,q,average='macro'),row.macro_f1,places=10)
            np.testing.assert_array_equal(confusion_matrix(y,q),pd.read_csv(ROOT/'reports'/f'{self.winner}_{split}_confusion_matrix.csv',index_col=0).to_numpy())
    def test_full_replay(self):
        self.assertTrue(all(r['replay']=='PASS' for r in replay()['results']))
    def test_real_example(self):
        row=pd.read_csv(ROOT/'examples/actual_test_examples.csv',keep_default_na=False).iloc[0]
        q=classify(row.text);self.assertEqual(q['prediction'],row.predicted_sentiment)
        self.assertAlmostEqual(q['scores']['Positive'],row.probability_positive,places=4)
    def test_transformer_cli_override(self):
        frame=self.f.iloc[self.d['idx_test']];example=frame.iloc[0]
        q=classify(example.text,model_key='bert_finetuned');p=np.load(ROOT/'reports/bert_finetuned_test_probabilities.npz')['probabilities'][0]
        self.assertEqual(q['model'],'bert_finetuned');self.assertEqual(q['prediction'],LABELS[int(p.argmax())]);self.assertAlmostEqual(q['scores']['Positive'],float(p[1]),places=4)
    def test_outputs(self):
        self.assertEqual(len(list((ROOT/'reports/figures').glob('*.png'))),12)
        self.assertEqual(len(pd.read_csv(ROOT/'reports/selected_test_predictions.csv')),298)
        self.assertEqual(len(pd.read_csv(ROOT/'reports/selected_external_predictions.csv')),996)
if __name__=='__main__':unittest.main(verbosity=2)
