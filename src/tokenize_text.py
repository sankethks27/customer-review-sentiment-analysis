"""Deterministic uncased BERT-compatible WordPiece and train-only word vocabulary."""
from pathlib import Path
import re,unicodedata,json
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
MAX_LEN=64
def clean_text(s):
    # Preserve punctuation, contractions and negation; no stopword removal.
    return ' '.join(unicodedata.normalize('NFKC',s).split())
def is_cjk(c):
    cp=ord(c)
    return (0x4E00<=cp<=0x9FFF or 0x3400<=cp<=0x4DBF or 0x20000<=cp<=0x2A6DF or 0x2A700<=cp<=0x2B73F or 0x2B740<=cp<=0x2B81F or 0x2B820<=cp<=0x2CEAF or 0xF900<=cp<=0xFAFF or 0x2F800<=cp<=0x2FA1F)
def basic_tokens(s):
    # BERT uncased basic normalization, accent stripping and punctuation split.
    chars=[]
    for c in s:
        if ord(c) in (0,0xfffd):continue
        if c.isspace():chars.append(' ')
        elif unicodedata.category(c) in ('Cc','Cf'):continue
        elif is_cjk(c):chars.extend([' ',c,' '])
        else:chars.append(c)
    out=[]
    for token in ''.join(chars).strip().split():
        token=''.join(c for c in unicodedata.normalize('NFD',token.lower()) if unicodedata.category(c)!='Mn')
        word=''
        for c in token:
            cp=ord(c)
            punct=(33<=cp<=47 or 58<=cp<=64 or 91<=cp<=96 or 123<=cp<=126 or unicodedata.category(c).startswith('P'))
            if punct:
                if word:out.append(word);word=''
                out.append(c)
            else:word+=c
        if word:out.append(word)
    return out
class WordPiece:
    def __init__(self,vocab_path=ROOT/'models/pretrained_bert/vocab.txt'):
        self.tokens=Path(vocab_path).read_text(encoding='utf-8').splitlines()
        self.vocab={s:i for i,s in enumerate(self.tokens)}
        assert len(self.tokens)==30522 and [self.vocab[t] for t in ['[PAD]','[UNK]','[CLS]','[SEP]']]==[0,100,101,102]
    def tokenize(self,s):
        out=[]
        for word in basic_tokens(s):
            if len(word)>100:out.append('[UNK]');continue
            start=0;pieces=[]
            while start<len(word):
                end=len(word)
                cur=None
                while start<end:
                    piece=('##' if start else '')+word[start:end]
                    if piece in self.vocab:cur=piece;break
                    end-=1
                if cur is None:pieces=['[UNK]'];break
                pieces.append(cur);start=end
            out.extend(pieces)
        return out
    def encode(self,s,max_len=MAX_LEN):
        tokens=self.tokenize(clean_text(s))
        ids=[101]+[self.vocab[x] for x in tokens[:max_len-2]]+[102]
        return np.array(ids+[0]*(max_len-len(ids)),dtype=np.int32),len(tokens)+2
    def batch(self,texts,max_len=MAX_LEN):
        pairs=[self.encode(t,max_len) for t in texts]
        return np.stack([v[0] for v in pairs]),np.array([v[1] for v in pairs])
def word_tokens(s):
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]",clean_text(s).casefold(),flags=re.UNICODE)
def fit_word_vocab(texts,max_words=8000):
    c=Counter(t for s in texts for t in word_tokens(s))
    ordered=sorted(c,key=lambda t:(-c[t],t))[:max_words-2]
    return {'[PAD]':0,'[UNK]':1,**{t:i+2 for i,t in enumerate(ordered)}}
def encode_word(texts,vocab,max_len=MAX_LEN):
    a=np.zeros((len(texts),max_len),np.int32)
    for i,s in enumerate(texts):
        tokens=word_tokens(s)[:max_len];a[i,:len(tokens)]=[vocab.get(t,1) for t in tokens]
    return a
