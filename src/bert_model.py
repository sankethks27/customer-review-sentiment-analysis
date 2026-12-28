"""Compact BERT encoder in Keras, using original Google pretrained safetensors."""
import json,struct,hashlib
from pathlib import Path
import numpy as np
import tensorflow as tf
L=tf.keras.layers
register=tf.keras.utils.register_keras_serializable
@register(package='PortfolioSentiment')
class BertBlock(L.Layer):
    def __init__(self,hidden=128,heads=2,intermediate=512,dropout=.1,epsilon=1e-12,**kwargs):
        super().__init__(**kwargs);self.hidden=hidden;self.heads=heads;self.intermediate=intermediate;self.rate=dropout;self.epsilon=epsilon
        self.q=L.Dense(hidden,name='query');self.k=L.Dense(hidden,name='key');self.v=L.Dense(hidden,name='value')
        self.attn_out=L.Dense(hidden,name='attention_output');self.attn_drop=L.Dropout(dropout);self.res_drop=L.Dropout(dropout)
        self.attn_norm=L.LayerNormalization(epsilon=epsilon,name='attention_norm')
        self.mid=L.Dense(intermediate,name='intermediate');self.ff_out=L.Dense(hidden,name='ff_output')
        self.ff_drop=L.Dropout(dropout);self.ff_norm=L.LayerNormalization(epsilon=epsilon,name='output_norm')
    def build(self,input_shape):
        xshape=input_shape[0]
        for layer in (self.q,self.k,self.v,self.attn_out,self.mid,self.attn_norm,self.ff_norm):layer.build(xshape)
        self.ff_out.build(tuple(xshape[:-1])+(self.intermediate,))
        super().build(input_shape)
    def call(self,inputs,training=None):
        x,mask=inputs;training=training if self.trainable else False
        batch=tf.shape(x)[0];seq=tf.shape(x)[1];hd=self.hidden//self.heads
        def heads(t):return tf.transpose(tf.reshape(t,[batch,seq,self.heads,hd]),[0,2,1,3])
        q,k,v=heads(self.q(x)),heads(self.k(x)),heads(self.v(x))
        logits=tf.matmul(q,k,transpose_b=True)*tf.math.rsqrt(tf.cast(hd,x.dtype))
        logits=logits+(1-tf.cast(mask[:,None,None,:],x.dtype))*tf.cast(-10000.,x.dtype)
        probs=self.attn_drop(tf.nn.softmax(logits,axis=-1),training=training)
        attn=tf.reshape(tf.transpose(tf.matmul(probs,v),[0,2,1,3]),[batch,seq,self.hidden])
        x=self.attn_norm(x+self.res_drop(self.attn_out(attn),training=training))
        ff=self.ff_out(tf.nn.gelu(self.mid(x),approximate=False))
        return self.ff_norm(x+self.ff_drop(ff,training=training))
    def get_config(self):
        return {**super().get_config(),'hidden':self.hidden,'heads':self.heads,'intermediate':self.intermediate,'dropout':self.rate,'epsilon':self.epsilon}
@register(package='PortfolioSentiment')
class BertEncoder(L.Layer):
    def __init__(self,vocab_size=30522,hidden=128,heads=2,intermediate=512,num_layers=2,max_positions=512,dropout=.1,epsilon=1e-12,**kwargs):
        super().__init__(**kwargs)
        self.params={'vocab_size':vocab_size,'hidden':hidden,'heads':heads,'intermediate':intermediate,'num_layers':num_layers,'max_positions':max_positions,'dropout':dropout,'epsilon':epsilon}
        self.word=L.Embedding(vocab_size,hidden,name='word_embeddings');self.position=L.Embedding(max_positions,hidden,name='position_embeddings')
        self.segment=L.Embedding(2,hidden,name='segment_embeddings');self.norm=L.LayerNormalization(epsilon=epsilon,name='embedding_norm');self.drop=L.Dropout(dropout)
        self.blocks=[BertBlock(hidden,heads,intermediate,dropout,epsilon,name=f'transformer_{i}') for i in range(num_layers)]
    def build(self,input_shape):
        for layer in (self.word,self.position,self.segment):layer.build(input_shape)
        output_shape=tuple(input_shape)+(self.params['hidden'],);self.norm.build(output_shape)
        for b in self.blocks:b.build([output_shape,input_shape])
        super().build(input_shape)
    def call(self,ids,training=None):
        training=training if self.trainable else False
        pos=tf.range(tf.shape(ids)[1])[None,:];seg=tf.zeros_like(ids)
        x=self.drop(self.norm(self.word(ids)+self.position(pos)+self.segment(seg)),training=training)
        mask=tf.not_equal(ids,0)
        for b in self.blocks:x=b([x,mask],training=training)
        return x
    def get_config(self):return {**super().get_config(),**self.params}
@register(package='PortfolioSentiment')
class MaskedMean(L.Layer):
    def call(self,inputs):
        x,ids=inputs;mask=tf.cast(tf.not_equal(ids,0),x.dtype)[:,:,None]
        return tf.reduce_sum(x*mask,axis=1)/tf.maximum(tf.reduce_sum(mask,axis=1),1)
@register(package='PortfolioSentiment')
class ZeroPadding(L.Layer):
    def call(self,inputs):
        x,ids=inputs;return x*tf.cast(tf.not_equal(ids,0),x.dtype)[:,:,None]
@register(package='PortfolioSentiment')
class MaskedMax(L.Layer):
    def call(self,inputs):
        x,ids=inputs;mask=tf.not_equal(ids,0)[:,:,None]
        pooled=tf.reduce_max(tf.where(mask,x,tf.cast(-1e4,x.dtype)),axis=1)
        return tf.where(tf.reduce_any(mask,axis=1),pooled,tf.zeros_like(pooled))
def safe_tensors(path):
    """Read numeric tensors safely (no executable pickle). Official file is float32."""
    data=Path(path).read_bytes();n=struct.unpack('<Q',data[:8])[0];assert 0<n<5_000_000
    h=json.loads(data[8:8+n]);body=memoryview(data)[8+n:];result={}
    for k,e in h.items():
        if k=='__metadata__':continue
        a,b=e['data_offsets'];assert e['dtype']=='F32' and 0<=a<=b<=len(body)
        assert b-a==4*int(np.prod(e['shape']))
        result[k]=np.frombuffer(body[a:b],dtype='<f4').reshape(e['shape']).copy()
    return result
def initialize(encoder,pretrained_dir):
    """Load every contextual-encoder parameter, transposing PyTorch dense kernels."""
    p=Path(pretrained_dir);source=p/'model.safetensors';weights=safe_tensors(source);used=[]
    def set_layer(layer,keys,transposed=()):
        vals=[weights[k].T if i in transposed else weights[k] for i,k in enumerate(keys)]
        layer.set_weights(vals)
        for k,target,value in zip(keys,layer.get_weights(),vals):
            np.testing.assert_array_equal(target,value);used.append(k)
    set_layer(encoder.word,['bert.embeddings.word_embeddings.weight'])
    set_layer(encoder.position,['bert.embeddings.position_embeddings.weight'])
    set_layer(encoder.segment,['bert.embeddings.token_type_embeddings.weight'])
    set_layer(encoder.norm,['bert.embeddings.LayerNorm.weight','bert.embeddings.LayerNorm.bias'])
    def dense(layer,prefix):set_layer(layer,[prefix+'.weight',prefix+'.bias'],(0,))
    def norm(layer,prefix):set_layer(layer,[prefix+'.weight',prefix+'.bias'])
    for i,b in enumerate(encoder.blocks):
        prefix=f'bert.encoder.layer.{i}.'
        for layer,key in [(b.q,'attention.self.query'),(b.k,'attention.self.key'),(b.v,'attention.self.value'),(b.attn_out,'attention.output.dense'),(b.mid,'intermediate.dense'),(b.ff_out,'output.dense')]:
            dense(layer,prefix+key)
        norm(b.attn_norm,prefix+'attention.output.LayerNorm');norm(b.ff_norm,prefix+'output.LayerNorm')
    expected={k for k in weights if k.startswith('bert.embeddings.') or k.startswith('bert.encoder.')}
    assert set(used)==expected and len(used)==37
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    listing=json.loads((p/'upstream_file_listing.json').read_text())
    entry=next(v for v in listing if v['path']=='model.safetensors')
    assert entry['size']==source.stat().st_size and entry['lfs']['oid']==digest
    audit={'source':'https://huggingface.co/google/bert_uncased_L-2_H-128_A-2','license':'Apache-2.0','sha256':digest,
           'upstream_lfs_sha256':entry['lfs']['oid'],'verified_encoder_tensors':len(used),'encoder_tensor_names':sorted(used),
           'intentionally_unused_pretraining_tensors':sorted(set(weights)-set(used)),
           'pooling':'masked mean of contextual output (not the original pooler/MLM/NSP heads)'}
    (p/'initialization_audit.json').write_text(json.dumps(audit,indent=2));print('Verified',len(used),'pretrained encoder tensors and official LFS SHA256',flush=True)
    return audit
