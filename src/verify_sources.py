"""Verify raw archive integrity and the exact upstream Google pretrained files."""
import zipfile,json,hashlib
from tokenize_text import ROOT
def verify(root=ROOT):
    source=root/'data/original/Sentiment_Labelled_Sentences_Original.zip'
    audit=json.loads((root/'data/processed/data_audit.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==audit['archive_sha256']
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        for a in audit['original_members']:
            b=z.read(a['member']);assert hashlib.sha256(b).hexdigest()==a['sha256'] and len(b)==a['bytes']
    p=root/'models/pretrained_bert';files=json.loads((p/'upstream_file_listing.json').read_text());n=0
    for name in ['model.safetensors','vocab.txt','config.json','README.md']:
        a=next(v for v in files if v['path']==name);b=(p/name).read_bytes();assert len(b)==a['size']
        if 'lfs' in a:assert hashlib.sha256(b).hexdigest()==a['lfs']['oid']
        else:assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==a['oid']
        n+=1
    return {'original_archive_crc':'PASS','review_file_sha256_verified':3,'official_pretrained_files_verified':n}
if __name__=='__main__':print(verify())
