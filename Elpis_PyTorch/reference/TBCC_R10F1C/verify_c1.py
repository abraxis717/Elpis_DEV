import json,sys,hashlib,os,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=json.loads((HERE/'r10c1_pins.json').read_text());root=Path(p['workspace'])
def need(ok,m):
    if not ok:raise RuntimeError(m)
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
need(len(p['hashes'])==26,'R10C1 pin count')
for n,h in sorted(p['hashes'].items()):need(sha(root/n)==h,'R10C1 pin mismatch '+n)
r=json.loads((root/'receipt.json').read_text());need(r['status']==p['status'] and len(r['gates'])==12 and all(r['gates'].values()),'R10C1 status');need(r['runtime_transport_qualified'] and r['all_ten_holds_preserved'] and not r['sophontic_coupling_qualified'] and not r['performance_promotion'],'R10C1 exclusions')
if sys.argv[1]=='pre':
    # Existing GPT2 tokenizer inputs, as used in P2C3E; tiktoken verifies expected content hashes.
    src=Path('/mnt/primesauce/models/Sophontic_AI/DEV/SOPHONTIC_P0C_20261213T161428Z.r50x47k7/cache/tiktoken');dst=Path(os.environ['TIKTOKEN_CACHE_DIR']);dst.mkdir(parents=True,exist_ok=True)
    for url in ('https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe','https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json'):
        name=hashlib.sha1(url.encode()).hexdigest();f=src/name;need(f.is_file() and 0<f.stat().st_size<=5*1024**2,'tokenizer cache missing '+str(f));shutil.copyfile(f,dst/name)
print(json.dumps(dict(stage=sys.argv[1],status='PASS',r10c1_pins=len(p['hashes']),receipt_sha256=p['hashes']['receipt.json'])))
