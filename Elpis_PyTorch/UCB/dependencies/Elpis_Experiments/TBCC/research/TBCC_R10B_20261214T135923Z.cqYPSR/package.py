import sys,hashlib,json,zipfile,io
from pathlib import Path
p=Path.cwd();s=json.loads(Path('spec.json').read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
hold=len(sys.argv)>1
r=json.loads(Path('receipt.json').read_text()) if not hold else dict(phase='TBCC_R10B',status='HOLD',failed_stage=sys.argv[2],exit_code=int(sys.argv[3]),performance_promotion=False,parent_mutation=False,weights_persisted=False,all_ten_holds_preserved=True,qualification_claimed=False)
r['workspace']=str(p);r['parent']=s['parent'];r['reference']=s['reference']
source=['spec.json','binding.h','binding.c','binding.exports','controls.inc','derive.py','verify.py','evaluate.py','adjudicate.py','package.py','run.sh','README.md','SHA256SUMS','binding_fixture.c','cognitive_exact.inc']
evidence=['package_input.log','verify.log','derive.log','model_pins.log','compiler.log','cpu.log','compile.log','binding_imports.log','binding_exports.log','fixture.log','fixture.err','ubsan.log','ubsan.err','tsan.log','tsan.err','actual.json','actual.err','adjudication.log']
objects=['libspine.so','libbinding.so','binding_fixture','binding_fixture.so','binding_ubsan','binding_tsan']
r['hashes']={n:sha(Path(n).read_bytes()) for n in source+evidence+objects if Path(n).is_file()}
if hold:
 r['bounded_excerpts']={n:Path(n).read_bytes()[-2000:].decode(errors='replace') for n in evidence if n.endswith(('.log','.err')) and Path(n).is_file() and Path(n).stat().st_size and n not in ('package_input.log','cpu.log','model_pins.log','binding_exports.log','binding_imports.log')}
Path('receipt.json').write_text(json.dumps(r,indent=2)+'\n')
files={n:Path(n).read_bytes() for n in source+evidence+['receipt.json'] if Path(n).is_file() and Path(n).stat().st_size<=2*1024**2}
assert sum(map(len,files.values()))<=8*1024**2
files['EVIDENCE_SHA256SUMS']=''.join(f'{sha(b)}  {n}\n' for n,b in sorted(files.items())).encode()
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for n,b in sorted(files.items()):z.writestr(n,b)
data=buf.getvalue()
with zipfile.ZipFile(io.BytesIO(data)) as z:
 assert z.testzip() is None and all(z.read(n)==b for n,b in files.items())
out=Path('/mnt/primesauce/Downloads')/f'ELPIS_{p.name}.{r["status"]}.review.zip'
with out.open('xb') as f:f.write(data)
r.update(review_zip=str(out),review_sha256=sha(data))
print('\n===== SEND BACK =====')
print('TBCC_R10B='+json.dumps(r,separators=(',',':')))
print('===== END SEND BACK =====')
