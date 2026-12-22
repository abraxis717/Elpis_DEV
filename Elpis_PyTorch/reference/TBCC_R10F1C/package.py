"""Independent R10F1C disposition and compact bounded receipt; no torch imports."""
import json,hashlib,sys,zipfile,os
from pathlib import Path
PASS='PASS_RESIDUAL_CONSISTENCY_RECURRENCE_SAMPLE'
MAX_FILE=4*1024**2
MAX_FILES=230
MAX_TOTAL=24*1024**2
w=Path.cwd()
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(n):
    p=w/n;need(p.is_file() and not p.is_symlink() and p.stat().st_size<=MAX_FILE,'bounded evidence '+n);return json.loads(p.read_text())
def qualify(report):
    from adjudicate_f1c import summarize
    need(report['status']=='CONSISTENCY_TRANSPORT_COMPLETE' and report['model_digest_before']==report['model_digest_after']=='f2427bbec1179469910c93bbc9ebd3f6a71987bbdfcb741807c64b5a4ca47908' and report['model_parameters']==163041792 and 'Blackwell' in report['gpu'] and report['model_loads']==1,'actual frozen checkpoint')
    need(report['optimizer_steps']==0 and report['new_trainable_parameters']==0 and report['fitted_transport_map'] and report['semantic_projection_frozen'] and report['controlled_semantic_masks'] and report['actual_legacy_admissions']==72 and not any(report[k] for k in ('weights_persisted','latent_state_persisted','actual_chronos_run','native_frame_replay')),'runtime scope')
    prior=json.loads((Path(read('r10f1b_pins.json')['workspace'])/'actual.json').read_text())['rows'];m=summarize(report['rows'],prior);need(report['summary']==m and report['volatile_fitted_factor_bytes']==m['fit_factor_bytes'] and m['prior_exact'],'independent summary disagreement');return m
def main():
    stage=sys.argv[1];rc=int(sys.argv[2]);errors=[];report={};mechanics=False;summary={}
    try:
        if rc==0:
            need(stage=='complete','incomplete runner');names=('preflight.json','postflight.json')+tuple(f'r10{p}_{s}.json' for p in ('c1','c2','c3','c4a','c4a1','c4a2','c4b0','c4b1','d0','d1','d2','e0','e1','e2','e3a','e3b','f0','f0a','f0b','f1','f1a','f1b') for s in ('pre','post'));need(all(read(n)['status']=='PASS' for n in names),'authority gates')
            for line in (w/'SHA256SUMS').read_text().splitlines():
                h,n=line.split(maxsplit=1);need(Path(n).name==n and sha(w/n)==h,'post-run package pin '+n)
            report=read('actual.json');summary=qualify(report);mechanics=True
    except Exception as e:rc=1;errors.append(type(e).__name__+': '+str(e)[:2000])
    if rc:
        for p in sorted(w.glob('*.err'))[:32]:
            if p.is_file() and p.stat().st_size:
                with p.open('rb') as h:h.seek(max(0,p.stat().st_size-2000));errors.append(p.name+': '+h.read(2000).decode(errors='replace'))
    progress=[]
    try:
        p=w/'progress.jsonl'
        if p.exists():
            need(p.stat().st_size<=65536,'progress cap');progress=[json.loads(line) for line in p.read_text().splitlines()];need(len(progress)<=12,'progress count')
    except Exception as e:rc=1;mechanics=False;errors.append('progress: '+str(e))
    status=(PASS if summary['science_pass'] else 'HOLD_RESIDUAL_CONSISTENCY_RECURRENCE_SAMPLE') if mechanics else 'HOLD_MECHANICS'
    if mechanics and not summary['science_pass']:rc=2
    scope=read('historical_scope.json');panel={k:v for k,v in report.items() if k!='rows'};panel['summary']=summary
    r=dict(**scope,phase='TBCC_R10F1C',status=status,stage=stage,rc=rc,errors=errors,mechanics_pass=mechanics,workspace=str(w),parent=read('r10f1b_pins.json')['workspace'],panel=panel,progress=progress,residual_consistency_recurrence_sample_qualified=mechanics and summary['science_pass'],compile_attempts=0,verification_scope='Exact F1B quadratic map; matched quadratic/radial/full residual-consistency six-epoch tests on fresh synthetic groups and continuous mixtures. Source prompt and unconditioned reference required; one bounded correction, no carrier anchor. Full predeclared candidate. No general semantic, continuous retention, native producer or performance promotion.')
    paths=[p for p in sorted(w.iterdir()) if p.is_file() and p.name!='receipt.json' and not p.is_symlink()];need(len(paths)<=MAX_FILES,'receipt file count cap');need(all(p.stat().st_size<=MAX_FILE for p in paths),'receipt individual evidence cap');need(sum(p.stat().st_size for p in paths)<=MAX_TOTAL,'receipt aggregate cap')
    r['hashes']={p.name:sha(p) for p in paths};(w/'receipt.json').write_text(json.dumps(r,sort_keys=True)+'\n')
    z=Path('/mnt/primesauce/Downloads')/f'ELPIS_{w.name}.{status}.review.zip'
    try:
        if not os.path.ismount('/mnt/primesauce'):raise RuntimeError('Primesauce mount unavailable')
        with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as out:
            for n in sorted(r['hashes']):out.write(w/n,n)
            out.write(w/'receipt.json','receipt.json')
        r['review_zip']=str(z);r['review_sha256']=sha(z)
    except Exception as e:r['review_packaging_error']=str(e)
    r['hashes']['receipt.json']=sha(w/'receipt.json');print('===== SEND BACK =====');print('TBCC_R10F1C='+json.dumps(r,sort_keys=True));print('===== END SEND BACK =====');return rc
if __name__=='__main__':
    sys.path.insert(0,str(w));sys.exit(main())
