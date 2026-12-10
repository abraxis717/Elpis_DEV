#!/usr/bin/env python3
"""Deterministic RALPH regression checks; never runs historical installers or studies."""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, pathlib, re, subprocess, sys, tempfile
ROOT=pathlib.Path(__file__).resolve().parent
F=ROOT/'frozen/R20N0V'
COUNTS={'w':7,'x':14,'y':20,'z':25,'aa':20,'ab':9,'ac':10,'ad':10,'ae':11,'af':12,'ag':15,'ah':15,'ai':19,'aj':22,'ak':22,'al':19,'am':19,'an':19,'ao':18,'ap':13}
COMPANIONS={'ah','ai','ak','al','ao'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(root,name,expected_extra=()):
    seen=set()
    for line in (root/name).read_text().splitlines():
        digest, rel=line.split(None,1);rel=rel.strip(); pp=pathlib.PurePosixPath(rel)
        if not re.fullmatch('[a-f0-9]{64}',digest) or pp.is_absolute() or '..' in pp.parts or rel in seen:raise ValueError('bad manifest entry '+rel)
        p=root/rel
        if p.is_symlink() or not p.is_file() or sha(p)!=digest:raise ValueError('hash mismatch '+str(p.relative_to(ROOT)))
        seen.add(rel)
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    if actual != seen|{name}|set(expected_extra):raise ValueError('unexpected/missing phase files '+str(sorted(actual^(seen|{name}|set(expected_extra)))))
    return len(seen)
def pins():
    frozen=manifest(F,'SOURCE_SHA256.txt')
    if frozen!=281:raise ValueError('frozen member count')
    phase_counts={}
    for suffix in COUNTS:
        p=ROOT/'phases'/('r20n0'+suffix)
        extras=['src/protocol.json'] if suffix in COMPANIONS else []
        phase_counts[suffix]=manifest(p,'MANIFEST.sha256',extras)
        if extras and sha(p/extras[0])!=sha(p/'protocol.json'):raise ValueError('protocol companion mismatch '+suffix)
    return {'frozen':frozen,'phases':phase_counts}
def main():
    report={'phase':'RALPH_PUBLIC_REGRESSION','status':'HOLD','tests':{},'prospective_banks':'NOT_RUN','host_runtime':'NOT_RUN'};rc=1
    try:
        report['pins_before']=pins()
        paths=[F,*sorted((ROOT/'phases').glob('*/src'))]
        env={k:v for k,v in os.environ.items() if not k.startswith('ELPIS_')}
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONPATH=os.pathsep.join(map(str,paths)))
        with tempfile.TemporaryDirectory(prefix='ralph_regression_') as t:
            env.update(TMPDIR=t,XDG_CACHE_HOME=t,TORCH_HOME=t,TORCHINDUCTOR_CACHE_DIR=t)
            def check(item):
                name,directory,count,timeout=item
                p=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(directory),'-q'],cwd=F,env=env,capture_output=True,text=True,timeout=timeout)
                match=re.search(r'Ran (\d+) tests?',p.stderr)
                if p.returncode or not match or int(match[1])!=count or not re.search(r'^OK\s*$',p.stderr,re.M):raise RuntimeError(name+': '+(p.stdout+p.stderr)[-1800:])
                return name,count
            # Distinct fixed-fixture suites run in separate processes, with CPU threads capped.
            jobs=[(f'r20n0{s}',ROOT/'phases'/('r20n0'+s)/'tests',n,90) for s,n in COUNTS.items()]
            name,count=check(('r20n0v_frozen',F/'tests',945,180));report['tests'][name]=count;print(name,count,'PASS',flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                for name,count in pool.map(check,jobs):
                    report['tests'][name]=count;print(name,count,'PASS',flush=True)
        report['pins_after']=pins()
        if report['pins_before']!=report['pins_after']:raise ValueError('source mutation')
        report['total']=sum(report['tests'].values());report['status']='PASS_BOUNDED_REGRESSION';rc=0
    except Exception as e:report['error']=str(e)[:2000]
    finally:print('========== SEND BACK ==========\n'+json.dumps(report,sort_keys=True)+'\n========== END SEND BACK ==========')
    return rc
if __name__=='__main__':raise SystemExit(main())
