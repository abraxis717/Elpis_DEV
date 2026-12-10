#!/usr/bin/env python3
"""R20N0AP. Strict pinned source admission and read-only bounded native-parent inventory."""
from __future__ import annotations
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile
from datetime import datetime,timezone
from pathlib import Path

PHASE='R20N0AP'
ROOT=Path('/mnt/primesauce/RALPH/research/R20N0')
INSTALL=ROOT/'phases'/PHASE
BUNDLE=Path(__file__).resolve().parent
FILES=('install_and_run.py','protocol.json','src/n0ap_native_seam_survey.py','tests/test_n0ap.py')
PARENTS={'frozen/R20N0V/SOURCE_SHA256.txt': ('73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc', 281),
 'phases/R20N0W/MANIFEST.sha256': ('4b9af13c85d3f8becd7f4c409edf21556615370ff386b56b305199ba05565559', 4),
 'phases/R20N0X/MANIFEST.sha256': ('ee5f478b174d1db5ba7b5a8156cb5d285d42f5554967c85cbc283936613945c7', 5),
 'phases/R20N0Y/MANIFEST.sha256': ('31978fc96284b994ade0586231b728bcf9470e1b9924e166d685be8e686a1278', 4),
 'phases/R20N0Z/MANIFEST.sha256': ('6a2edfdfd93c55d473a48e60a6974e59432df42cc7062887d677731134c6cf20', 5),
 'phases/R20N0AA/MANIFEST.sha256': ('a5f8b549a9d5784126b78db03264cd698268c77d2edbb1d3fa9f906ca8e37c5a', 5),
 'phases/R20N0AB/MANIFEST.sha256': ('ce2a70f87eb6c3c5cb86cd9c364d537dfcca05c530357d6e16abbc2a832bc8d5', 4),
 'phases/R20N0AC/MANIFEST.sha256': ('85cf116086282248210b95c566e79b225549f9cf50a257a541f04dbb666e5370', 4),
 'phases/R20N0AD/MANIFEST.sha256': ('0af18f7e5059877df2b43d1bfd667f5f2146a097a69c2c6d1abdcfc461eb0bd2', 4),
 'phases/R20N0AE/MANIFEST.sha256': ('0bc3c264903b8f5dc65607231eecaa786d8d12ca5f58c4ad54b2539906d8fe82', 4),
 'phases/R20N0AF/MANIFEST.sha256': ('62dbc3bb27b60d8781ecd9887260cfd42d30fa030952e1121f03c1bb3286cbfd', 4),
 'phases/R20N0AG/MANIFEST.sha256': ('cc47bdd76cbef3578cf9483f89e1923be57dac027e7bbdef50e8e7232a9b2d0e', 4),
 'phases/R20N0AH/MANIFEST.sha256': ('4eeca14b107dc8cc1a307ee5868b415bdade8e4d61ac6a472460f0a966ad7347', 4),
 'phases/R20N0AI/MANIFEST.sha256': ('c185d87d4bee8c1a9662b31174c3aa35584887f4bef4793b50308c2b91cb5343', 4),
 'phases/R20N0AJ/MANIFEST.sha256': ('b317fb677dd97d2d1b50baa0a3e3608f43d6d264366670ec426d9365107f106e', 4),
 'phases/R20N0AK/MANIFEST.sha256': ('cb1ea000ce985f1a78f3d7eb28e5f10c6cd1c1b0bf44d30ef95036242d26f2c1', 4),
 'phases/R20N0AL/MANIFEST.sha256': ('709967eafc8c96475bab0d59f3448ba9fefc06a85cdde9e4a2e85cfa922f7084', 4),
 'phases/R20N0AM/MANIFEST.sha256': ('203f34e755719e82772e649f5054b8c0d114cf08b614436ce200ad548396efdd', 4),
 'phases/R20N0AN/MANIFEST.sha256': ('f026513511ab1c1576c6a630f56de1ee78b740185fa49fb59a6dc36af1795405', 4),
 'phases/R20N0AO/MANIFEST.sha256': ('e77cf577865418ad754d85304d6feecf7bf8bd959cc522749aff6e632f420962', 4)}
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(131072),b''):h.update(block)
    return h.hexdigest()

def regular(path,base):
    rel=path.relative_to(base);cur=base
    for part in rel.parts:
        cur=cur/part
        if cur.is_symlink():raise RuntimeError('source symlink forbidden: '+str(cur))
    if not path.is_file():raise RuntimeError('missing source: '+str(path))

def manifest(path,expected=None,count=None):
    regular(path,ROOT if path.is_relative_to(ROOT) else path.parent)
    if expected and sha(path)!=expected:raise RuntimeError('frozen manifest SHA mismatch: '+str(path))
    rec={}
    for line in path.read_text('utf-8').splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'([0-9a-f]{64})  (.+)',line)
        if m is None:raise RuntimeError('malformed manifest: '+str(path))
        h,rel=m.groups();p=Path(rel)
        if p.is_absolute() or not p.parts or any(x in ('','.','..') for x in p.parts) or '\\' in rel or rel in rec:
            raise RuntimeError('unsafe manifest member: '+rel)
        rec[rel]=h
        if len(rec)>400:raise RuntimeError('unbounded manifest size')
    if count is not None and len(rec)!=count:raise RuntimeError('manifest count mismatch: '+str(path))
    for rel,h in rec.items():
        member=path.parent/rel
        regular(member,ROOT if member.is_relative_to(ROOT) else path.parent)
        if sha(member)!=h:raise RuntimeError('frozen source integrity drift: '+str(member))
    return rec

def parents():
    print('[1/5] Verify R20N0V through R20N0AO frozen ancestry',flush=True)
    count=0
    for rel,(hash_,num) in PARENTS.items():
        manifest(ROOT/rel,hash_,num);count+=1
    print('SOURCE_PINS=PASS VERIFIED_MANIFESTS='+str(count),flush=True)

def bundle():
    print('[2/5] Verify exact R20N0AP source manifest',flush=True)
    rec=manifest(BUNDLE/'MANIFEST.sha256',count=4)
    if set(rec)!=set(FILES):raise RuntimeError('unexpected phase source member set')
    return rec

def install(rec):
    print('[3/5] Install or verify immutable source under canonical RALPH root',flush=True)
    if INSTALL.exists() or INSTALL.is_symlink():
        if INSTALL.is_symlink() or not INSTALL.is_dir():raise RuntimeError('phase collision')
        old=manifest(INSTALL/'MANIFEST.sha256',count=4)
        if old!=rec or sha(INSTALL/'MANIFEST.sha256')!=sha(BUNDLE/'MANIFEST.sha256'):
            raise RuntimeError('existing installed phase differs: refuse overwrite')
        print('PERSISTENT_INSTALLATION=VERIFIED_EXISTING',flush=True);return
    INSTALL.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(dir=str(INSTALL.parent),prefix='.R20N0AP.stage.'))
    try:
        for rel in (*FILES,'MANIFEST.sha256'):
            t=stage/rel;t.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BUNDLE/rel,t);t.chmod(0o444)
        if manifest(stage/'MANIFEST.sha256',count=4)!=rec:raise RuntimeError('staging parity failure')
        for t in sorted(stage.rglob('*'),key=lambda x:len(x.parts),reverse=True):
            if t.is_dir():t.chmod(0o555)
        stage.chmod(0o555)
        if INSTALL.exists() or INSTALL.is_symlink():raise RuntimeError('concurrent phase collision')
        stage.rename(INSTALL)
    finally:
        if stage.exists():
            stage.chmod(0o755)
            for t in stage.rglob('*'):
                if t.is_dir():t.chmod(0o755)
            shutil.rmtree(stage)
    manifest(INSTALL/'MANIFEST.sha256',count=4)
    print('PERSISTENT_INSTALLATION=VERIFIED_NEW',flush=True)

def execute(args,cwd,env,timeout):
    cmd=['/usr/bin/timeout','--signal=TERM',str(timeout),*args]
    p=subprocess.run(cmd,cwd=cwd,env=env,timeout=timeout+10,check=False,text=True,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(p.stdout, end='' if p.stdout.endswith('\n') else '\n', flush=True)
    if p.returncode!=0:raise RuntimeError('child failed with exit '+str(p.returncode))
    return p.stdout

def export_report(src):
    print('[5/5] Export temporary report ZIP to Downloads mailbox',flush=True)
    mailbox=Path('/mnt/primesauce/Downloads')
    if not mailbox.is_dir() or mailbox.is_symlink():raise RuntimeError('temporary mailbox directory not available')
    data=src.read_bytes()
    if len(data)>300000:raise RuntimeError('report exceeds 300 KB cap')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    d=hashlib.sha256(data).hexdigest()
    target=mailbox/('RALPH_R20N0AP_NATIVE_SEAM_SURVEY_'+stamp+'_'+d[:10]+'.zip')
    # Exclusive creation; no overwrite of mailbox artifacts.
    fd=os.open(target,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    try:
        with os.fdopen(fd,'wb') as handle:
            with zipfile.ZipFile(handle,'w',compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr('native_seam_survey.json',data)
                z.writestr('SHA256.txt',d+'  native_seam_survey.json\n')
                z.writestr('README.txt',
                 'R20N0AP read-only source candidate survey. Not proof of native R20L authority.\n'
                 'Review paths and request exact source+manifest before native integration.\n')
            handle.flush()
    except BaseException:
        try:target.unlink()
        except OSError:pass
        raise
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None or z.read('native_seam_survey.json')!=data:
            raise RuntimeError('temporary report ZIP integrity failed')
    print('REPORT_ZIP='+str(target),flush=True)
    print('REPORT_ZIP_SHA256='+sha(target),flush=True)
    print('REPORT_CONTENT_SHA256='+d,flush=True)
    return target

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'mechanics'
    if mode not in ('verify','mechanics'):raise SystemExit('Usage: install_and_run.py [verify|mechanics]')
    runtime=None;installed=False;verified=False;tests=False;survey=False;clean=True;blocker='';status=1;reported=None
    try:
        parents();rec=bundle();verified=True
        if mode=='verify':
            print('READ_ONLY_SOURCE_VERIFICATION_NO_INSTALL_NO_SURVEY',flush=True)
            status=0
        else:
            install(rec);installed=True
            if not Path('/dev/shm').is_dir():raise RuntimeError('volatile /dev/shm unavailable')
            runtime=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='ralph_ap_'))
            for origin,dest in [('install_and_run.py','install_and_run.py'),('src/n0ap_native_seam_survey.py','n0ap_native_seam_survey.py'),('tests/test_n0ap.py','test_n0ap.py')]:
                shutil.copyfile(INSTALL/origin,runtime/dest)
                (runtime/dest).chmod(0o644)
            env=os.environ.copy()
            env.update({'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1',
                'PYTHONNOUSERSITE':'1','PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1',
                'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'',
                'TMPDIR':str(runtime),'XDG_CACHE_HOME':str(runtime),'HOME':str(runtime)})
            print('[4/5] Run nonprospective bounded scanner tests',flush=True)
            out=execute([sys.executable,'-m','unittest','discover','-s',str(runtime),'-p','test_n0ap.py','-v'],str(runtime),env,45)
            if 'Ran 13 tests' not in out or '\nOK' not in out:raise RuntimeError('unexpected unittest collection result')
            tests=True
            report=runtime/'native_seam_survey.json'
            print('[4/5] Run bounded read-only native source census',flush=True)
            execute([sys.executable,'n0ap_native_seam_survey.py','--output',str(report)],str(runtime),env,180)
            result=json.loads(report.read_text())
            if result['authority_disposition']!='UNVERIFIED_CANDIDATE_PATHS_NOT_AN_AUTHENTIC_R20L_PARENT':
                raise RuntimeError('unexpected survey authority disposition')
            if len(result['candidates'])>48:raise RuntimeError('unbounded candidates')
            survey=True
            parents();manifest(INSTALL/'MANIFEST.sha256',count=4)
            reported=export_report(report)
            status=0
    except BaseException as e:
        blocker=type(e).__name__+': '+str(e)
        print('ERROR='+blocker,flush=True);traceback.print_exc()
    finally:
        if runtime is not None:
            try:shutil.rmtree(runtime);clean=not runtime.exists()
            except BaseException as e:
                clean=False;print('CLEANUP_ERROR='+repr(e),flush=True)
        print('=== SEND BACK ===',flush=True)
        print('PHASE=R20N0AP_NATIVE_R20L_PARENT_PROVENANCE_CENSUS_R0',flush=True)
        print('MECHANICAL_STATUS='+('PASS' if tests and survey else 'NOT_RUN_OR_FAILED'),flush=True)
        print('TESTS='+('13/13_PASS' if tests else 'NOT_RUN_OR_FAILED'),flush=True)
        print('PARENT_PINS='+('PASS' if verified else 'FAIL'),flush=True)
        print('SCIENTIFIC_DISPOSITION=C2C_BOUNDED_HANDOFF_NO_NEW_QUALIFICATION',flush=True)
        print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
        print('NATIVE_PARENT_AUTHENTICATED=FALSE_SOURCE_REVIEW_REQUIRED',flush=True)
        print('TRAINING_STATUS=NO_TRAINING_NEW_PARAMETERS_0',flush=True)
        print('PROSPECTIVE_BANK_STATUS=NOT_OPENED',flush=True)
        print('PERSISTENT_SOURCE='+str(INSTALL),flush=True)
        print('PERSISTENT_SOURCE_SHA256='+(sha(INSTALL/'MANIFEST.sha256') if installed and (INSTALL/'MANIFEST.sha256').is_file() else 'NOT_INSTALLED'),flush=True)
        print('REPORT_ZIP='+(str(reported) if reported else 'NONE'),flush=True)
        print('RUNTIME_CLEANUP='+('PASS' if clean else 'FAIL'),flush=True)
        print('INFERENCE_NVME_WRITES=NONE_NO_INFERENCE_EXECUTED',flush=True)
        print('REPORT_ONLY_DOWNLOADS=YES',flush=True)
        if blocker:print('BLOCKER='+blocker,flush=True)
        if not clean:status=1
        print('EXIT_STATUS='+str(status),flush=True)
    return status

if __name__=='__main__':sys.exit(main())
