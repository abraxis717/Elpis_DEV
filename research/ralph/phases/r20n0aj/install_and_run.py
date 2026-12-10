#!/usr/bin/env python3
"""R20N0AJ: fail-closed immutable source installation + volatile mechanics only.

No evaluation registry, no prospective bank, no training, no native integration.
"""
from __future__ import annotations
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import argparse
from pathlib import Path

PHASE='R20N0AJ'
ROOT=Path('/mnt/primesauce/RALPH/research/R20N0')
INSTALL=ROOT/'phases'/PHASE
BUNDLE=Path(__file__).resolve().parent
FILES=('install_and_run.py','protocol.json','src/n0aj_calibration_anchor_reference.py','tests/test_n0aj.py')
PARENTS={
  'frozen/R20N0V/SOURCE_SHA256.txt':('73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc',281),
  'phases/R20N0W/MANIFEST.sha256':('4b9af13c85d3f8becd7f4c409edf21556615370ff386b56b305199ba05565559',4),
  'phases/R20N0X/MANIFEST.sha256':('ee5f478b174d1db5ba7b5a8156cb5d285d42f5554967c85cbc283936613945c7',5),
  'phases/R20N0Y/MANIFEST.sha256':('31978fc96284b994ade0586231b728bcf9470e1b9924e166d685be8e686a1278',4),
  'phases/R20N0Z/MANIFEST.sha256':('6a2edfdfd93c55d473a48e60a6974e59432df42cc7062887d677731134c6cf20',5),
  'phases/R20N0AA/MANIFEST.sha256':('a5f8b549a9d5784126b78db03264cd698268c77d2edbb1d3fa9f906ca8e37c5a',5),
  'phases/R20N0AB/MANIFEST.sha256':('ce2a70f87eb6c3c5cb86cd9c364d537dfcca05c530357d6e16abbc2a832bc8d5',4),
  'phases/R20N0AC/MANIFEST.sha256':('85cf116086282248210b95c566e79b225549f9cf50a257a541f04dbb666e5370',4),
  'phases/R20N0AD/MANIFEST.sha256':('0af18f7e5059877df2b43d1bfd667f5f2146a097a69c2c6d1abdcfc461eb0bd2',4),
  'phases/R20N0AE/MANIFEST.sha256':('0bc3c264903b8f5dc65607231eecaa786d8d12ca5f58c4ad54b2539906d8fe82',4),
  'phases/R20N0AF/MANIFEST.sha256':('62dbc3bb27b60d8781ecd9887260cfd42d30fa030952e1121f03c1bb3286cbfd',4),
  'phases/R20N0AG/MANIFEST.sha256':('cc47bdd76cbef3578cf9483f89e1923be57dac027e7bbdef50e8e7232a9b2d0e',4),
  'phases/R20N0AH/MANIFEST.sha256':('4eeca14b107dc8cc1a307ee5868b415bdade8e4d61ac6a472460f0a966ad7347',4),
  'phases/R20N0AI/MANIFEST.sha256':('c185d87d4bee8c1a9662b31174c3aa35584887f4bef4793b50308c2b91cb5343',4),
}
REQUIRED={'phases/R20N0AG/src/n0ag_latent_partition_reference.py':'n0ag_latent_partition_reference.py'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(262144),b''):h.update(block)
    return h.hexdigest()

def regular(path,base):
    relative=path.relative_to(base)
    cur=base
    for part in relative.parts:
        cur=cur/part
        if cur.is_symlink():raise RuntimeError('source contains symlink: '+str(cur))
    if not path.is_file():raise RuntimeError('missing source file: '+str(path))

def manifest(path,expected=None,count=None):
    base=ROOT if path.is_relative_to(ROOT) else path.parent
    regular(path,base)
    if expected and sha(path)!=expected:raise RuntimeError('parent manifest SHA mismatch: '+str(path))
    records={}
    for line in path.read_text('utf8').splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'([0-9a-f]{64})  (.+)',line)
        if not m:raise RuntimeError('invalid manifest syntax: '+str(path))
        digest,rel=m.groups();relative=Path(rel)
        if relative.is_absolute() or not relative.parts or any(s in ('.','..','') for s in relative.parts) or '\\' in rel or rel in records:
            raise RuntimeError('unsafe or duplicated manifest member: '+rel)
        records[rel]=digest
        if len(records)>400:raise RuntimeError('manifest oversized')
    if count is not None and len(records)!=count:raise RuntimeError('unexpected manifest member count: '+str(path))
    for rel,digest in records.items():
        file=path.parent/rel
        regular(file,ROOT if file.is_relative_to(ROOT) else path.parent)
        if sha(file)!=digest:raise RuntimeError('manifest-listed source drift: '+str(file))
    return records

def verify_parents():
    print('[1/5] Verify frozen ancestry R20N0V..AI',flush=True)
    manifests={}
    for rel,(digest,count) in PARENTS.items():
        file=ROOT/rel
        manifests[file.parent]=manifest(file,digest,count)
        print('PARENT_PASS='+rel,flush=True)
    for rel in REQUIRED:
        target=ROOT/rel
        if not any(target.is_relative_to(parent) and str(target.relative_to(parent)) in records for parent,records in manifests.items()):
            raise RuntimeError('runtime dependency not listed by signed manifest: '+rel)
    return True

def verify_bundle():
    print('[2/5] Verify minimal R20N0AJ delta',flush=True)
    records=manifest(BUNDLE/'MANIFEST.sha256',count=len(FILES))
    if set(records)!=set(FILES):raise RuntimeError('bundle members do not match expected delta')
    return records

def install(records):
    print('[3/5] Install or verify R20N0AJ (never overwrite)',flush=True)
    if INSTALL.exists() or INSTALL.is_symlink():
        if INSTALL.is_symlink() or not INSTALL.is_dir():raise RuntimeError('unsafe installed phase')
        original=manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
        if original!=records or sha(INSTALL/'MANIFEST.sha256')!=sha(BUNDLE/'MANIFEST.sha256'):
            raise RuntimeError('existing source differs: frozen phase overwrite refused')
        print('PERSISTENT_INSTALLATION=VERIFIED_EXISTING',flush=True)
        return
    INSTALL.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.R20N0AJ.stage.',dir=str(INSTALL.parent)))
    try:
        for rel in (*FILES,'MANIFEST.sha256'):
            target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BUNDLE/rel,target);target.chmod(0o444)
        if manifest(stage/'MANIFEST.sha256',count=len(FILES))!=records:
            raise RuntimeError('staged source parity failure')
        for p in sorted(stage.rglob('*'),key=lambda x:len(x.parts),reverse=True):
            if p.is_dir():p.chmod(0o555)
        stage.chmod(0o555)
        if INSTALL.exists() or INSTALL.is_symlink():raise RuntimeError('concurrent install collision')
        stage.rename(INSTALL)
    finally:
        if stage.exists():
            stage.chmod(0o755)
            for p in stage.rglob('*'):
                if p.is_dir():p.chmod(0o755)
            shutil.rmtree(stage)
    manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
    print('PERSISTENT_INSTALLATION=VERIFIED_NEW',flush=True)

def stage(command,cwd,env,timeout):
    cmd=['/usr/bin/timeout','--signal=TERM',str(timeout),*command]
    p=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    lines=[]
    try:
        for s in p.stdout:
            s=s.rstrip('\n');print(s,flush=True);lines.append(s)
        rc=p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    if rc!=0:raise RuntimeError('mechanics subprocess failed rc='+str(rc))
    return '\n'.join(lines)

def run_mechanics(runtime):
    print('[4/5] Run genuine predecessor mechanics + independent reference tests',flush=True)
    for source,dest in REQUIRED.items():
        shutil.copyfile(ROOT/source,runtime/dest)
    shutil.copyfile(INSTALL/'src/n0aj_calibration_anchor_reference.py',runtime/'n0aj_calibration_anchor_reference.py')
    shutil.copyfile(INSTALL/'tests/test_n0aj.py',runtime/'test_n0aj.py')
    env=os.environ.copy()
    env.update({'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1',
        'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
        'NUMEXPR_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'','TMPDIR':str(runtime),
        'XDG_CACHE_HOME':str(runtime),'HOME':str(runtime)})
    output=stage([sys.executable,'-m','unittest','discover','-s',str(runtime),'-p','test_n0aj.py','-v'],runtime,env,120)
    if 'Ran 22 tests' not in output or '\nOK' not in output:
        raise RuntimeError('test discovery count or success mismatch')
    print('[5/5] Independent fixed-fixture mechanics witness (not prospective)',flush=True)
    out=stage([sys.executable,'n0aj_calibration_anchor_reference.py'],runtime,env,120)
    if 'SCIENTIFIC_DISPOSITION=C2C_CALIBRATION_ANCHOR_REFERENCE_MECHANICS_ONLY' not in out:
        raise RuntimeError('mechanics witness disposition absent')
    return True

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',nargs='?',choices=('verify','mechanics'),default='mechanics')
    opts=parser.parse_args()
    parents=False;bundle=False;installed=False;tests=False;post=False;cleanup=True
    runtime=None;status=1;blocker=None
    try:
        verify_parents();parents=True
        records=verify_bundle();bundle=True
        if opts.mode=='verify':
            print('READ_ONLY_VERIFICATION_PASS_NO_INSTALL_NO_BANK',flush=True)
            status=0
        else:
            install(records);installed=True
            if not Path('/dev/shm').is_dir():raise RuntimeError('/dev/shm unavailable')
            runtime=Path(tempfile.mkdtemp(prefix='ralph_r20n0aj_',dir='/dev/shm'))
            run_mechanics(runtime);tests=True
            verify_parents();manifest(INSTALL/'MANIFEST.sha256',count=len(FILES));post=True
            status=0
    except BaseException as exc:
        blocker=type(exc).__name__+': '+str(exc)
        print('RUNNER_ERROR='+blocker,flush=True)
        traceback.print_exc()
    finally:
        if runtime is not None:
            try:
                shutil.rmtree(runtime);cleanup=not runtime.exists()
            except BaseException as exc:
                cleanup=False;print('RUNTIME_CLEANUP_ERROR='+repr(exc),flush=True)
        if not cleanup:status=1
        print('=== SEND BACK ===',flush=True)
        print('PHASE=R20N0AJ_C2C_CALIBRATION_ANCHOR_REFERENCE_MECHANICS_R0',flush=True)
        print('SOURCE_PINS='+('PASS_POST_MECHANICS' if post else 'PASS_PRE_MECHANICS_ONLY' if parents else 'FAIL'),flush=True)
        print('HANDOFF_MANIFEST='+('PASS' if bundle else 'FAIL'),flush=True)
        print('MECHANICAL_STATUS='+('PASS' if tests else 'NOT_RUN_OR_FAILED'),flush=True)
        print('TESTS='+('22/22_PASS' if tests else 'NOT_RUN_OR_FAILED'),flush=True)
        print('TRAINING_STATUS=NONE',flush=True)
        print('NEW_PARAMETERS=0',flush=True)
        print('PROSPECTIVE_BANK_STATUS=NOT_OPENED_NO_NEW_BANK',flush=True)
        print('EVALUATION_COMPLETED=False',flush=True)
        print('SCIENTIFIC_DISPOSITION='+('C2C_CALIBRATION_ANCHOR_REFERENCE_MECHANICS_ONLY' if tests else 'NOT_COMPLETE'),flush=True)
        print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
        print('PERSISTENT_SOURCE='+str(INSTALL),flush=True)
        print('PERSISTENT_SOURCE_SHA256='+(sha(INSTALL/'MANIFEST.sha256') if installed and (INSTALL/'MANIFEST.sha256').is_file() else 'NOT_INSTALLED'),flush=True)
        print('PERSISTENT_INSTALLATION='+('VERIFIED' if post else 'NOT_VERIFIED_AFTER_TESTS'),flush=True)
        print('FILES_ADDED=4_SOURCE_MEMBERS_1_MANIFEST',flush=True)
        print('FILES_MODIFIED=0_EXISTING_SOURCE_FILES',flush=True)
        print('RUNTIME_STORAGE=/dev/shm',flush=True)
        print('RUNTIME_CLEANUP='+('PASS' if cleanup else 'FAIL'),flush=True)
        print('INFERENCE_NVME_WRITES=NONE_NO_INFERENCE_EXECUTED',flush=True)
        if blocker:print('BLOCKER='+blocker,flush=True)
        print('EXIT_STATUS='+str(status),flush=True)
    return status

if __name__=='__main__':sys.exit(main())
