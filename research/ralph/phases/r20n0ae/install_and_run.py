#!/usr/bin/env python3
"""R20N0AE mechanics-only fail-closed versioned installer; no bank reservation."""
from __future__ import annotations
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

PHASE='R20N0AE'
ROOT=Path('/mnt/primesauce/RALPH/research/R20N0')
INSTALL=ROOT/'phases'/PHASE
BUNDLE=Path(__file__).resolve().parent
FILES=('install_and_run.py','protocol.json','src/n0ae_correlated_reference.py','tests/test_n0ae.py')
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
}
REQ_PARENT='frozen/R20N0V/src/voi_reference.py'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for data in iter(lambda:file.read(1<<18),b''):
            h.update(data)
    return h.hexdigest()


def no_symlink_in_relative(path,base):
    if not path.is_file():raise RuntimeError('missing source: '+str(path))
    sub=path.relative_to(base)
    cur=base
    for component in sub.parts:
        cur=cur/component
        if cur.is_symlink():raise RuntimeError('source symlink forbidden: '+str(cur))


def manifest(path,expected=None,count=None):
    no_symlink_in_relative(path,path.parent)
    if expected and digest(path)!=expected:raise RuntimeError('frozen manifest hash mismatch: '+str(path))
    entries={}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'([a-f0-9]{64})  (.+)',line)
        if m is None:raise RuntimeError('invalid manifest row: '+str(path))
        sha,rel=m.groups()
        parts=Path(rel)
        if parts.is_absolute() or not parts.parts or any(p in ('','.', '..') for p in parts.parts) or '\\' in rel or rel in entries:
            raise RuntimeError('unsafe or duplicated manifest member')
        entries[rel]=sha
        if len(entries)>400:raise RuntimeError('oversized manifest')
    if count is not None and len(entries)!=count:
        raise RuntimeError('parent manifest member count changed: '+str(path))
    for rel,sha in entries.items():
        child=path.parent/rel
        no_symlink_in_relative(child,path.parent)
        if digest(child)!=sha:raise RuntimeError('source drift: '+str(child))
    return entries


def verify_parents():
    print('[1/4] Verify R20N0V..AD parent manifest and files',flush=True)
    found=False
    for rel,(sha,count) in PARENTS.items():
        parts=manifest(ROOT/rel,sha,count)
        if rel=='frozen/R20N0V/SOURCE_SHA256.txt':
            found='src/voi_reference.py' in parts and 'src/__init__.py' in parts
        print('PARENT_PASS='+rel,flush=True)
    if not found or not (ROOT/REQ_PARENT).is_file():
        raise RuntimeError('C1 reference import parent not available or not pinned')


def verify_bundle():
    print('[2/4] Verify new handoff hash manifest',flush=True)
    entries=manifest(BUNDLE/'MANIFEST.sha256',count=len(FILES))
    if set(entries)!=set(FILES):raise RuntimeError('unexpected handoff payload')
    return entries


def install(entries):
    print('[3/4] Install immutable development delta',flush=True)
    if INSTALL.exists():
        if INSTALL.is_symlink() or not INSTALL.is_dir():
            raise RuntimeError('installation collision')
        old=manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
        if old!=entries or digest(INSTALL/'MANIFEST.sha256')!=digest(BUNDLE/'MANIFEST.sha256'):
            raise RuntimeError('installed phase is not identical to handoff')
        print('PERSISTENT_INSTALLATION=VERIFIED_EXISTING',flush=True)
        return
    INSTALL.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.R20N0AE.stage.',dir=str(INSTALL.parent)))
    try:
        for rel in (*FILES,'MANIFEST.sha256'):
            source=BUNDLE/rel
            target=stage/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
            target.chmod(0o444)
        if manifest(stage/'MANIFEST.sha256',count=len(FILES))!=entries:
            raise RuntimeError('stage manifest mismatch')
        for folder in sorted(stage.rglob('*'),key=lambda p:len(p.parts),reverse=True):
            if folder.is_dir():folder.chmod(0o555)
        stage.chmod(0o555)
        if INSTALL.exists():raise RuntimeError('concurrent installation collision')
        stage.rename(INSTALL)
    finally:
        if stage.exists():
            stage.chmod(0o755)
            for folder in stage.rglob('*'):
                if folder.is_dir():folder.chmod(0o755)
            shutil.rmtree(stage)
    manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
    print('PERSISTENT_INSTALLATION=VERIFIED_NEW',flush=True)


def run_tests():
    print('[4/4] Run 11 C2a reference mechanics tests in volatile memory',flush=True)
    with tempfile.TemporaryDirectory(prefix='ralph_ae_',dir='/dev/shm') as tmp:
        run=Path(tmp)
        (run/'src').mkdir()
        for src,rel in (
          (ROOT/'frozen/R20N0V/src/voi_reference.py','src/voi_reference.py'),
          (ROOT/'frozen/R20N0V/src/__init__.py','src/__init__.py'),
          (INSTALL/'src/n0ae_correlated_reference.py','n0ae_correlated_reference.py'),
          (INSTALL/'tests/test_n0ae.py','test_n0ae.py')):
            dest=run/rel
            shutil.copyfile(src,dest)
            dest.chmod(0o644)
        env=os.environ.copy()
        env.update({'PYTHONPATH':str(run),'PYTHONDONTWRITEBYTECODE':'1',
            'PYTHONNOUSERSITE':'1','PYTHONHASHSEED':'0',
            'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
            'NUMEXPR_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'',
            'TMPDIR':str(run),'XDG_CACHE_HOME':str(run)})
        command=['/usr/bin/timeout','--signal=TERM','90',sys.executable,'-m','unittest','-v','test_n0ae']
        proc=subprocess.run(command,cwd=run,env=env,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,timeout=100)
        print(proc.stdout,flush=True)
        if proc.returncode!=0:raise RuntimeError('mechanical tests failed rc='+str(proc.returncode))
        if 'Ran 11 tests' not in proc.stdout or '\nOK\n' not in proc.stdout:
            raise RuntimeError('unexpected test discovery/count or failed unittest output')
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('verify','mechanics'),nargs='?',default='mechanics')
    opts=parser.parse_args()
    parent_ok=False;stage_ok=False;mechanical=False;post=False;exit_code=1
    reason=None
    try:
        verify_parents(); parent_ok=True
        entries=verify_bundle()
        if opts.mode=='verify':
            stage_ok=True;exit_code=0
            print('READ_ONLY_VERIFICATION_PASS_NO_INSTALL',flush=True)
        else:
            install(entries)
            stage_ok=True
            mechanical=run_tests()
            verify_parents()
            if manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))!=entries:
                raise RuntimeError('post-run installed source mismatch')
            post=True;exit_code=0
    except BaseException as exc:
        reason=type(exc).__name__+': '+str(exc)
        traceback.print_exc()
    finally:
        print('=== SEND BACK ===',flush=True)
        print('PHASE=R20N0AE_CORRELATED_EVIDENCE_REFERENCE_MECHANICS_R0',flush=True)
        print('SOURCE_PINS='+('PASS' if parent_ok else 'FAIL'),flush=True)
        print('HANDOFF_MANIFEST='+('PASS' if stage_ok else 'FAIL'),flush=True)
        print('MECHANICAL_STATUS='+('PASS' if mechanical else 'NOT_RUN_OR_FAILED'),flush=True)
        print('TESTS='+('11/11_PASS' if mechanical else 'NOT_QUALIFIED'),flush=True)
        print('TRAINING_STATUS=NONE',flush=True)
        print('NEW_PARAMETERS=0',flush=True)
        print('PROSPECTIVE_BANK_STATUS=NOT_OPENED_NO_NEW_BANK',flush=True)
        print('EVALUATION_COMPLETED=False',flush=True)
        print('SCIENTIFIC_DISPOSITION=C2A_REFERENCE_MECHANICS_ONLY',flush=True)
        print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
        print('PERSISTENT_SOURCE='+str(INSTALL),flush=True)
        print('PERSISTENT_SOURCE_SHA256='+ (digest(INSTALL/'MANIFEST.sha256') if (INSTALL/'MANIFEST.sha256').is_file() else 'NOT_INSTALLED'),flush=True)
        print('PERSISTENT_INSTALLATION='+('VERIFIED' if post else 'UNVERIFIED_OR_VERIFY_ONLY'),flush=True)
        print('INFERENCE_NVME_WRITES=NONE_NO_INFERENCE_EXECUTED',flush=True)
        print('RUNTIME_STORAGE=/dev/shm',flush=True)
        print('RUNTIME_CLEANUP='+('PASS' if mechanical else 'UNVERIFIED_OR_NO_RUNTIME'),flush=True)
        print('FILES_ADDED=4_SOURCE_MEMBERS_1_MANIFEST',flush=True)
        print('FILES_MODIFIED=0_EXISTING_SOURCE_FILES',flush=True)
        if reason:print('BLOCKER='+reason,flush=True)
        print('EXIT_STATUS='+str(exit_code),flush=True)
    return exit_code

if __name__=='__main__':sys.exit(main())
