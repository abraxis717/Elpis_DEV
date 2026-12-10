#!/usr/bin/env python3
"""R20N0AF fail-closed, versioned, minimal-delta installer and one-shot offline audit."""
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

PHASE='R20N0AF'
ROOT=Path('/mnt/primesauce/RALPH/research/R20N0')
INSTALL=ROOT/'phases'/PHASE
LEDGER=ROOT/'experiment_registry'/'R20N0AF_BANK_RESERVED.json'
BUNDLE=Path(__file__).resolve().parent
FILES=('install_and_run.py','protocol.json','src/n0af_c2a_misspecification_audit.py','tests/test_n0af.py')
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
}
REQUIRED={
 'frozen/R20N0V/src/__init__.py':'src/__init__.py',
 'frozen/R20N0V/src/voi_reference.py':'src/voi_reference.py',
 'phases/R20N0AE/src/n0ae_correlated_reference.py':'n0ae_correlated_reference.py',
}
SAVED=('C2A_EVALUATION_SUMMARY ','SCIENTIFIC_DISPOSITION=','NATIVE_ELPIS=','EVALUATION_EXIT_STATUS=')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<18),b''):h.update(b)
    return h.hexdigest()


def regular(path,root):
    if not path.is_file():raise RuntimeError('missing source: '+str(path))
    relative=path.relative_to(root)
    here=root
    for part in relative.parts:
        here=here/part
        if here.is_symlink():raise RuntimeError('source symlink: '+str(here))


def verify_manifest(path,expected=None,count=None):
    regular(path,path.parent)
    if expected and sha(path)!=expected:
        raise RuntimeError('frozen manifest hash mismatch: '+str(path))
    entries={}
    for line in path.read_text(encoding='utf8').splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'([a-f0-9]{64})  (.+)',line)
        if m is None:raise RuntimeError('bad manifest record: '+str(path))
        code,rel=m.groups()
        p=Path(rel)
        if p.is_absolute() or not p.parts or rel in entries or '\\' in rel or any(x in ('','.','..') for x in p.parts):
            raise RuntimeError('unsafe manifest filename: '+rel)
        entries[rel]=code
        if len(entries)>400:raise RuntimeError('oversized manifest')
    if count is not None and len(entries)!=count:
        raise RuntimeError('manifest source count changed: '+str(path))
    for rel,code in entries.items():
        target=path.parent/rel
        regular(target,path.parent)
        if sha(target)!=code:raise RuntimeError('pinned source drift: '+str(target))
    return entries


def verify_parents():
    print('[1/6] Verify all R20N0V..AE source pins',flush=True)
    pinned={}
    for rel,(code,count) in PARENTS.items():
        manifest=ROOT/rel
        pinned[manifest.parent]=verify_manifest(manifest,code,count)
        print('PARENT_PASS='+rel,flush=True)
    for rel in REQUIRED:
        path=ROOT/rel
        listed=any(str(path.relative_to(parent)) in files for parent,files in pinned.items() if path.is_relative_to(parent))
        if not listed:raise RuntimeError('required dependency not manifest-listed: '+rel)
    return True


def verify_bundle():
    print('[2/6] Verify isolated delta against its own manifest',flush=True)
    entries=verify_manifest(BUNDLE/'MANIFEST.sha256',count=len(FILES))
    if set(entries)!=set(FILES):raise RuntimeError('unexpected or missing bundled sources')
    return entries


def install(entries):
    print('[3/6] Verify/install immutable R20N0AF delta',flush=True)
    if INSTALL.exists():
        if INSTALL.is_symlink() or not INSTALL.is_dir():raise RuntimeError('installation collision')
        old=verify_manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
        if old!=entries or sha(INSTALL/'MANIFEST.sha256')!=sha(BUNDLE/'MANIFEST.sha256'):
            raise RuntimeError('installed phase differs; frozen authority cannot be overwritten')
        print('PERSISTENT_INSTALLATION=VERIFIED_EXISTING',flush=True)
        return
    INSTALL.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.R20N0AF.stage.',dir=str(INSTALL.parent)))
    try:
        for rel in (*FILES,'MANIFEST.sha256'):
            source=BUNDLE/rel
            dest=stage/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
            dest.chmod(0o444)
        if verify_manifest(stage/'MANIFEST.sha256',count=len(FILES))!=entries:
            raise RuntimeError('staged source verification failed')
        for folder in sorted(stage.rglob('*'),key=lambda p:len(p.parts),reverse=True):
            if folder.is_dir():folder.chmod(0o555)
        stage.chmod(0o555)
        if INSTALL.exists():raise RuntimeError('concurrent phase installation collision')
        stage.rename(INSTALL)
    finally:
        if stage.exists():
            stage.chmod(0o755)
            for folder in stage.rglob('*'):
                if folder.is_dir():folder.chmod(0o755)
            shutil.rmtree(stage)
    verify_manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
    print('PERSISTENT_INSTALLATION=VERIFIED_NEW',flush=True)


def runtime_copy(run):
    for src,rel in REQUIRED.items():
        target=run/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/src,target);target.chmod(0o644)
    for src,rel in (('src/n0af_c2a_misspecification_audit.py','n0af_c2a_misspecification_audit.py'),
                    ('tests/test_n0af.py','test_n0af.py')):
        target=run/rel
        shutil.copyfile(INSTALL/src,target);target.chmod(0o644)


def run_stage(cmd,run,env,timeout,saved):
    cmd=['/usr/bin/timeout','--signal=TERM',str(timeout),*cmd]
    process=subprocess.Popen(cmd,cwd=run,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in process.stdout:
        line=line.rstrip('\n')
        if line.startswith(SAVED):saved.append(line)
        else:print(line,flush=True)
    rc=process.wait()
    if rc!=0:raise RuntimeError('subprocess rc='+str(rc)+' command='+repr(cmd[-4:]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('verify','evaluate'),nargs='?',default='evaluate')
    mode=parser.parse_args().mode
    tmp=None;verified=False;done=False;clean=True;bank=False;source_ok=False
    tests_ok=False;pilot_ok=False;bundle_ok=False
    issue=None;exitcode=1;saved=[]
    try:
        verify_parents()
        entries=verify_bundle();bundle_ok=True
        if mode=='verify':
            source_ok=True;exitcode=0
            print('READ_ONLY_VERIFICATION_PASS_NO_INSTALL_OR_BANK',flush=True)
        else:
            install(entries);source_ok=True
            if LEDGER.exists():raise RuntimeError('R20N0AF bank already consumed, never rerun')
            if not Path('/dev/shm').is_dir():raise RuntimeError('volatile runtime unavailable')
            tmp=Path(tempfile.mkdtemp(prefix='ralph_r20n0af_',dir='/dev/shm'))
            runtime_copy(tmp)
            env=os.environ.copy()
            env.update({'PYTHONPATH':str(tmp),'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1',
                'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1',
                'CUDA_VISIBLE_DEVICES':'','TMPDIR':str(tmp),'XDG_CACHE_HOME':str(tmp)})
            print('[4/6] Nonprospective test suite; no bank opened',flush=True)
            run_stage([sys.executable,'-m','unittest','discover','-s',str(tmp),'-p','test_n0af.py','-v'],tmp,env,120,saved)
            tests_ok=True
            print('[5/6] Independent nonprospective pilot',flush=True)
            run_stage([sys.executable,'n0af_c2a_misspecification_audit.py','pilot'],tmp,env,60,saved)
            pilot_ok=True
            verify_parents()
            verify_manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
            if LEDGER.exists():raise RuntimeError('R20N0AF bank reserved before evaluation')
            if not LEDGER.parent.is_dir():raise RuntimeError('experiment_registry directory missing')
            print('[6/6] Prospective one-shot C2a study; bank consumed at EVAL_BEGIN',flush=True)
            run_stage([sys.executable,'n0af_c2a_misspecification_audit.py','evaluate','--bank-ticket',str(LEDGER)],tmp,env,1200,saved)
            done=True
            verify_parents()
            verify_manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
            verified=True;exitcode=0
    except BaseException as e:
        issue=type(e).__name__+': '+str(e)
        print('RUNNER_ERROR='+issue,flush=True)
        traceback.print_exc()
    finally:
        if tmp is not None:
            try:
                shutil.rmtree(tmp)
                clean=not tmp.exists()
            except BaseException as ex:
                clean=False;print('RUNTIME_CLEANUP_ERROR='+repr(ex),flush=True)
        bank=LEDGER.exists()
        print('=== SEND BACK ===',flush=True)
        print('PHASE=R20N0AF_C2A_MISSPECIFICATION_VALUE_DIAGNOSTIC_R0',flush=True)
        print('SOURCE_PINS='+('PASS_POST_EVAL' if verified else ('PASS_PRE_EVAL_ONLY' if source_ok else 'FAIL')),flush=True)
        print('HANDOFF_MANIFEST='+('PASS' if bundle_ok else 'NOT_VERIFIED'),flush=True)
        print('MECHANICAL_STATUS='+('PASS' if tests_ok and pilot_ok else 'NOT_RUN_OR_FAILED'),flush=True)
        print('TESTS='+('12/12_PASS' if tests_ok else 'NOT_RUN_OR_FAILED'),flush=True)
        for item in saved:print(item,flush=True)
        print('TRAINING_STATUS=NO_TRAINING',flush=True)
        print('NEW_PARAMETERS=0',flush=True)
        print('PROSPECTIVE_BANK_STATUS='+('CONSUMED_RESERVED' if bank else 'UNOPENED'),flush=True)
        print('PROSPECTIVE_BANK_SEEDS=95831021,95831039,95831057',flush=True)
        print('EVALUATION_COMPLETED='+str(done),flush=True)
        print('SCIENTIFIC_DISPOSITION=C2A_MISSPECIFICATION_VALUE_DIAGNOSTIC_ONLY'+('' if done else '_NOT_COMPLETED'),flush=True)
        print('FROZEN_PROMOTION_GATES=NOT_APPLICABLE_DIAGNOSTIC_ONLY',flush=True)
        print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
        print('PERSISTENT_SOURCE='+str(INSTALL),flush=True)
        print('PERSISTENT_SOURCE_SHA256='+(sha(INSTALL/'MANIFEST.sha256') if INSTALL.is_dir() and (INSTALL/'MANIFEST.sha256').is_file() else 'NOT_INSTALLED'),flush=True)
        print('PERSISTENT_INSTALLATION='+('VERIFIED' if verified else 'NOT_YET_VERIFIED_AFTER_EVALUATION'),flush=True)
        print('FILES_ADDED=4_SOURCE_MEMBERS_1_MANIFEST',flush=True)
        print('RUNTIME_STORAGE=/dev/shm',flush=True)
        print('RUNTIME_CLEANUP='+('PASS' if clean else 'FAIL'),flush=True)
        print('INFERENCE_NVME_WRITES=NONE_OFFLINE_REGISTRY_TICKET_ONLY',flush=True)
        if issue:print('BLOCKER='+issue,flush=True)
        if not clean:exitcode=1
        print('EXIT_STATUS='+str(exitcode),flush=True)
    return exitcode

if __name__=='__main__':sys.exit(main())
