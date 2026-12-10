#!/usr/bin/env python3
"""R20N0AG mechanics-only bounded parent-pinned immutable source installer."""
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

PHASE='R20N0AG'
ROOT=Path('/mnt/primesauce/RALPH/research/R20N0')
INSTALL=ROOT/'phases'/PHASE
BUNDLE=Path(__file__).resolve().parent
FILES=('install_and_run.py','protocol.json','src/n0ag_latent_partition_reference.py','tests/test_n0ag.py')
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
}
REQUIRED={
 'frozen/R20N0V/src/__init__.py':'src/__init__.py',
 'frozen/R20N0V/src/voi_reference.py':'src/voi_reference.py',
 'phases/R20N0AE/src/n0ae_correlated_reference.py':'n0ae_correlated_reference.py',
}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for b in iter(lambda:file.read(1<<18),b''):h.update(b)
    return h.hexdigest()


def regular(path,base):
    relative=path.relative_to(base)
    cur=base
    for part in relative.parts:
        cur=cur/part
        if cur.is_symlink():raise RuntimeError('symlink in source authority: '+str(cur))
    if not path.is_file():raise RuntimeError('missing regular source: '+str(path))


def manifest(path,expected=None,count=None):
    regular(path,ROOT if path.is_relative_to(ROOT) else path.parent)
    if expected is not None and sha(path)!=expected:
        raise RuntimeError('frozen parent manifest SHA drift: '+str(path))
    entries={}
    for line in path.read_text(encoding='utf8').splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'([a-f0-9]{64})  (.+)',line)
        if m is None:raise RuntimeError('invalid manifest row '+str(path))
        digest,rel=m.groups()
        pp=Path(rel)
        if (pp.is_absolute() or not pp.parts or any(part in ('.','..','') for part in pp.parts)
            or '\\' in rel or rel in entries or rel.startswith('/')):
            raise RuntimeError('unsafe manifest member '+rel)
        entries[rel]=digest
        if len(entries)>400:raise RuntimeError('oversized manifest')
    if count is not None and len(entries)!=count:
        raise RuntimeError('wrong manifest member count '+str(path))
    for rel,digest in entries.items():
        member=path.parent/rel
        regular(member,ROOT if member.is_relative_to(ROOT) else path.parent)
        if sha(member)!=digest:raise RuntimeError('frozen file drift '+str(member))
    return entries


def verify_parents():
    print('[1/4] Verify R20N0V..AF hashes and all manifest-listed files',flush=True)
    all_entries={}
    for rel,(digest,count) in PARENTS.items():
        path=ROOT/rel
        all_entries[path.parent]=manifest(path,digest,count)
        print('PARENT_PASS='+rel,flush=True)
    for rel in REQUIRED:
        file=ROOT/rel
        if not any(file.is_relative_to(base) and str(file.relative_to(base)) in entries for base,entries in all_entries.items()):
            raise RuntimeError('required source is not pinned: '+rel)


def verify_bundle():
    print('[2/4] Verify handoff manifest',flush=True)
    entries=manifest(BUNDLE/'MANIFEST.sha256',count=len(FILES))
    if set(entries)!=set(FILES):raise RuntimeError('missing or extra bundled source')
    return entries


def install(entries):
    print('[3/4] Verify/install immutable R20N0AG delta',flush=True)
    if INSTALL.exists() or INSTALL.is_symlink():
        if INSTALL.is_symlink() or not INSTALL.is_dir():raise RuntimeError('phase installation collision')
        old=manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
        if old!=entries or sha(INSTALL/'MANIFEST.sha256')!=sha(BUNDLE/'MANIFEST.sha256'):
            raise RuntimeError('installed phase differs; immutable source cannot be replaced')
        print('PERSISTENT_INSTALLATION=VERIFIED_EXISTING',flush=True)
        return
    INSTALL.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.R20N0AG.stage.',dir=str(INSTALL.parent)))
    try:
        for rel in (*FILES,'MANIFEST.sha256'):
            src=BUNDLE/rel;target=stage/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target)
            target.chmod(0o444)
        if manifest(stage/'MANIFEST.sha256',count=len(FILES))!=entries:
            raise RuntimeError('staged source verification failed')
        for item in sorted(stage.rglob('*'),key=lambda p:len(p.parts),reverse=True):
            if item.is_dir():item.chmod(0o555)
        stage.chmod(0o555)
        if INSTALL.exists() or INSTALL.is_symlink():raise RuntimeError('concurrent installation collision')
        stage.rename(INSTALL)
    finally:
        if stage.exists():
            stage.chmod(0o755)
            for item in stage.rglob('*'):
                if item.is_dir():item.chmod(0o755)
            shutil.rmtree(stage)
    if manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))!=entries:
        raise RuntimeError('source installation cannot be verified')
    print('PERSISTENT_INSTALLATION=VERIFIED_NEW',flush=True)


def run_tests():
    print('[4/4] Nonprospective mechanics tests (no scientific bank)',flush=True)
    if not Path('/dev/shm').is_dir():raise RuntimeError('volatile runtime unavailable')
    with tempfile.TemporaryDirectory(prefix='ralph_r20n0ag_',dir='/dev/shm') as tmp:
        run=Path(tmp)
        for source,rel in (*((ROOT/src,dest) for src,dest in REQUIRED.items()),
                           (INSTALL/'src/n0ag_latent_partition_reference.py','n0ag_latent_partition_reference.py'),
                           (INSTALL/'tests/test_n0ag.py','test_n0ag.py')):
            dest=run/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
            dest.chmod(0o644)
        env=os.environ.copy()
        env.update({'PYTHONPATH':str(run),'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1',
            'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
            'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'',
            'TMPDIR':str(run),'XDG_CACHE_HOME':str(run)})
        command=['/usr/bin/timeout','--signal=TERM','120',sys.executable,
            '-m','unittest','discover','-s',str(run),'-p','test_n0ag.py','-v']
        process=subprocess.run(command,cwd=run,env=env,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,timeout=125)
        print(process.stdout,flush=True)
        if process.returncode!=0 or 'Ran 15 tests' not in process.stdout or '\nOK\n' not in process.stdout:
            raise RuntimeError('C2b mechanics tests incomplete or failed')
    return True


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('verify','mechanics'),nargs='?',default='mechanics')
    mode=p.parse_args().mode
    parents=False;bundle=False;tests=False;post=False;clean=False;reason=None;rc=1
    try:
        verify_parents();parents=True
        entries=verify_bundle();bundle=True
        if mode=='verify':
            rc=0;print('READ_ONLY_VERIFICATION_PASS_NO_SOURCE_INSTALL',flush=True)
        else:
            install(entries)
            tests=run_tests();clean=True
            verify_parents()
            if manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))!=entries:
                raise RuntimeError('post-tests source digest mismatch')
            post=True;rc=0
    except BaseException as exc:
        reason=type(exc).__name__+': '+str(exc)
        traceback.print_exc()
    finally:
        print('=== SEND BACK ===',flush=True)
        print('PHASE=R20N0AG_C2B_LATENT_PARTITION_REFERENCE_MECHANICS_R0',flush=True)
        print('SOURCE_PINS='+('PASS' if parents else 'FAIL'),flush=True)
        print('HANDOFF_MANIFEST='+('PASS' if bundle else 'FAIL'),flush=True)
        print('MECHANICAL_STATUS='+('PASS' if tests else 'NOT_RUN_OR_FAILED'),flush=True)
        print('TESTS='+('15/15_PASS' if tests else 'NOT_RUN_OR_FAILED'),flush=True)
        print('TRAINING_STATUS=NONE',flush=True)
        print('NEW_PARAMETERS=0',flush=True)
        print('PROSPECTIVE_BANK_STATUS=NOT_OPENED_NO_NEW_BANK',flush=True)
        print('EVALUATION_COMPLETED=False',flush=True)
        print('SCIENTIFIC_DISPOSITION=C2B_LATENT_PARTITION_REFERENCE_MECHANICS_ONLY',flush=True)
        print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
        print('PERSISTENT_SOURCE='+str(INSTALL),flush=True)
        print('PERSISTENT_SOURCE_SHA256='+(sha(INSTALL/'MANIFEST.sha256') if (INSTALL/'MANIFEST.sha256').is_file() else 'NOT_INSTALLED'),flush=True)
        print('PERSISTENT_INSTALLATION='+('VERIFIED' if post else 'UNVERIFIED_OR_VERIFY_ONLY'),flush=True)
        print('FILES_ADDED=4_SOURCE_MEMBERS_1_MANIFEST',flush=True)
        print('FILES_MODIFIED=0_EXISTING_SOURCE_FILES',flush=True)
        print('RUNTIME_STORAGE=/dev/shm',flush=True)
        print('RUNTIME_CLEANUP='+('PASS' if clean else 'NOT_RUN_OR_FAILED'),flush=True)
        print('INFERENCE_NVME_WRITES=NONE_NO_INFERENCE_EXECUTED',flush=True)
        if reason:print('BLOCKER='+reason,flush=True)
        print('EXIT_STATUS='+str(rc),flush=True)
    return rc

if __name__=='__main__':sys.exit(main())
