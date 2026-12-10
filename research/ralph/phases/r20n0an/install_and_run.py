#!/usr/bin/env python3
"""Minimal immutable source installer / mechanics-only runner for R20N0AN.

Zero prospective evaluation, training or inference-time writes. Only explicit
versioned *development source* installation is persistent.
"""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import traceback

PHASE='R20N0AN'
PHASE_NAME='R20N0AN_C2C_PROBE_PAIR_DECISION_VALUE_MECHANICS_R0'
ROOT=Path('/mnt/primesauce/RALPH/research/R20N0')
INSTALL=ROOT/'phases'/PHASE
BUNDLE=Path(__file__).resolve().parent
FILES=('install_and_run.py','protocol.json','src/n0an_probe_value_attribution.py','tests/test_n0an.py')
# Freeze historical manifests through the latest accepted R20N0AL parent.
PARENTS={'frozen/R20N0V/SOURCE_SHA256.txt': ('73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc', 281), 'phases/R20N0W/MANIFEST.sha256': ('4b9af13c85d3f8becd7f4c409edf21556615370ff386b56b305199ba05565559', 4), 'phases/R20N0X/MANIFEST.sha256': ('ee5f478b174d1db5ba7b5a8156cb5d285d42f5554967c85cbc283936613945c7', 5), 'phases/R20N0Y/MANIFEST.sha256': ('31978fc96284b994ade0586231b728bcf9470e1b9924e166d685be8e686a1278', 4), 'phases/R20N0Z/MANIFEST.sha256': ('6a2edfdfd93c55d473a48e60a6974e59432df42cc7062887d677731134c6cf20', 5), 'phases/R20N0AA/MANIFEST.sha256': ('a5f8b549a9d5784126b78db03264cd698268c77d2edbb1d3fa9f906ca8e37c5a', 5), 'phases/R20N0AB/MANIFEST.sha256': ('ce2a70f87eb6c3c5cb86cd9c364d537dfcca05c530357d6e16abbc2a832bc8d5', 4), 'phases/R20N0AC/MANIFEST.sha256': ('85cf116086282248210b95c566e79b225549f9cf50a257a541f04dbb666e5370', 4), 'phases/R20N0AD/MANIFEST.sha256': ('0af18f7e5059877df2b43d1bfd667f5f2146a097a69c2c6d1abdcfc461eb0bd2', 4), 'phases/R20N0AE/MANIFEST.sha256': ('0bc3c264903b8f5dc65607231eecaa786d8d12ca5f58c4ad54b2539906d8fe82', 4), 'phases/R20N0AF/MANIFEST.sha256': ('62dbc3bb27b60d8781ecd9887260cfd42d30fa030952e1121f03c1bb3286cbfd', 4), 'phases/R20N0AG/MANIFEST.sha256': ('cc47bdd76cbef3578cf9483f89e1923be57dac027e7bbdef50e8e7232a9b2d0e', 4), 'phases/R20N0AH/MANIFEST.sha256': ('4eeca14b107dc8cc1a307ee5868b415bdade8e4d61ac6a472460f0a966ad7347', 4), 'phases/R20N0AI/MANIFEST.sha256': ('c185d87d4bee8c1a9662b31174c3aa35584887f4bef4793b50308c2b91cb5343', 4), 'phases/R20N0AJ/MANIFEST.sha256': ('b317fb677dd97d2d1b50baa0a3e3608f43d6d264366670ec426d9365107f106e', 4), 'phases/R20N0AK/MANIFEST.sha256': ('cb1ea000ce985f1a78f3d7eb28e5f10c6cd1c1b0bf44d30ef95036242d26f2c1', 4), 'phases/R20N0AL/MANIFEST.sha256': ('709967eafc8c96475bab0d59f3448ba9fefc06a85cdde9e4a2e85cfa922f7084', 4), 'phases/R20N0AM/MANIFEST.sha256': ('203f34e755719e82772e649f5054b8c0d114cf08b614436ce200ad548396efdd', 4)}
REQUIRED={
 'phases/R20N0AG/src/n0ag_latent_partition_reference.py':'n0ag_latent_partition_reference.py',
 'phases/R20N0AJ/src/n0aj_calibration_anchor_reference.py':'n0aj_calibration_anchor_reference.py',
 'phases/R20N0AK/src/n0ak_calibration_value_diagnostic.py':'n0ak_calibration_value_diagnostic.py',
 'phases/R20N0AL/src/n0al_probe_frontier.py':'n0al_probe_frontier.py',
 'phases/R20N0AM/src/n0am_task_relevance.py':'n0am_task_relevance.py',
}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(262144),b''):h.update(block)
    return h.hexdigest()


def regular(path,root):
    if not path.is_relative_to(root):raise RuntimeError('path escaped authorized root')
    current=root
    if root.is_symlink():raise RuntimeError('root is symlink')
    for part in path.relative_to(root).parts:
        current=current/part
        if current.is_symlink():raise RuntimeError('symlink forbidden: '+str(current))
    if not path.is_file():raise RuntimeError('missing file: '+str(path))


def check_manifest(path,expected=None,count=None):
    base=ROOT if path.is_relative_to(ROOT) else path.parent
    regular(path,base)
    if expected is not None and sha(path)!=expected:
        raise RuntimeError('frozen parent manifest digest mismatch: '+str(path))
    records={}
    for line in path.read_text('utf8').splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'([0-9a-f]{64})  ([^\\\x00\r\n]+)',line)
        if not m:raise RuntimeError('invalid manifest record')
        digest,rel=m.groups()
        parts=rel.split('/')
        if rel.startswith('/') or any(part in ('','.','..') for part in parts) or rel in records or ':' in rel:
            raise RuntimeError('unsafe or duplicate manifest member: '+rel)
        if str(PurePosixPath(rel))!=rel:raise RuntimeError('noncanonical manifest member')
        records[rel]=digest
        if len(records)>400:raise RuntimeError('manifest size limit')
    if count is not None and len(records)!=count:
        raise RuntimeError('manifest count mismatch: '+str(path))
    for rel,digest in records.items():
        f=path.parent/rel
        regular(f,base)
        if sha(f)!=digest:raise RuntimeError('manifest member digest mismatch: '+str(f))
    return records


def verify_parents():
    print('[1/5] Frozen source ancestry through R20N0AM',flush=True)
    sources={}
    for rel,(digest,count) in PARENTS.items():
        f=ROOT/rel
        sources[f.parent]=check_manifest(f,digest,count)
        print('PARENT_PASS='+rel,flush=True)
    for rel in REQUIRED:
        p=ROOT/rel
        if not any(p.is_relative_to(d) and str(p.relative_to(d)) in members for d,members in sources.items()):
            raise RuntimeError('required imported file not pinned in real frozen parent: '+rel)
    return True


def verify_bundle():
    print('[2/5] Exact minimal delta manifest',flush=True)
    records=check_manifest(BUNDLE/'MANIFEST.sha256',count=len(FILES))
    if set(records)!=set(FILES):raise RuntimeError('manifest paths differ from permitted delta')
    return records


def install(records):
    print('[3/5] Atomic versioned source install',flush=True)
    if INSTALL.exists() or INSTALL.is_symlink():
        if INSTALL.is_symlink() or not INSTALL.is_dir():raise RuntimeError('frozen phase installation collision')
        old=check_manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
        if old!=records or sha(INSTALL/'MANIFEST.sha256')!=sha(BUNDLE/'MANIFEST.sha256'):
            raise RuntimeError('frozen phase differs: refuse overwrite')
        print('PERSISTENT_INSTALLATION=VERIFIED_EXISTING',flush=True)
        return
    INSTALL.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.R20N0AN.stage.',dir=str(INSTALL.parent)))
    try:
        for rel in (*FILES,'MANIFEST.sha256'):
            target=stage/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BUNDLE/rel,target)
            target.chmod(0o444)
        if check_manifest(stage/'MANIFEST.sha256',count=len(FILES))!=records:
            raise RuntimeError('staged-source parity failed')
        for p in sorted(stage.rglob('*'),key=lambda p:len(p.parts),reverse=True):
            if p.is_dir():p.chmod(0o555)
        stage.chmod(0o555)
        if INSTALL.exists() or INSTALL.is_symlink():raise RuntimeError('concurrent install collision')
        stage.rename(INSTALL)
    finally:
        if stage.exists():
            for p in stage.rglob('*'):
                if p.is_dir():p.chmod(0o755)
            stage.chmod(0o755)
            shutil.rmtree(stage)
    check_manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
    print('PERSISTENT_INSTALLATION=VERIFIED_NEW',flush=True)


def run_command(cmd,run,env,timeout,save_prefixes=()):
    p=subprocess.Popen(['/usr/bin/timeout','--signal=TERM',str(timeout),*cmd],cwd=run,env=env,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    messages=[];captured=[]
    try:
        for line in p.stdout:
            line=line.rstrip('\n')
            messages.append(line)
            if line.startswith(save_prefixes):captured.append(line)
            else:print(line,flush=True)
        rc=p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    if rc!=0:raise RuntimeError('mechanics subprocess exited '+str(rc))
    return '\n'.join(messages),captured


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',nargs='?',choices=('verify','mechanics'),default='mechanics')
    mode=parser.parse_args().mode
    source_ok=bundle_ok=installed=tested=pilot_ok=post=False
    temporary=None;clean=True;rc=1;blocker=None;retained=[]
    try:
        verify_parents();source_ok=True
        verify_bundle();bundle_ok=True
        if mode=='verify':
            print('READ_ONLY_VERIFICATION_PASS_NO_INSTALL_NO_BANK',flush=True);rc=0
        else:
            install(check_manifest(BUNDLE/'MANIFEST.sha256',count=len(FILES)));installed=True
            if not Path('/dev/shm').is_dir():raise RuntimeError('volatile /dev/shm unavailable')
            temporary=Path(tempfile.mkdtemp(prefix='ralph_r20n0an_',dir='/dev/shm'))
            for src,name in REQUIRED.items():
                dest=temporary/name
                shutil.copyfile(ROOT/src,dest);dest.chmod(0o644)
            for src,name in (('src/n0an_probe_value_attribution.py','n0an_probe_value_attribution.py'),
                             ('tests/test_n0an.py','test_n0an.py')):
                dest=temporary/name
                shutil.copyfile(INSTALL/src,dest);dest.chmod(0o644)
            env=os.environ.copy()
            env.update({'PYTHONPATH':str(temporary),'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1',
                'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                'MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'',
                'TMPDIR':str(temporary),'XDG_CACHE_HOME':str(temporary),'HOME':str(temporary)})
            print('[4/5] Run bounded, nonprospective independent mechanics tests',flush=True)
            output,_=run_command([sys.executable,'-m','unittest','discover','-s',str(temporary),
                     '-p','test_n0an.py','-v'],temporary,env,120)
            if 'Ran 19 tests' not in output or '\nOK' not in output:
                raise RuntimeError('incomplete unittest collection')
            tested=True
            print('[5/5] Run one nonprospective mechanics witness pilot',flush=True)
            output,retained=run_command([sys.executable,'n0an_probe_value_attribution.py','pilot'],temporary,env,120,
                                        ('C2C_PROBE_PAIR_VALUE_SUMMARY ',))
            if 'SCIENTIFIC_DISPOSITION=C2C_PROBE_PAIR_DECISION_VALUE_MECHANICS_ONLY' not in output:
                raise RuntimeError('pilot lacks expected mechanics disposition')
            pilot_ok=True
            verify_parents();check_manifest(INSTALL/'MANIFEST.sha256',count=len(FILES));post=True
            rc=0
    except Exception as e:
        blocker=repr(e)
        print('FAIL_CLOSED='+blocker,flush=True)
        traceback.print_exc()
    finally:
        if temporary is not None:
            try:
                shutil.rmtree(temporary)
                clean=not temporary.exists()
            except Exception as e:
                clean=False;print('CLEANUP_ERROR='+repr(e),flush=True)
        if not clean:rc=1
        print('=== SEND BACK ===',flush=True)
        print('PHASE='+PHASE_NAME,flush=True)
        print('SOURCE_PINS='+('PASS_POST_MECHANICS' if post else 'PASS_PRE_ONLY' if source_ok else 'FAIL'),flush=True)
        print('HANDOFF_MANIFEST='+('PASS' if bundle_ok else 'FAIL'),flush=True)
        print('MECHANICAL_STATUS='+('PASS' if tested and pilot_ok else 'NOT_COMPLETE'),flush=True)
        print('TESTS='+('19/19_PASS' if tested else 'NOT_COMPLETE'),flush=True)
        for item in retained:print(item,flush=True)
        print('TRAINING_STATUS=NONE',flush=True)
        print('NEW_PARAMETERS=0',flush=True)
        print('PROSPECTIVE_BANK_STATUS=NOT_OPENED_NO_NEW_BANK',flush=True)
        print('EVALUATION_COMPLETED=False',flush=True)
        print('SCIENTIFIC_DISPOSITION='+('C2C_PROBE_PAIR_DECISION_VALUE_MECHANICS_ONLY' if post else 'NOT_COMPLETE'),flush=True)
        print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
        print('PERSISTENT_SOURCE='+str(INSTALL),flush=True)
        print('PERSISTENT_SOURCE_SHA256='+(sha(INSTALL/'MANIFEST.sha256') if installed and (INSTALL/'MANIFEST.sha256').is_file() else 'NOT_INSTALLED'),flush=True)
        print('PERSISTENT_INSTALLATION='+('VERIFIED' if post else 'NOT_POST_VERIFIED'),flush=True)
        print('FILES_ADDED=4_SOURCE_MEMBERS_1_MANIFEST',flush=True)
        print('FILES_MODIFIED=0_EXISTING_SOURCE_FILES',flush=True)
        print('RUNTIME_STORAGE=/dev/shm',flush=True)
        print('RUNTIME_CLEANUP='+('PASS' if clean else 'FAIL'),flush=True)
        print('INFERENCE_NVME_WRITES=NONE_NO_INFERENCE_EXECUTED',flush=True)
        if blocker:print('BLOCKER='+blocker,flush=True)
        print('EXIT_STATUS='+str(rc),flush=True)
    return rc

if __name__=='__main__':sys.exit(main())
