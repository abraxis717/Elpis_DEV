#!/usr/bin/env python3
"""R20N0AO: immutable minimal delta, strict ancestry, one-shot C2c probe-complementarity diagnostic."""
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

PHASE='R20N0AO'
ROOT=Path('/mnt/primesauce/RALPH/research/R20N0')
INSTALL=ROOT/'phases'/PHASE
LEDGER=ROOT/'experiment_registry'/'R20N0AO_R1_BANK_RESERVED.json'
BUNDLE=Path(__file__).resolve().parent
FILES=('install_and_run.py','protocol.json','src/n0ao_probe_complementarity_audit.py','tests/test_n0ao.py')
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
 'phases/R20N0AN/MANIFEST.sha256': ('f026513511ab1c1576c6a630f56de1ee78b740185fa49fb59a6dc36af1795405', 4)}
REQUIRED={'phases/R20N0AG/src/n0ag_latent_partition_reference.py': 'n0ag_latent_partition_reference.py',
 'phases/R20N0AJ/src/n0aj_calibration_anchor_reference.py': 'n0aj_calibration_anchor_reference.py',
 'phases/R20N0AK/src/n0ak_calibration_value_diagnostic.py': 'n0ak_calibration_value_diagnostic.py',
 'phases/R20N0AL/src/n0al_probe_frontier.py': 'n0al_probe_frontier.py',
 'phases/R20N0AM/src/n0am_task_relevance.py': 'n0am_task_relevance.py',
 'phases/R20N0AN/src/n0an_probe_value_attribution.py': 'n0an_probe_value_attribution.py'}
SAVED=('C2C_PROBE_COMPLEMENTARITY_SUMMARY ','SCIENTIFIC_DISPOSITION=','NATIVE_ELPIS=','EVALUATION_EXIT_STATUS=')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1<<18),b''):h.update(block)
    return h.hexdigest()


def regular(path,base):
    relative=path.relative_to(base)
    cur=base
    for part in relative.parts:
        cur=cur/part
        if cur.is_symlink():raise RuntimeError('source contains symlink: '+str(cur))
    if not path.is_file():raise RuntimeError('missing source: '+str(path))


def manifest(path,expected=None,count=None):
    regular(path,ROOT if path.is_relative_to(ROOT) else path.parent)
    if expected and sha(path)!=expected:raise RuntimeError('frozen parent manifest SHA mismatch: '+str(path))
    records={}
    for line in path.read_text('utf8').splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'([0-9a-f]{64})  (.+)',line)
        if m is None:raise RuntimeError('invalid manifest entry: '+str(path))
        digest,rel=m.groups();relative=Path(rel)
        if relative.is_absolute() or not relative.parts or any(s in ('','.','..') for s in relative.parts) or '\\' in rel or rel in records:
            raise RuntimeError('unsafe manifest path: '+rel)
        records[rel]=digest
        if len(records)>400:raise RuntimeError('manifest oversized')
    if count is not None and len(records)!=count:raise RuntimeError('manifest file-count mismatch: '+str(path))
    for rel,digest in records.items():
        file=path.parent/rel
        regular(file,ROOT if file.is_relative_to(ROOT) else path.parent)
        if sha(file)!=digest:raise RuntimeError('source integrity drift: '+str(file))
    return records


def verify_parents():
    print('[1/6] Verify frozen ancestry R20N0V..AN',flush=True)
    pins={}
    for rel,(digest,count) in PARENTS.items():
        path=ROOT/rel;pins[path.parent]=manifest(path,digest,count)
        print('PARENT_PASS='+rel,flush=True)
    for rel in REQUIRED:
        path=ROOT/rel
        if not any(path.is_relative_to(p) and str(path.relative_to(p)) in records for p,records in pins.items()):
            raise RuntimeError('dependency is not listed in frozen source manifest: '+rel)
    return True


def verify_bundle():
    print('[2/6] Verify exact phase delta',flush=True)
    records=manifest(BUNDLE/'MANIFEST.sha256',count=len(FILES))
    if set(records)!=set(FILES):raise RuntimeError('bundle source paths mismatch')
    return records


def install(records):
    print('[3/6] Install or verify immutable R20N0AO source',flush=True)
    if INSTALL.exists() or INSTALL.is_symlink():
        if INSTALL.is_symlink() or not INSTALL.is_dir():raise RuntimeError('phase installation collision')
        old=manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
        if old!=records or sha(INSTALL/'MANIFEST.sha256')!=sha(BUNDLE/'MANIFEST.sha256'):
            raise RuntimeError('existing frozen R20N0AO differs; refuse overwrite')
        print('PERSISTENT_INSTALLATION=VERIFIED_EXISTING',flush=True);return
    INSTALL.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.R20N0AO.stage.',dir=str(INSTALL.parent)))
    try:
        for rel in (*FILES,'MANIFEST.sha256'):
            target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BUNDLE/rel,target);target.chmod(0o444)
        if manifest(stage/'MANIFEST.sha256',count=len(FILES))!=records:
            raise RuntimeError('staged installation failed source parity')
        for item in sorted(stage.rglob('*'),key=lambda x:len(x.parts),reverse=True):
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
    manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
    print('PERSISTENT_INSTALLATION=VERIFIED_NEW',flush=True)


def copy_runtime(run):
    for source,rel in REQUIRED.items():
        dest=run/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/source,dest);dest.chmod(0o644)
    for source,rel in (('src/n0ao_probe_complementarity_audit.py','n0ao_probe_complementarity_audit.py'),
                       ('protocol.json','protocol.json'),('tests/test_n0ao.py','test_n0ao.py')):
        dest=run/rel;shutil.copyfile(INSTALL/source,dest);dest.chmod(0o644)


def stage(cmd,run,env,timeout,saved):
    command=['/usr/bin/timeout','--signal=TERM',str(timeout),*cmd]
    p=subprocess.Popen(command,cwd=run,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                       text=True,bufsize=1)
    seen=[]
    try:
        for line in p.stdout:
            line=line.rstrip('\n')
            seen.append(line)
            if line.startswith(SAVED):saved.append(line)
            else:print(line,flush=True)
        status=p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    if status!=0:raise RuntimeError('subprocess failed rc='+str(status)+' stage='+str(cmd[1:3]))
    return '\n'.join(seen)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('verify','mechanics','evaluate'),nargs='?',default='evaluate')
    mode=parser.parse_args().mode
    runtime=None;bundle=False;parents=False;installed=False;tested=False;pilot=False
    completed=False;post=False;clean=True;status=1;blocker=None;saved=[]
    try:
        verify_parents();parents=True
        records=verify_bundle();bundle=True
        if mode=='verify':
            print('READ_ONLY_VERIFICATION_PASS_NO_INSTALL_NO_BANK',flush=True)
            status=0
        else:
            install(records);installed=True
            if mode=='evaluate' and (LEDGER.exists() or LEDGER.is_symlink()):raise RuntimeError('bank already reserved/consumed, refuse rerun')
            if not Path('/dev/shm').is_dir():raise RuntimeError('/dev/shm unavailable')
            runtime=Path(tempfile.mkdtemp(prefix='ralph_r20n0ao_',dir='/dev/shm'))
            copy_runtime(runtime)
            env=os.environ.copy()
            env.update({'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1',
                'PYTHONNOUSERSITE':'1','PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1',
                'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1',
                'CUDA_VISIBLE_DEVICES':'','TMPDIR':str(runtime),'XDG_CACHE_HOME':str(runtime),
                'HOME':str(runtime),'MPLCONFIGDIR':str(runtime)})
            py=sys.executable
            print('[4/6] Run nonprospective suite',flush=True)
            test_output=stage([py,'-m','unittest','discover','-s',str(runtime),'-p','test_n0ao.py','-v'],
                  runtime,env,120,[])
            if 'Ran 18 tests' not in test_output or '\nOK' not in test_output:
                raise RuntimeError('collected test count or success banner mismatch')
            tested=True
            print('[5/6] Run independent nonprospective pilot',flush=True)
            pilot_lines=[]
            stage([py,'n0ao_probe_complementarity_audit.py','pilot'],runtime,env,120,pilot_lines)
            if 'SCIENTIFIC_DISPOSITION=PILOT_NONPROSPECTIVE' not in pilot_lines:
                raise RuntimeError('pilot completion banner missing')
            pilot=True
            verify_parents();manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
            if mode=='evaluate' and (LEDGER.exists() or LEDGER.is_symlink()):raise RuntimeError('bank consumed prior to EVAL_BEGIN')
            if not LEDGER.parent.is_dir() or LEDGER.parent.is_symlink():
                raise RuntimeError('trusted persistent experiment registry not present')
            if mode=='mechanics':
                verify_parents();manifest(INSTALL/'MANIFEST.sha256',count=len(FILES))
                post=True;status=0
                print('MECHANICS_ONLY_PASS_NO_BANK_OPENED',flush=True)
            else:
                print('[6/6] Start one-shot prospective C2c probe complementarity diagnostic',flush=True)
                stage([py,'n0ao_probe_complementarity_audit.py','evaluate','--bank-ticket',str(LEDGER)],
                      runtime,env,900,saved)
                if ('SCIENTIFIC_DISPOSITION=C2C_PROBE_COMPLEMENTARITY_VALUE_DIAGNOSTIC_ONLY' not in saved
                        or 'EVALUATION_EXIT_STATUS=0' not in saved
                        or not any(s.startswith('C2C_PROBE_COMPLEMENTARITY_SUMMARY ') for s in saved)):
                    raise RuntimeError('prospective completion evidence missing, bank consumed')
                completed=True
                verify_parents();manifest(INSTALL/'MANIFEST.sha256',count=len(FILES));post=True
                status=0
    except BaseException as exc:
        blocker=type(exc).__name__+': '+str(exc)
        print('RUNNER_ERROR='+blocker,flush=True)
        traceback.print_exc()
    finally:
        if runtime is not None:
            try:
                shutil.rmtree(runtime);clean=not runtime.exists()
            except BaseException as exc:
                clean=False;print('RUNTIME_CLEANUP_ERROR='+repr(exc),flush=True)
        print('=== SEND BACK ===',flush=True)
        print('PHASE=R20N0AO_C2C_PROBE_COMPLEMENTARITY_VALUE_DIAGNOSTIC_R1',flush=True)
        print('SOURCE_PINS='+('PASS_POST_EVAL' if completed and post else 'PASS_POST_MECHANICS' if post else 'PASS_PRE_EVAL_ONLY' if parents else 'FAIL'),flush=True)
        print('HANDOFF_MANIFEST='+('PASS' if bundle else 'FAIL'),flush=True)
        print('MECHANICAL_STATUS='+('PASS' if tested and pilot else 'NOT_RUN_OR_FAILED'),flush=True)
        print('TESTS='+('18/18_PASS' if tested else 'NOT_RUN_OR_FAILED'),flush=True)
        for line in saved:print(line,flush=True)
        print('TRAINING_STATUS=NO_TRAINING_NEW_PARAMETERS_0',flush=True)
        print('PROSPECTIVE_BANK_STATUS='+('CONSUMED_RESERVED' if LEDGER.exists() else 'NOT_OPENED'),flush=True)
        print('PROSPECTIVE_BANK_SEEDS=104322111,104322129,104322147',flush=True)
        print('EVALUATION_COMPLETED='+str(completed),flush=True)
        print('SCIENTIFIC_DISPOSITION='+('C2C_PROBE_COMPLEMENTARITY_VALUE_DIAGNOSTIC_ONLY' if completed else 'MECHANICS_ONLY_NO_PROSPECTIVE' if (post and mode=='mechanics') else 'NOT_COMPLETE'),flush=True)
        print('FROZEN_PROMOTION_GATES=NOT_APPLICABLE_DIAGNOSTIC_ONLY',flush=True)
        print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
        print('PERSISTENT_SOURCE='+str(INSTALL),flush=True)
        print('PERSISTENT_SOURCE_SHA256='+(sha(INSTALL/'MANIFEST.sha256') if installed and (INSTALL/'MANIFEST.sha256').is_file() else 'NOT_INSTALLED'),flush=True)
        print('PERSISTENT_INSTALLATION='+('VERIFIED' if post else 'NOT_VERIFIED_AFTER_EVALUATION'),flush=True)
        print('FILES_ADDED=4_SOURCE_MEMBERS_1_MANIFEST',flush=True)
        print('FILES_MODIFIED=0_EXISTING_SOURCE_FILES',flush=True)
        print('RUNTIME_STORAGE=/dev/shm',flush=True)
        print('RUNTIME_CLEANUP='+('PASS' if clean else 'FAIL'),flush=True)
        print('INFERENCE_NVME_WRITES=NONE_OFFLINE_BANK_REGISTRY_TICKET_ONLY',flush=True)
        if blocker:print('BLOCKER='+blocker,flush=True)
        if not clean:status=1
        print('EXIT_STATUS='+str(status),flush=True)
    return status

if __name__=='__main__':sys.exit(main())
