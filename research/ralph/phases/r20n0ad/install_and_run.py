#!/usr/bin/env python3
"""R20N0AD versioned installer + volatile diagnostic runner.

Install authority ONLY under /mnt/primesauce/RALPH/research/R20N0.
No model weights, outcome traces, caches or inference state are persisted.
"""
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

PHASE = 'R20N0AD'
ROOT = Path('/mnt/primesauce/RALPH/research/R20N0')
INSTALL = ROOT/'phases'/PHASE
LEDGER = ROOT/'experiment_registry'/'R20N0AD_BANK_RESERVED.json'
PYTHON = Path('/mnt/primesauce/models/Elpis.MemT_DSV4Flash/PyTorch/DEV/venvs/torch-2.9.1-cu128/bin/python')
PARENTS = {
 'frozen/R20N0V/SOURCE_SHA256.txt': ('73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc',281),
 'phases/R20N0W/MANIFEST.sha256': ('4b9af13c85d3f8becd7f4c409edf21556615370ff386b56b305199ba05565559',4),
 'phases/R20N0X/MANIFEST.sha256': ('ee5f478b174d1db5ba7b5a8156cb5d285d42f5554967c85cbc283936613945c7',5),
 'phases/R20N0Y/MANIFEST.sha256': ('31978fc96284b994ade0586231b728bcf9470e1b9924e166d685be8e686a1278',4),
 'phases/R20N0Z/MANIFEST.sha256': ('6a2edfdfd93c55d473a48e60a6974e59432df42cc7062887d677731134c6cf20',5),
 'phases/R20N0AA/MANIFEST.sha256': ('a5f8b549a9d5784126b78db03264cd698268c77d2edbb1d3fa9f906ca8e37c5a',5),
 'phases/R20N0AB/MANIFEST.sha256': ('ce2a70f87eb6c3c5cb86cd9c364d537dfcca05c530357d6e16abbc2a832bc8d5',4),
 'phases/R20N0AC/MANIFEST.sha256': ('85cf116086282248210b95c566e79b225549f9cf50a257a541f04dbb666e5370',4),
}
BUNDLE = Path(__file__).resolve().parent
FILES = ['install_and_run.py','protocol.json','src/n0ad_lookahead_cost_audit.py','tests/test_n0ad.py']
HISTORICAL_MODELS = ('172020dc9f7ac177e8564a92f3f469d5104cb1686966a02bb975aaf9d507edfd',)
SELECTED = {
 'frozen/R20N0V/src/__init__.py':'src/__init__.py',
 'frozen/R20N0V/src/voi_reference.py':'src/voi_reference.py',
 'frozen/R20N0V/src/n0v_independent_reference.py':'src/n0v_independent_reference.py',
 'phases/R20N0W/src/n0w_residual_ceiling.py':'n0w_residual_ceiling.py',
 'phases/R20N0X/src/n0x_public_residual_policy.py':'n0x_public_residual_policy.py',
 'phases/R20N0X/src/n0x_residual_training.py':'n0x_residual_training.py',
 'phases/R20N0Y/src/n0y_ood_myopic_audit.py':'n0y_ood_myopic_audit.py',
 'phases/R20N0Z/src/n0z_horizon_policy.py':'n0z_horizon_policy.py',
 'phases/R20N0Z/src/n0z_horizon_study.py':'n0z_horizon_study.py',
 'phases/R20N0AA/src/n0aa_public_last_read.py':'n0aa_public_last_read.py',
 'phases/R20N0AB/src/n0ab_last_read_study.py':'n0ab_last_read_study.py',
 'phases/R20N0AC/src/n0ac_root_regret_audit.py':'n0ac_root_regret_audit.py',
}
SCIENTIFIC_KEYS = ('LOOKAHEAD_SUMMARY ',
    'SCIENTIFIC_DISPOSITION=', 'NATIVE_ELPIS=', 'EVALUATION_EXIT_STATUS=',
    'HISTORICAL_ENSEMBLE_SHA256=')


def _sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<18),b''):
            h.update(block)
    return h.hexdigest()


def _verify_regular(path, base):
    if not path.is_file():
        raise RuntimeError('missing source member: '+str(path))
    try:
        relative=path.relative_to(base)
    except ValueError as ex:
        raise RuntimeError('path outside pin root') from ex
    cur=base
    for part in relative.parts:
        cur=cur/part
        if cur.is_symlink():
            raise RuntimeError('symbolic link rejected in source authority: '+str(cur))


def _read_manifest(manifest, expected_sha=None, expected_count=None):
    _verify_regular(manifest,manifest.parent)
    if expected_sha and _sha(manifest)!=expected_sha:
        raise RuntimeError('frozen manifest digest mismatch: '+str(manifest))
    entries={}
    for raw in manifest.read_text(encoding='utf-8').splitlines():
        if not raw.strip():continue
        match=re.fullmatch(r'([0-9a-f]{64})  (.+)',raw)
        if not match:raise RuntimeError('unrecognized manifest format: '+str(manifest))
        digest,path=match.groups()
        obj=Path(path)
        if obj.is_absolute() or not obj.parts or '..' in obj.parts or path in entries or '\\' in path or any(x in ('.','') for x in obj.parts):
            raise RuntimeError('manifest path invalid/duplicate: '+path)
        entries[path]=digest
        if len(entries)>400:raise RuntimeError('manifest has too many entries')
    if expected_count is not None and len(entries)!=expected_count:
        raise RuntimeError('manifest member cardinality mismatch: '+str(manifest))
    for rel,digest in entries.items():
        target=manifest.parent/rel
        _verify_regular(target,manifest.parent)
        if _sha(target)!=digest:
            raise RuntimeError('frozen manifest-listed source drift: '+str(target))
    return entries


def _verify_parent_source():
    print('[1/5] Verify seven parent authority manifests and all listed files',flush=True)
    pins={}
    for name,(digest,count) in PARENTS.items():
        manifest=ROOT/name
        ent=_read_manifest(manifest,digest,count)
        pins[manifest.parent]=ent
        print('PARENT_PASS',name,'members='+str(len(ent)),flush=True)
    for rel in SELECTED:
        found=False
        src=ROOT/rel
        if not src.is_file() or src.is_symlink():
            raise RuntimeError('required executable dependency unavailable: '+str(src))
        for base,entries in pins.items():
            try:sub=src.relative_to(base)
            except ValueError:continue
            if str(sub) in entries:
                found=True
                break
        if not found:
            raise RuntimeError('required source not listed by pinned parent: '+rel)
    return True


def _verify_bundle():
    print('[2/5] Verify R20N0AD handoff manifest',flush=True)
    entries=_read_manifest(BUNDLE/'MANIFEST.sha256',expected_count=len(FILES))
    if set(entries)!=set(FILES):
        raise RuntimeError('unexpected or missing phase payload')
    print('HANDOFF_FILES_VERIFIED='+str(len(entries)),flush=True)
    return entries


def _install_phase(entries):
    print('[3/5] Install new immutable R20N0AD delta',flush=True)
    if INSTALL.exists():
        if not INSTALL.is_dir() or INSTALL.is_symlink():
            raise RuntimeError('existing R20N0AD phase has unexpected type')
        actual=_read_manifest(INSTALL/'MANIFEST.sha256',expected_count=len(FILES))
        if actual != entries or _sha(INSTALL/'MANIFEST.sha256')!=_sha(BUNDLE/'MANIFEST.sha256'):
            raise RuntimeError('existing R20N0AD phase conflicts with submitted delta')
        print('PERSISTENT_INSTALLATION=VERIFIED_EXISTING_IDENTICAL',flush=True)
        return
    INSTALL.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.R20N0AD.stage.',dir=str(INSTALL.parent)))
    try:
        for rel in FILES+['MANIFEST.sha256']:
            source=BUNDLE/rel
            dest=stage/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
            dest.chmod(0o444)
        actual=_read_manifest(stage/'MANIFEST.sha256',expected_count=len(FILES))
        if actual != entries:
            raise RuntimeError('staged source mismatch')
        for folder in sorted(stage.rglob('*'),key=lambda p:len(p.parts),reverse=True):
            if folder.is_dir():folder.chmod(0o555)
        stage.chmod(0o555)
        if INSTALL.exists():
            raise RuntimeError('R20N0AD appeared during atomic installation; refused overwrite')
        stage.rename(INSTALL)
    finally:
        if stage.exists():
            stage.chmod(0o755)
            for folder in stage.rglob('*'):
                if folder.is_dir():folder.chmod(0o755)
            shutil.rmtree(stage)
    _read_manifest(INSTALL/'MANIFEST.sha256',expected_count=len(FILES))
    print('PERSISTENT_INSTALLATION=VERIFIED_NEW',flush=True)


def _populate_volatile(run):
    for relative,destination in SELECTED.items():
        dst=run/destination
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,dst)
        dst.chmod(0o644)
    for src,dst in (('src/n0ad_lookahead_cost_audit.py','n0ad_lookahead_cost_audit.py'),
                    ('tests/test_n0ad.py','tests/test_n0ad.py')):
        target=run/dst
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(INSTALL/src,target)
        target.chmod(0o644)


def _run_stage(cmd, run, env, seconds, saved):
    # Absolute POSIX timeout guards hangs while preserving foreground output.
    program=['/usr/bin/timeout','--signal=TERM',str(seconds),*cmd]
    proc=subprocess.Popen(program,cwd=str(run),env=env,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in proc.stdout:
        line=line.rstrip('\n')
        if line.startswith(SCIENTIFIC_KEYS):
            saved.append(line)
        elif line=='=== SEND BACK ===':
            continue
        else:
            print(line,flush=True)
    rc=proc.wait()
    if rc != 0:
        raise RuntimeError(f'phase subprocess exited with code {rc}: {cmd[-3:]}')
    return rc


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('mode',nargs='?',choices=('verify','evaluate'),default='evaluate')
    args=p.parse_args(argv)
    phase_source_ok=False; verified_after_run=False; eval_done=False; has_bank=False
    runtime_clean=False; science=[]; tmp=None
    exit_code=1; issue=None
    try:
        if _verify_parent_source() and _verify_bundle():
            if args.mode=='verify':
                print('READ_ONLY_VERIFICATION_PASS_NO_INSTALL_NO_BANK',flush=True)
                phase_source_ok=True;exit_code=0
            else:
                _install_phase(_read_manifest(BUNDLE/'MANIFEST.sha256',expected_count=len(FILES)))
                phase_source_ok=True
                if not PYTHON.is_file():raise RuntimeError('pinned historical Torch Python missing')
                if not Path('/dev/shm').is_dir():raise RuntimeError('/dev/shm unavailable')
                if LEDGER.exists():
                    raise RuntimeError('R20N0AD prospective bank already reserved/consumed; NEVER rerun')
                tmp=Path(tempfile.mkdtemp(prefix='ralph_r20n0ad_',dir='/dev/shm'))
                print('[4/5] Volatile mechanics and historical reconstruction/evaluation',flush=True)
                _populate_volatile(tmp)
                env=os.environ.copy()
                env.update({'PYTHONPATH':str(tmp),'PYTHONNOUSERSITE':'1',
                    'PYTHONDONTWRITEBYTECODE':'1','PYTHONHASHSEED':'0',
                    'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                    'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1',
                    'CUDA_VISIBLE_DEVICES':'','TMPDIR':str(tmp),
                    'XDG_CACHE_HOME':str(tmp)})
                _run_stage([str(PYTHON),'-m','unittest','discover',
                    '-s','tests','-p','test_n0ad.py','-v'],tmp,env,120,science)
                _run_stage([str(PYTHON),'n0ad_lookahead_cost_audit.py','pilot'],tmp,env,120,science)
                print('MECHANICAL_STATUS=PASS_NO_PROSPECTIVE_BANK',flush=True)
                print('BANK_TICKET_WRITTEN_ONLY_AFTER_HISTORICAL_SHA256_PARITY',flush=True)
                _run_stage([str(PYTHON),'n0ad_lookahead_cost_audit.py','evaluate',
                    '--bank-ticket',str(LEDGER)],tmp,env,1500,science)
                eval_done=True
                print('[5/5] Post-evaluation source verification',flush=True)
                _verify_parent_source()
                _read_manifest(INSTALL/'MANIFEST.sha256',expected_count=len(FILES))
                verified_after_run=True
                exit_code=0
    except BaseException as exc:
        issue=f'{type(exc).__name__}: {exc}'
        print('RUNNER_ERROR='+issue,flush=True)
        traceback.print_exc()
    finally:
        if tmp is not None:
            try:
                shutil.rmtree(tmp)
                runtime_clean=not tmp.exists()
            except BaseException as exc:
                print('CLEANUP_ERROR='+repr(exc),flush=True)
                runtime_clean=False
        else:
            runtime_clean=True
        has_bank=LEDGER.exists()
        print('=== SEND BACK ===',flush=True)
        print('PHASE=R20N0AD_COMPUTE_CONTROLLED_LOOKAHEAD_DIAGNOSTIC_R0',flush=True)
        print('SOURCE_PINS='+('PASS' if phase_source_ok else 'FAIL'),flush=True)
        print('HISTORICAL_ENSEMBLE_EXPECTED_SHA256='+HISTORICAL_MODELS[0],flush=True)
        for line in science:print(line,flush=True)
        print('PROSPECTIVE_BANK_STATUS='+('CONSUMED_RESERVED' if has_bank else 'UNOPENED'),flush=True)
        print('PROSPECTIVE_BANK_SEEDS=94201021,94201039,94201057',flush=True)
        print('PERSISTENT_SOURCE='+str(INSTALL),flush=True)
        print('PERSISTENT_SOURCE_SHA256='+(_sha(INSTALL/'MANIFEST.sha256') if INSTALL.is_dir() and (INSTALL/'MANIFEST.sha256').is_file() else 'NOT_INSTALLED'),flush=True)
        print('FILE_COUNTS=4_NEW_SOURCE_MEMBERS_1_MANIFEST',flush=True)
        print('RUNTIME_STORAGE=/dev/shm',flush=True)
        print('RUNTIME_CLEANUP='+('PASS' if runtime_clean else 'FAIL'),flush=True)
        print('INFERENCE_NVME_WRITES=NONE_OFFLINE_BANK_REGISTRY_TICKET_ONLY',flush=True)
        print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
        print('EVALUATION_COMPLETED='+str(eval_done),flush=True)
        print('TRAINING_STATUS='+('NO_NEW_TRAINING_FROZEN_50_PARAMETERS_RECONSTRUCTED' if eval_done else 'NO_NEW_TRAINING'),flush=True)
        print('FROZEN_PROMOTION_GATES=NOT_APPLICABLE_DIAGNOSTIC_ONLY',flush=True)
        print('PERSISTENT_INSTALLATION='+('VERIFIED' if verified_after_run else 'UNVERIFIED_OR_PRE_EVAL_ONLY'),flush=True)
        if issue:print('BLOCKER='+issue,flush=True)
        if not runtime_clean:exit_code=1
        print('EXIT_STATUS='+str(exit_code),flush=True)
    return exit_code

if __name__=='__main__':
    sys.exit(main())
