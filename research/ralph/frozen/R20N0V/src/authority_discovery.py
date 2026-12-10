"""Bounded, read-only recovery of byte-authentic R20L source from project roots.

Never assumes Downloads or $HOME survives. Search is filename-directed with
strict CPU/entry/depth bounds; no archive is extracted and no project file is
created/changed. Results are *candidates*, authenticated before use.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import os
import json
from typing import Iterable

from .native_parent_bridge import PINS, source_map
from .pinned_source_tree import read_verified_tree
from .source_probe import PARENT_NAME, PARENT_SHA

PROJECT=Path('/mnt/primesauce')
DEFAULT_ROOTS=(
    PROJECT/'models/Elpis.MemT_DSV4Flash/PyTorch/DEV',
    PROJECT/'RALPH',
    PROJECT/'Elpis_Canon',
)
SKIP={'venvs','.venv','venv','.git','__pycache__','.cache',
      '.staging','site-packages','node_modules','datasets','data','checkpoints',
      'weights','tokenizers','runs','logs','evidence','snapshots'}
MAX_DIRS=12000
MAX_ENTRIES=50000
MAX_DEPTH=8


@dataclass(frozen=True)
class Discovery:
    candidates:tuple[tuple[str,str],...]
    traversed_dirs:int
    seen_entries:int
    truncated:bool
    searched_roots:tuple[str,...]
    rejected_candidates:int


def _authorized_root(path:Path, *, project:Path=PROJECT)->bool:
    pr=project.resolve(strict=False)
    cur=path.resolve(strict=False)
    if cur==pr or pr not in cur.parents:return False
    mailbox=pr/'Downloads'
    if cur==mailbox or mailbox in cur.parents:return False
    return True


def _verify_tree(root:Path, pins:dict[str,str])->bool:
    try:
        if root.is_symlink() or not root.is_dir():return False
        count=0
        for rel,expect in pins.items():
            target=root/rel
            if not target.is_file() or target.is_symlink():return False
            if any(p.is_symlink() for p in target.parents if p!=root and root in p.parents):return False
            s=target.stat()
            if s.st_size<1 or s.st_size>200000 or count+s.st_size>1000000:return False
            count+=s.st_size
            if hashlib.sha256(target.read_bytes()).hexdigest()!=expect:return False
        return True
    except (OSError,ValueError):return False


def scan_candidates(roots:Iterable[Path], *, project:Path=PROJECT,
                    pins:dict[str,str]|None=None, archive_name:str=PARENT_NAME,
                    archive_sha:str=PARENT_SHA, max_dirs:int=MAX_DIRS,
                    max_entries:int=MAX_ENTRIES,max_depth:int=MAX_DEPTH)->Discovery:
    """Return proven byte matches; tests may supply small synthetic source pins.

    Archive matches under a mock test root are checked by outer SHA only; native
    execution independently verifies full outer SHA and every member before import.
    """
    if any(type(v) is not int or v<1 for v in (max_dirs,max_entries,max_depth)):
        raise ValueError('invalid scan budget')
    if max_dirs>MAX_DIRS or max_entries>MAX_ENTRIES or max_depth>MAX_DEPTH:
        raise ValueError('scan exceeds hard resource cap')
    expected=PINS if pins is None else pins
    if len(expected)>16 or not expected:raise ValueError('invalid source pin set')
    matches:set[tuple[str,str]]=set()
    root_names=[];n_dirs=0;n_entries=0;truncated=False;rejected=0
    for base in roots:
        if not isinstance(base,Path):base=Path(base)
        if not base.is_absolute() or not _authorized_root(base,project=project):
            raise ValueError('scan root must be inside authorized project and outside Downloads')
        if base.is_symlink():raise ValueError('cannot scan symlinked authority root')
        root_names.append(str(base))
        if not base.is_dir():continue
        stack=[(base,0)]
        while stack:
            if n_dirs>=max_dirs or n_entries>=max_entries:
                truncated=True;break
            root,depth=stack.pop()
            n_dirs+=1
            try:
                # Bound the directory listing *before* sorting: scandir may
                # otherwise materialize an arbitrarily large single directory.
                entries=[]
                with os.scandir(root) as iterator:
                    for entry in iterator:
                        if len(entries)>=max_entries-n_entries:
                            truncated=True
                            break
                        entries.append(entry)
                entries.sort(key=lambda e:e.name)
            except (OSError,PermissionError):continue
            for e in entries:
                n_entries+=1
                if n_entries>max_entries:
                    truncated=True;break
                try:
                    if e.is_symlink():continue
                    if e.is_file(follow_symlinks=False):
                        if e.name=='r20l_consistent.py' and root.name=='src':
                            candidate=root.parent
                            if _verify_tree(candidate,expected):matches.add(('tree',str(candidate)))
                            else:rejected+=1
                        elif e.name==archive_name:
                            f=Path(e.path)
                            size=f.stat().st_size
                            if 0<size<=1000000 and hashlib.sha256(f.read_bytes()).hexdigest()==archive_sha:
                                matches.add(('archive',str(f)))
                            else:rejected+=1
                    elif e.is_dir(follow_symlinks=False) and depth<max_depth and e.name not in SKIP:
                        stack.append((Path(e.path),depth+1))
                except (OSError,PermissionError):continue
            if truncated:break
        if truncated:break
    return Discovery(tuple(sorted(matches)),n_dirs,n_entries,truncated,
                     tuple(root_names),rejected)


def find_verified_project_authority(*,roots=DEFAULT_ROOTS)->Discovery:
    """Verify candidates a second time with canonical native-source admission."""
    found=scan_candidates(roots)
    verified=[]
    for mode,path in found.candidates:
        if mode=='tree':
            read_verified_tree(path)  # all canonical hashes, no writes
        elif mode=='archive':
            source_map(path)  # outer SHA, all eight hashes, bounded ZIP
        else:raise AssertionError('unknown candidate')
        verified.append((mode,path))
    return Discovery(tuple(verified),found.traversed_dirs,found.seen_entries,
                     found.truncated,found.searched_roots,found.rejected_candidates)


def main():
    r=find_verified_project_authority()
    report=os.environ.get('ELPIS_AUTHORITY_REPORT','')
    if report:
        path=Path(report).resolve(strict=False)
        shm=Path('/dev/shm')
        if shm not in path.parents:raise ValueError('authority report must be volatile')
        path.write_text(json.dumps({'candidates':r.candidates,'dirs':r.traversed_dirs,
                'entries':r.seen_entries,'truncated':r.truncated,
                'rejected':r.rejected_candidates},sort_keys=True)+'\n')
    print(f'AUTHORITY_SEARCH_ROOTS={len(r.searched_roots)}',flush=True)
    print(f'AUTHORITY_SCAN_DIRS={r.traversed_dirs} ENTRIES={r.seen_entries} TRUNCATED={str(r.truncated).upper()}',flush=True)
    print(f'AUTHORITY_REJECTED_NEAR_MATCHES={r.rejected_candidates}',flush=True)
    print(f'AUTHORITY_MATCH_COUNT={len(r.candidates)}',flush=True)
    for kind,path in r.candidates:
        print(f'AUTHORITY_MATCH kind={kind} path={path}',flush=True)
    if r.truncated:print('AUTHORITY_DISCOVERY=INCOMPLETE_RESOURCE_BOUND',flush=True)
    elif len(r.candidates)==1:print('AUTHORITY_DISCOVERY=UNIQUE_AUTHENTIC_SOURCE',flush=True)
    elif r.candidates:print('AUTHORITY_DISCOVERY=AMBIGUOUS_MULTIPLE_AUTHENTIC_SOURCES',flush=True)
    else:print('AUTHORITY_DISCOVERY=NO_AUTHENTIC_SOURCE_FOUND',flush=True)

if __name__=='__main__':main()
