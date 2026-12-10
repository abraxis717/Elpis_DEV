#!/usr/bin/env python3
"""Read-only bounded source provenance survey. Does not authenticate R20L."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
from itertools import islice
from collections import deque
from pathlib import Path

ROOTS = (Path('/mnt/primesauce/RALPH'), Path('/mnt/primesauce/models/Elpis.MemT_DSV4Flash'))
SKIP = {'.git', '.venv', 'venv', '__pycache__', 'node_modules', 'site-packages',
        'experiment_registry', 'R20N0', 'checkpoints', 'checkpoint', 'weights',
        'cache', '.cache', 'logs', 'wandb', 'runs', 'datasets', 'data', '.staging'}
SUFFIXES = {'.py', '.rs', '.c', '.h', '.cpp', '.hpp', '.md', '.txt', '.json', '.toml', '.yaml', '.yml', '.sh'}
MAX_DIRS, MAX_FILES, MAX_READS, MAX_CANDIDATES = 3200, 20000, 2500, 48
MAX_DEPTH = 8
MAX_ENTRIES_PER_DIR = 4096
MAX_QUEUE = 8000
MAX_HITS = 256
MAX_FILE_BYTES = 512_000
MAX_SCAN_BYTES = 12_288


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(131072), b''):
            h.update(b)
    return h.hexdigest()


def is_regular_nosymlink(path: Path) -> bool:
    try:
        return path.is_file() and not path.is_symlink()
    except OSError:
        return False


def bounded_survey(roots=ROOTS, *, max_dirs=MAX_DIRS, max_files=MAX_FILES,
                   max_reads=MAX_READS, max_candidates=MAX_CANDIDATES):
    # Output contains metadata, hashes and short source snippets only. It is not native authority.
    counters = {'directories': 0, 'files': 0, 'text_examined': 0,
                'symlinks_skipped': 0, 'errors': 0, 'oversized_skipped': 0}
    warnings = []
    def warn(value):
        if value not in warnings and len(warnings)<30:
            warnings.append(value)
    candidates = []
    q = deque()
    for root in roots:
        root = Path(root)
        if root.is_symlink():
            warn('root_is_symlink:'+str(root));continue
        if root.is_dir():q.append((root,0,str(root)))
        else:warn('root_missing:'+str(root))
    while q:
        if counters['directories'] >= max_dirs or counters['files'] >= max_files:
            warn('directory_or_file_cap_reached');break
        folder,depth,which = q.popleft()
        counters['directories'] += 1
        try:
            with os.scandir(folder) as iterator:
                entries=list(islice(iterator,MAX_ENTRIES_PER_DIR+1))
                if len(entries)>MAX_ENTRIES_PER_DIR:
                    warn('directory_entry_cap_reached:'+str(folder))
                    entries=entries[:MAX_ENTRIES_PER_DIR]
                entries.sort(key=lambda v: (not ('r20l' in v.name.lower()), v.name))
        except OSError as e:
            counters['errors'] += 1
            warn('unreadable_dir:'+str(folder)+':'+type(e).__name__)
            continue
        priority=[];ordinary=[]
        for ent in entries:
            try:
                if ent.is_symlink():
                    counters['symlinks_skipped']+=1;continue
                if ent.is_dir(follow_symlinks=False):
                    if depth<MAX_DEPTH and ent.name not in SKIP and not ent.name.startswith('.'):
                        (priority if 'r20l' in ent.name.lower() else ordinary).append((Path(ent.path),depth+1,which))
                    continue
                if not ent.is_file(follow_symlinks=False):continue
                counters['files']+=1
                if counters['files']>max_files:
                    warn('directory_or_file_cap_reached');break
                path=Path(ent.path)
                if path.suffix.lower() not in SUFFIXES:continue
                st=ent.stat(follow_symlinks=False)
                if st.st_size>MAX_FILE_BYTES:
                    counters['oversized_skipped']+=1;continue
                in_path='r20l' in str(path).lower()
                inspect=(counters['text_examined']<max_reads)
                excerpt=''
                if inspect:
                    with path.open('rb') as f:excerpt=f.read(MAX_SCAN_BYTES).decode('utf-8','replace')
                    counters['text_examined']+=1
                matched=bool(re.search(r'(?i)\br20l\b|r20l[_-]',excerpt))
                if not(in_path or matched):continue
                score=(100 if in_path else 0)+(50 if matched else 0)
                if re.search(r'(?i)controller|inference|native|bridge|model|interface|expert|recurrent|runtime',path.name):score+=10
                excerpts=[]
                for index,line in enumerate(excerpt.splitlines(),1):
                    if len(excerpts)>=10:break
                    if re.search(r'(?i)r20l|native_ralph|class .*ralph|def .*ralph|fn .*ralph',line):
                        if re.search(r'(?i)password|api_key|secret\s*=|token\s*=',line):continue
                        excerpts.append({'line':index,'text':line[:180]})
                if len(candidates)>=MAX_HITS:
                    warn('candidate_hit_cap_reached')
                    continue
                candidates.append({'path':str(path),'root':which,'bytes':st.st_size,
                                   'sha256':digest(path),'score':score,'excerpts':excerpts,
                                   'scan_truncated':len(excerpt.encode('utf-8','replace'))>=MAX_SCAN_BYTES})
            except OSError as e:
                counters['errors']+=1
                warn('unreadable_file:'+ent.path+':'+type(e).__name__)
        for entry in reversed(priority):
            if len(q)>=MAX_QUEUE:
                warn('directory_queue_cap_reached');break
            q.appendleft(entry)
        for entry in ordinary:
            if len(q)>=MAX_QUEUE:
                warn('directory_queue_cap_reached');break
            q.append(entry)
    candidates=sorted(candidates,key=lambda x:(-x['score'],x['path']))
    if len(candidates)>max_candidates:warn('candidate_cap_reached')
    return {'schema':'R20N0AP_NATIVE_SEAM_DISCOVERY_R0',
            'authority_disposition':'UNVERIFIED_CANDIDATE_PATHS_NOT_AN_AUTHENTIC_R20L_PARENT',
            'search_roots':[str(x) for x in roots],
            'limits':{'max_dirs':max_dirs,'max_files':max_files,'max_reads':max_reads,'max_candidates':max_candidates,
                      'max_depth':MAX_DEPTH,'max_entries_per_dir':MAX_ENTRIES_PER_DIR,'max_queue':MAX_QUEUE,'max_hits':MAX_HITS,'max_file_bytes':MAX_FILE_BYTES,'max_scan_bytes':MAX_SCAN_BYTES},
            'counts':counters,'warnings':warnings[:30],
            'candidates':candidates[:max_candidates],
            'no_candidate_interpretation':'No result does not prove absence; scan may omit files or hit bounds.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    report=bounded_survey()
    dest=Path(a.output)
    if dest.is_symlink() or not dest.parent.is_dir() or not str(dest).startswith('/dev/shm/'):
        raise RuntimeError('output must be an ordinary /dev/shm path')
    with dest.open('x',encoding='utf-8') as f:
        json.dump(report,f,sort_keys=True,indent=2);f.write('\n')
    print('NATIVE_SOURCE_CENSUS_COUNTS='+json.dumps(report['counts'],sort_keys=True),flush=True)
    print('NATIVE_SOURCE_CANDIDATES='+str(len(report['candidates'])),flush=True)
    print('NATIVE_PARENT_AUTHENTICATED=FALSE_SOURCE_REVIEW_REQUIRED',flush=True)
    print('NATIVE_SOURCE_CENSUS_WARNINGS='+json.dumps(report['warnings']),flush=True)

if __name__=='__main__':main()
