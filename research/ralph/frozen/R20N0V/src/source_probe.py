"""Fail-closed R20L authority checker and AST API inspector (no imports/evaluation)."""
from __future__ import annotations
import ast
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import zipfile

PARENT_NAME = 'ELPIS_R20L_STRUCTURAL_BELLMAN_FEASIBILITY_MASK_R0.zip'
PARENT_SHA = '95dc7d7d75e3a33b513aa05435c1a933a041cdb0a97f3c603f2dc90c241d9eec'
TARGETS = (
    'frozen_src/r20j_policy.py',
    'frozen_src/r20j_experiment.py',
    'frozen_src/r20j_env.py',
    'frozen_src/r20k_dominance.py',
    'src/r20l_consistent.py',
    'src/run_r20l.py',
)
MAX_ARCHIVE_BYTES = 1_000_000
MAX_TOTAL_UNCOMPRESSED_BYTES = 4_000_000


def inspect_parent(path: str) -> dict:
    p = Path(path)
    if not p.is_file() or p.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError('R20L parent missing or exceeds input bound')
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != PARENT_SHA:
        raise ValueError(f'R20L SHA mismatch: observed {sha}')
    zf = zipfile.ZipFile(io.BytesIO(raw))
    infos = zf.infolist()
    if len(infos) > 50 or sum(x.file_size for x in infos) > MAX_TOTAL_UNCOMPRESSED_BYTES:
        raise ValueError('R20L archive uncompressed size/member bound exceeded')
    for info in infos:
        pp = PurePosixPath(info.filename)
        if pp.is_absolute() or '..' in pp.parts or '\\' in info.filename:
            raise ValueError('unsafe parent archive path')
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError('symlink in source authority')
    names = {x.filename for x in infos}
    if len(names) != len(infos):
        raise ValueError('duplicate ZIP member')
    missing = [x for x in TARGETS if x not in names]
    if missing:
        raise ValueError(f'parent missing frozen source: {missing}')
    report = {'parent_sha256':sha,'parent_members':len(infos),'source':{}}
    for name in TARGETS:
        raw_source = zf.read(name)
        tree = ast.parse(raw_source.decode('utf8'), filename=name)
        defs=[]
        for obj in tree.body:
            if isinstance(obj,(ast.FunctionDef,ast.AsyncFunctionDef)):
                # argument names only; no untrusted execution
                args=[arg.arg for arg in obj.args.posonlyargs+obj.args.args+obj.args.kwonlyargs]
                defs.append({'fn':obj.name,'args':args,'line':obj.lineno})
            elif isinstance(obj,ast.ClassDef):
                methods=[]
                for sub in obj.body:
                    if isinstance(sub,(ast.FunctionDef,ast.AsyncFunctionDef)):
                        methods.append({'fn':sub.name,'args':[a.arg for a in sub.args.posonlyargs+sub.args.args+sub.args.kwonlyargs]})
                defs.append({'class':obj.name,'methods':methods})
        report['source'][name] = {'sha256':hashlib.sha256(raw_source).hexdigest(),
                                  'lines':raw_source.count(b'\n')+1,
                                  'symbols':defs}
    return report


def main():
    parent=os.environ.get('ELPIS_R20L_ARCHIVE','/mnt/primesauce/Downloads/'+PARENT_NAME)
    report=inspect_parent(parent)
    print('PARENT_SHA256='+report['parent_sha256'])
    print('PARENT_MEMBER_COUNT='+str(report['parent_members']))
    for name, r in report['source'].items():
        print('SOURCE='+name+' SHA256='+r['sha256']+' LINES='+str(r['lines']))
        print('API='+name+' '+json.dumps(r['symbols'],sort_keys=True,separators=(',',':')))
    print('PARENT_INTERFACE_STATUS=AST_INSPECTED_NOT_IMPORTED')

if __name__ == '__main__': main()
