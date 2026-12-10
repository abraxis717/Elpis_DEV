"""Read-only AST inventory of cryptographically verified R20L frozen authority.

Never imports or executes R20L. The inventory is an API discovery aid, NOT a
working R20C/R20J adapter, model parity test or scientific result.
"""
from __future__ import annotations
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile
from .source_probe import inspect_parent, PARENT_NAME

FILES={
 'frozen_src/r20c_core.py': ['*'],
 'frozen_src/r20c_data.py': ['*'],
 'frozen_src/r20c_experiment.py': ['train','digest','*'],
 'frozen_src/r20j_env.py': ['Scene','Source','posterior','pair_heuristic'],
 'frozen_src/r20j_policy.py': ['ReadScorer','belief_input','public_belief_state','encode','action'],
 'frozen_src/r20j_experiment.py': ['train','evaluate','_episode','_batch_update'],
 'frozen_src/r20k_dominance.py': ['future_support_feasible','proposed_move','rollout'],
 'src/r20l_consistent.py': ['feasible_mask','joint_move','collect_episode','backup_values','batch_update','learn_one'],
}


def brief(value: str, limit: int = 240) -> str:
    return value if len(value)<=limit else value[:limit]+'...[TRUNCATED]'


def selected_functions(source: str, filename: str) -> list[dict]:
    """Summarize exact AST signatures/return expressions/calls without eval."""
    tree=ast.parse(source,filename=filename)
    entries=[]
    wanted=FILES[filename]
    for top in tree.body:
        if isinstance(top,(ast.FunctionDef,ast.AsyncFunctionDef)):
            nodes=[(top.name,top)]
        elif isinstance(top,ast.ClassDef):
            if top.name not in wanted and '*' not in wanted:
                continue
            entries.append({'name':top.name, 'kind':'class',
                            'line':top.lineno,
                            'fields':[n.target.id for n in top.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name)][:20]})
            nodes=[(top.name+'.'+n.name,n) for n in top.body
                   if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
        else:
            continue
        for name,node in nodes:
            if name.split('.')[0] not in wanted and '*' not in wanted:
                continue
            calls=set()
            returns=[]
            for expr in ast.walk(node):
                if isinstance(expr,ast.Call):
                    func=expr.func
                    if isinstance(func,ast.Name):call=func.id
                    elif isinstance(func,ast.Attribute):call=ast.unparse(func)
                    else:continue
                    if len(call)<=90:calls.add(call)
                elif isinstance(expr,ast.Return):
                    returns.append(brief(ast.unparse(expr.value) if expr.value else 'None',180))
            entries.append({'name':name,'kind':'fn','line':node.lineno,
                            'args':brief(ast.unparse(node.args),360),
                            'returns':returns[:4], 'calls':sorted(calls)[:28]})
    return entries


def inspect_seam(path: str) -> dict:
    parent=inspect_parent(path)
    zip_bytes=Path(path).read_bytes()
    zf=zipfile.ZipFile(io.BytesIO(zip_bytes))
    all_names=set(zf.namelist())
    if not set(FILES).issubset(all_names):
        raise ValueError('R20L lacks expected source seam members')
    files=[]
    for filename in FILES:
        raw=zf.read(filename)
        source=raw.decode('utf8')
        files.append({'file':filename,'sha256':hashlib.sha256(raw).hexdigest(),
                      'selected':selected_functions(source,filename)})
    return {'parent_sha256':parent['parent_sha256'],
            'parent_members':parent['parent_members'],
            'files':files,'execution':'NO_IMPORT_NO_NATIVE_ADAPTER'}


def compact_report(report: dict) -> str:
    lines=[]
    lines.append('NATIVE_PARENT_SHA256='+report['parent_sha256'])
    lines.append('NATIVE_SEAM_FILES='+str(len(report['files'])))
    for f in report['files']:
        lines.append('SEAM_SOURCE='+f['file']+' SHA256='+f['sha256']+' SELECTED='+str(len(f['selected'])))
        for x in f['selected']:
            if x['kind']=='class':
                lines.append('SEAM_CLASS='+json.dumps({'file':f['file'],**x},separators=(',',':')))
            else:
                lines.append('SEAM_API='+json.dumps({'file':f['file'],**x},separators=(',',':')))
    lines.append('NATIVE_POLICY_ADAPTER=NOT_IMPLEMENTED')
    lines.append('NATIVE_SEAM_AUDIT=VERIFIED_SOURCE_AST_ONLY')
    return '\n'.join(lines)


def main() -> None:
    path=os.environ.get('ELPIS_R20L_ARCHIVE',
                        '/mnt/primesauce/Downloads/'+PARENT_NAME)
    print(compact_report(inspect_seam(path)))

if __name__=='__main__':main()
