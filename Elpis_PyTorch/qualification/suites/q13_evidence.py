#!/usr/bin/env python3
"""R13: integrity of the committed study evidence (the results themselves are judged by tools/r13_report.py).

Every run without error and with unchanged frozen digests; studies from clean commits; the predeclared gates
committed before the code commit of every study they judge (the R13B calibration and reference runs, made
with the R12 code, are recorded separately); no weights among the evidence.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import ROOT, Suite, run_main  # noqa: E402

REFERENCE = 'reference'          # the unchanged R12 code at the R12 delivery commit


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, timeout=60)


def main() -> int:
    suite = Suite('q13_evidence', 'R13')
    r13 = ROOT / 'evidence' / 'R13'
    gates = r13 / 'predeclared_gates.json'
    suite.check(gates.is_file(), 'predeclared gates exist')
    gates_commit = git('log', '--diff-filter=A', '--format=%H', '--', str(gates)).stdout.split()
    suite.check(bool(gates_commit), 'predeclared gates are committed')
    gates_commit = gates_commit[-1] if gates_commit else ''
    studies = {}
    for path in sorted((r13 / 'runs').glob('*.json')):
        data = json.loads(path.read_text())
        if str(data.get('schema', '')).startswith('elpis-relational-study'):
            studies[path.stem] = data
    suite.metric('studies', {n: len(d['runs']) for n, d in studies.items()})
    suite.check(bool(studies), 'study runs are committed')
    for name, data in studies.items():
        errors = [r['config']['name'] for r in data['runs'] if 'error' in r]
        suite.check(not errors, f'{name}: every run completed', errors=errors[:4])
        unchanged = [r['config']['name'] for r in data['runs'] if 'error' not in r
                     and not r.get('frozen', {}).get('unchanged', True)]
        suite.check(not unchanged, f'{name}: frozen parameters and buffers unchanged in every run',
                    changed=unchanged[:4])
        commit = data['git']['commit']
        suite.check(not data['git']['dirty'], f'{name}: run from a clean tree', commit=commit)
        if name != REFERENCE and gates_commit:
            before = git('merge-base', '--is-ancestor', gates_commit, commit).returncode == 0
            suite.check(before, f'{name}: the gates were committed before the code commit of the study',
                        gates=gates_commit[:10], study=commit[:10])
    for path in sorted((r13 / 'runs').glob('*.json')):          # diagnostics, profile, swarm, post hoc runs
        data = json.loads(path.read_text())
        if path.stem in studies or 'git' not in data:
            continue
        suite.check(not data['git']['dirty'], f'{path.stem}: measured from a clean tree', commit=data['git']['commit'])
        if data.get('schema') == 'elpis-r13-novel-keys/1':
            suite.check(all(r['frozen_unchanged'] for r in data['runs']),
                        f'{path.stem}: frozen parameters and buffers unchanged in every run')
        if data.get('schema') == 'elpis-r13-holdouts/1':
            suite.check(all(r['reproduced'] and r['frozen_unchanged'] for r in data['runs']),
                        f'{path.stem}: every reloaded run reproduced its stored result, frozen unchanged')
        if data.get('schema') == 'elpis-r13-no-evidence/1':
            bad = [r for r in data['runs'] if 'error' in r or not r['frozen_unchanged'] or not r.get('reproduced', True)]
            suite.check(not bad, f'{path.stem}: every run completed, frozen unchanged, stored results reproduced',
                        bad=[f"{r.get('arm')}/{r.get('seed')}" for r in bad][:4])
        if data.get('schema') == 'elpis-r13-intervention-baselines/1':
            failed = [k for k, v in data['runs'].items() if not (v['reproduced'] and v['frozen_unchanged'])]
            suite.check(not failed, f'{path.stem}: every reloaded run reproduced its stored results, frozen '
                        'unchanged', failed=failed[:4])
    weights = [str(p.relative_to(ROOT)) for p in (ROOT / 'evidence').rglob('*') if p.suffix in ('.pt', '.pth', '.bin')]
    suite.check(not weights, 'no weights among the evidence', found=weights[:4])
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
