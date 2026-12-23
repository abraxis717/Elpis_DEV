#!/usr/bin/env python3
"""R11J: output and functional conservation against the R10 commit's own reference sessions.

    python -B tools/conservation_study.py          # -> evidence/R11/output_conservation.json

Reference sessions run in a child interpreter that imports every Elpis package
from a checkout of the R10 commit; the R11 swarm (segmented storage, accelerated
recurrence, split hops, deferred accounting) runs here on the same scripts.
Compared bit for bit: bytes, logits, routes, evidence paths, final recurrent
state, revision counters, and the parameters before and after.

* ``unchanged``     every configuration, mixed policies, observations, evictions and temporal
                    publications, teacher-forced and autoregressive, without seal() (R10's was defective);
* ``long``          long autoregressive horizons (4096 direct steps, 1500 mixed steps);
* ``near_ties``     duplicated pages and zeroed output weights (every retrieval score and logit tied);
* ``seal``          scripts with seal(): every difference must follow a seal in that drone's history
                    (the R11A correction) and the swarm must equal the current corrected reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R10_COMMIT = '66e0c0494eff996288e8efd54ef2c8f36092d9c1'
PATHS = ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')
QUALIFICATION = [str(ROOT / 'qualification' / 'suites'), str(ROOT / 'qualification')]

CASES = {
    # name: (config, drones, steps, script options, spec options, teacher)
    'unchanged/core': ('core', 8, 150, {}, {}, False),
    'unchanged/evidence': ('evidence', 6, 100, {}, {}, False),
    'unchanged/full': ('full', 6, 100, {}, {}, False),
    'unchanged/experts': ('experts', 6, 80, {}, {}, False),
    'unchanged/teacher_forced': ('full', 4, 100, {'teacher': True}, {}, True),
    'long/direct_4096': ('core', 4, 4096, {'policies': ('direct',), 'observe_every': 0, 'evict': False}, {}, False),
    'long/mixed_1500': ('full', 3, 1500, {'observe_every': 11}, {}, False),
    'near_ties/duplicate_pages': ('full', 4, 80, {}, {'duplicates': True}, False),
    'near_ties/tied_logits': ('core', 4, 80, {'ties': True}, {}, False),
}


def cases_to_run(names):
    return {k: v for k, v in CASES.items() if not names or k in names}


def build(case, seal: bool):
    """Specs and scripts of a case (identical in the child and the parent)."""
    sys.path[:0] = QUALIFICATION
    import q10_swarm as q
    config, drones, steps, script, spec, teacher = case
    specs = q.build_specs(drones, contexts=2)
    if spec.get('duplicates'):
        import torch
        out = []
        for i, (ctx, _, seed) in enumerate(specs):
            dup = ctx.clone()
            dup[1::2] = dup[0::2]                              # every page appears twice
            out.append((dup, dup.reshape(-1)[:(16, 40, 64)[i % 3]], seed))
            assert torch.equal(dup[0], dup[1])
        specs = out
    kwargs = {k: v for k, v in script.items() if k != 'ties'}
    scripts = [q.make_script(i, steps, **kwargs) for i in range(drones)]
    if not seal:
        scripts = [[op for op in s if op[0] != 'seal'] for s in scripts]
    return q, config, specs, scripts


def parameters_digest(tower) -> str:
    h = hashlib.sha256()
    for name, p in sorted(tower.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def final_state(session) -> dict:
    s = session._s
    return {'h': session._h, 'cells': list(s.cells), 'tails': list(s.tails), 'history': getattr(s, 'history', None),
            'position': session.position, 'recent': bytes(session.recent), 'revisions': session.revisions()}


def emit(out: str, names: list, seal: bool, threads: int) -> int:
    """Child: R10 reference sessions (packages from PYTHONPATH)."""
    import torch

    import elpis_unified
    torch.set_num_threads(threads)
    result = {'sources': str(Path(elpis_unified.__file__).resolve().parents[2]), 'cases': {}}
    for name, case in cases_to_run(names).items():
        q, config, specs, scripts = build(case, seal)
        ties = case[3].get('ties', False)
        rows = []
        for i in range(case[1]):
            reference = q.Reference(q.configs()[config], specs[i][0], specs[i][1], specs[i][2], ties=ties)
            reference.run(scripts[i])
            rows.append((reference.log, final_state(reference.session),
                         parameters_digest(reference.session.model)))
        result['cases'][name] = rows
    torch.save(result, out)
    return 0


def reference_from_r10(tree: Path, names: list, seal: bool, threads: int) -> dict:
    import torch
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(tree / p) for p in PATHS), PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / 'reference.pt')
        subprocess.run([sys.executable, '-B', __file__, '--emit', path, '--cases', ','.join(names),
                        '--threads', str(threads), *(['--seal'] if seal else [])], env=env, check=True, cwd=tmp,
                       timeout=3600)
        result = torch.load(path, weights_only=False)
    assert Path(result['sources']) == tree.resolve(), f"child imported {result['sources']}"
    return result['cases']


def compare_case(q, swarm, logs, expected_rows, digest_before: str) -> dict:
    import torch
    problems, actions, error = [], 0, 0.0
    top1 = 0
    for i, (expected_log, expected, _) in enumerate(expected_rows):
        if len(expected_log) != len(logs[i]):
            problems.append(f'drone {i}: {len(logs[i])} events, expected {len(expected_log)}')
        for k, (a, b) in enumerate(zip(expected_log, logs[i])):
            if a[0] != 'act':
                if a != b:
                    problems.append(f'drone {i} op {k} {a[0]}: {b[1]} expected {a[1]}')
                continue
            actions += 1
            top1 += int(a[3].argmax() == b[3].argmax())
            error = max(error, float((a[3] - b[3]).abs().max()))
            if (a[1], a[2], a[4]) != (b[1], b[2], b[4]) or not torch.equal(a[3], b[3]):
                problems.append(f'drone {i} op {k} act: byte/route/path {b[1], b[2], b[4]} expected {a[1], a[2], a[4]}')
        got = final_state(swarm.session(i))
        same = (torch.equal(got['h'], expected['h'])
                and all(torch.equal(x, y) for x, y in zip(got['cells'] + got['tails'],
                                                          expected['cells'] + expected['tails']))
                and (expected['history'] is None or torch.equal(got['history'], expected['history']))
                and (got['position'], got['recent'], got['revisions'])
                == (expected['position'], expected['recent'], expected['revisions']))
        if not same:
            problems.append(f'drone {i}: final state or revisions differ')
    state_error = 0.0
    for i, (_, expected, _) in enumerate(expected_rows):
        state_error = max(state_error, float((swarm.session(i)._h - expected['h']).abs().max()),
                          float((swarm.session(i)._s.cells[0] - expected['cells'][0]).abs().max()))
    after = parameters_digest(swarm.runtime.tower)
    return {'compared_actions': actions, 'top1_agreement': top1 / max(actions, 1), 'max_abs_logit_error': error,
            'max_recurrent_state_error': state_error, 'parameters_unchanged': after == digest_before,
            'parameters_equal_reference': all(row[2] == digest_before for row in expected_rows),
            'problems': problems[:12], 'equal': not problems and after == digest_before}


def run_case(name, case, expected_rows, threads: int, seal: bool = False) -> dict:
    import torch
    torch.set_num_threads(threads)
    q, config, specs, scripts = build(case, seal)
    tower = q.frozen(q.configs()[config], ties=case[3].get('ties', False))
    digest = parameters_digest(tower)
    swarm = q.SwarmDrones(tower, specs)
    logs = swarm.run(scripts)
    out = compare_case(q, swarm, logs, expected_rows, digest)
    out['threads'] = threads
    swarm.runtime.close()
    return out


def seal_classification(name, case, r10_rows, threads: int) -> dict:
    """With seals: the swarm equals the current corrected reference; every difference from R10 follows a seal."""
    import torch
    torch.set_num_threads(threads)
    q, config, specs, scripts = build(case, True)
    current = []
    for i in range(case[1]):
        reference = q.Reference(q.configs()[config], specs[i][0], specs[i][1], specs[i][2])
        reference.run(scripts[i])
        current.append((reference.log, final_state(reference.session), parameters_digest(reference.session.model)))
    tower = q.frozen(q.configs()[config])
    swarm = q.SwarmDrones(tower, specs)
    logs = swarm.run(scripts)
    against_current = compare_case(q, swarm, logs, current, parameters_digest(tower))
    differences, unexplained = 0, []
    for i, (expected_log, _, _) in enumerate(r10_rows):
        sealed_at = None
        acts = 0
        for op in scripts[i]:                                    # the log index of the first event after a seal
            if op[0] == 'seal':
                sealed_at = acts
                break
            if op[0] in ('act', 'observe', 'evict'):
                acts += 1
        for k, (a, b) in enumerate(zip(expected_log, logs[i])):
            same = a == b if a[0] != 'act' else (a[1], a[2], a[4]) == (b[1], b[2], b[4]) and torch.equal(a[3], b[3])
            if not same:
                differences += 1
                if sealed_at is None or k < sealed_at:
                    unexplained.append(f'drone {i} event {k}')
    swarm.runtime.close()
    return {'threads': threads, 'differences_from_r10': differences, 'unexplained_differences': unexplained[:8],
            'equals_corrected_reference': against_current['equal'], 'problems': against_current['problems'][:6]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--emit', default=None, help='internal: write R10 reference results (child)')
    parser.add_argument('--cases', default='')
    parser.add_argument('--seal', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--start', default=None)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'output_conservation.json'))
    args = parser.parse_args(argv)
    names = [n for n in args.cases.split(',') if n]
    if args.emit:
        return emit(args.emit, names, args.seal, args.threads)
    sys.path[:0] = [str(ROOT / p) for p in PATHS] + [str(ROOT / 'qualification')]
    from harness import environment, git_head
    repository = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], capture_output=True,
                                text=True, check=True).stdout.strip()
    report = {'schema': 'elpis-conservation/1', 'environment': environment(), 'git': git_head(),
              'r10_commit': R10_COMMIT, 'cases': {}}
    with tempfile.TemporaryDirectory() as tmp:
        start = Path(args.start) if args.start else Path(tmp) / 'r10' / ROOT.name
        if not args.start:
            subprocess.run(['git', '-C', repository, 'worktree', 'add', '--detach', str(Path(tmp) / 'r10'),
                            R10_COMMIT], check=True, capture_output=True)
        try:
            for threads in (4, 1):
                selected = [k for k in cases_to_run(names)
                            if threads == 4 or k.startswith(('unchanged/full', 'unchanged/core', 'near_ties'))]
                reference = reference_from_r10(start, selected, False, threads)
                for name in selected:
                    row = run_case(name, CASES[name], reference[name], threads)
                    report['cases'][f'{name}@{threads}t'] = row
                    print(json.dumps({'case': name, 'threads': threads, 'equal': row['equal'],
                                      'actions': row['compared_actions']}), flush=True)
            sealed = ['unchanged/full', 'unchanged/evidence']
            reference = reference_from_r10(start, sealed, True, 4)
            report['seal'] = {name: seal_classification(name, CASES[name], reference[name], 4) for name in sealed}
            print(json.dumps({'seal': {k: (v['differences_from_r10'], v['equals_corrected_reference'],
                                           len(v['unexplained_differences'])) for k, v in report['seal'].items()}}),
                  flush=True)
        finally:
            if not args.start:
                subprocess.run(['git', '-C', repository, 'worktree', 'remove', '--force', str(Path(tmp) / 'r10')],
                               capture_output=True)
    cases = report['cases'].values()
    report['summary'] = {
        'compared_actions': sum(c['compared_actions'] for c in cases),
        'equal': all(c['equal'] for c in cases),
        'max_abs_logit_error': max(c['max_abs_logit_error'] for c in cases),
        'max_recurrent_state_error': max(c['max_recurrent_state_error'] for c in cases),
        'top1_agreement': min(c['top1_agreement'] for c in cases),
        'seal_differences_explained': all(not v['unexplained_differences'] and v['equals_corrected_reference']
                                          for v in report['seal'].values()),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report['summary']))
    return 0 if report['summary']['equal'] and report['summary']['seal_differences_explained'] else 1


if __name__ == '__main__':
    sys.exit(main())
