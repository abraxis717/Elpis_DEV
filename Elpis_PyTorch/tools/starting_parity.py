#!/usr/bin/env python3
"""R10J: the swarm against the starting commit's own code (not only the current reference session).

    git worktree add /tmp/elpis-start 38aa74f
    python -B tools/starting_parity.py --start /tmp/elpis-start/Elpis_PyTorch     # -> evidence/R10/starting_parity.json

The reference sessions run in a child interpreter that imports every Elpis
package from the starting tree; the swarm runs here from the current tree on
the same specifications and operation scripts. Outputs, routes, evidence paths,
final recurrent state and revision counters must be equal bit for bit.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ('core', 'evidence', 'full', 'experts')
DRONES, STEPS = 6, 30


def plan():
    sys.path[:0] = [str(ROOT / 'qualification' / 'suites'), str(ROOT / 'qualification')]
    import q10_swarm
    specs = q10_swarm.build_specs(DRONES)
    scripts = [q10_swarm.make_script(i, STEPS) for i in range(DRONES)]
    return q10_swarm, specs, scripts


def final_state(session) -> dict:
    s = session._s
    return {'h': session._h, 'cells': list(s.cells), 'tails': list(s.tails), 'history': getattr(s, 'history', None),
            'position': session.position, 'recent': bytes(session.recent), 'revisions': session.revisions()}


def emit(out: str) -> int:
    import torch

    import elpis_unified
    q10, specs, scripts = plan()
    result = {'sources': str(Path(elpis_unified.__file__).resolve().parents[2])}
    for name in CONFIGS:
        config = q10.configs()[name]
        drones = []
        for i in range(DRONES):
            reference = q10.Reference(config, specs[i][0], specs[i][1], specs[i][2])
            reference.run(scripts[i])
            drones.append((reference.log, final_state(reference.session)))
        result[name] = drones
    torch.save(result, out)
    return 0


def compare(start: Path, out: Path) -> int:
    import torch
    q10, specs, scripts = plan()
    from harness import environment, git_head
    paths = os.pathsep.join(str(start / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src'))
    with tempfile.TemporaryDirectory() as tmp:
        reference_file = str(Path(tmp) / 'reference.pt')
        env = dict(os.environ, PYTHONPATH=paths, PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable, '-B', __file__, '--emit', reference_file], env=env, check=True, cwd=tmp)
        reference = torch.load(reference_file, weights_only=False)
    start_commit = subprocess.run(['git', '-C', str(start), 'rev-parse', 'HEAD'], capture_output=True,
                                  text=True).stdout.strip()
    assert Path(reference['sources']) == start.resolve(), f"child imported {reference['sources']}"
    report = {'start_commit': start_commit, 'reference_sources': reference['sources'], 'configs': {}}
    for name in CONFIGS:
        swarm = q10.SwarmDrones(q10.frozen(q10.configs()[name]), specs)
        logs = swarm.run(scripts)
        acts, problems, error = 0, [], 0.0
        for i, (expected_log, expected) in enumerate(reference[name]):
            for k, (a, b) in enumerate(zip(expected_log, logs[i])):
                if a[0] != 'act':
                    if a != b:
                        problems.append(f'drone {i} op {k} {a[0]}')
                    continue
                acts += 1
                error = max(error, float((a[3] - b[3]).abs().max()))
                if (a[1], a[2], a[4]) != (b[1], b[2], b[4]) or not torch.equal(a[3], b[3]):
                    problems.append(f'drone {i} op {k} act')
            got = final_state(swarm.session(i))
            same = (torch.equal(got['h'], expected['h'])
                    and all(torch.equal(x, y) for x, y in zip(got['cells'] + got['tails'],
                                                              expected['cells'] + expected['tails']))
                    and (expected['history'] is None or torch.equal(got['history'], expected['history']))
                    and (got['position'], got['recent'], got['revisions'])
                    == (expected['position'], expected['recent'], expected['revisions']))
            if not same or len(expected_log) != len(logs[i]):
                problems.append(f'drone {i} final state or length')
        report['configs'][name] = {'drones': DRONES, 'compared_actions': acts, 'max_logit_error': error,
                                   'problems': problems[:10], 'equal': not problems}
        swarm.runtime.close()
    report['equal'] = all(c['equal'] for c in report['configs'].values())
    report.update(environment=environment(), git=git_head())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({'equal': report['equal'], **{k: (v['compared_actions'], v['max_logit_error'])
                                                    for k, v in report['configs'].items()}}))
    return 0 if report['equal'] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--emit', help='internal: write reference results (child interpreter)')
    parser.add_argument('--start', type=Path, help='Elpis_PyTorch directory of the starting commit')
    parser.add_argument('--out', type=Path, default=ROOT / 'evidence' / 'R10' / 'starting_parity.json')
    args = parser.parse_args(argv)
    if args.emit:
        return emit(args.emit)
    if args.start is None:
        parser.error('--start is required')
    return compare(args.start, args.out)


if __name__ == '__main__':
    raise SystemExit(main())
