#!/usr/bin/env python3
"""R13G post hoc: remove resident evidence completely (not a gate).

The ``harp`` ablation zeroes the retrieved code, but retention reads the value bytes of the selected page
through its index, so both that ablation and the study's no-faculty control keep access to resident evidence.
Here the resident read returns no page at all (zero code, index -1). This evaluates the saved composition
weights with and without it on the same held-out episodes (the stored result must reproduce first), and
retrains the no-faculty control with it (a corrected control, seeds as the study).

    python -B tools/r13_no_evidence.py --cache DIR --runs <composition study json> \\
        --out evidence/R13/runs/no_evidence.json --workers 3
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r13_experiments as exp  # noqa: E402

r12 = exp.r12
RUNS = ROOT / 'evidence' / 'R13' / 'runs'
EVALUATED = ('compose_learned', 'compose_predefined_plans', 'compose_fixed_sequence')
CONTROL = 'compose_no_faculty_access'
KEPT = ('families', 'options', 'ablate_always', 'routes_mode')


def paths():
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import elpis_unified
    if not Path(elpis_unified.__file__).resolve().is_relative_to(ROOT):
        raise SystemExit(f'elpis_unified imported from {elpis_unified.__file__}, not from this worktree')


def remove_evidence():
    """Every resident read returns no page: nothing derived from a page or its index can carry evidence."""
    import torch

    from elpis_unified.relational import faculties as ops

    def no_read(s, values, codes, *, hard, temperature):
        return (codes.new_zeros(*s.shape[:2], codes.shape[-1]),
                torch.full(s.shape[:2], -1, dtype=torch.long, device=s.device))
    ops.read = no_read


def work(job: dict) -> dict:
    paths()
    cache, cfg = Path(job['cache']), job['cfg']
    if job['kind'] == 'train':                          # the corrected no-resident-evidence control
        remove_evidence()
        result = exp.run(cfg, cache)
        return {'kind': 'train', 'arm': CONTROL, 'seed': cfg['seed'], 'frozen_unchanged': result['frozen']['unchanged'],
                'held_out': {k: v['accuracy'] for k, v in result['held_out_pooled'].items()},
                'curve': result['training']['curve'], 'seconds': result['training']['seconds']}
    intact = exp.run(cfg, cache)
    remove_evidence()
    removed = exp.run(cfg, cache)
    return {'kind': 'eval', 'arm': cfg['name'].split('/')[0], 'seed': cfg['seed'],
            'weights_sha256': hashlib.sha256((cache / cfg['load']).read_bytes()).hexdigest(),
            'reproduced': intact['held_out_pooled'] == job['stored'], 'frozen_unchanged':
            intact['frozen']['unchanged'] and removed['frozen']['unchanged'],
            'intact': {k: v['accuracy'] for k, v in intact['held_out_pooled'].items()},
            'removed': {k: v['accuracy'] for k, v in removed['held_out_pooled'].items()}}


def jobs(cache: Path, runs: Path, cost: float) -> list:
    out = []
    for run in json.loads(runs.read_text())['runs']:
        arm = run['config']['name'].split('/')[0]
        if arm not in EVALUATED or 'error' in run:
            continue
        cfg = copy.deepcopy(run['config'])
        cfg['load'] = cfg.pop('save')
        cfg['eval'] = {k: v for k, v in cfg.get('eval', {}).items() if k in KEPT}
        out.append({'kind': 'eval', 'cache': str(cache), 'cfg': cfg, 'stored': run['held_out_pooled']})
    if len(out) != 3 * len(EVALUATED):
        raise SystemExit(f'expected {3 * len(EVALUATED)} finished runs to evaluate, found {len(out)}')
    for cfg in exp.studies(cost)['composition']:
        if cfg['name'].split('/')[0] != CONTROL:
            continue
        cfg = copy.deepcopy(cfg)
        cfg['save'] = f"compose_no_resident_evidence-{cfg['seed']}.pt"
        cfg['eval'] = {k: v for k, v in cfg['eval'].items() if k in KEPT}
        out.append({'kind': 'train', 'cache': str(cache), 'cfg': cfg})
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--job', default=None)
    parser.add_argument('--cache', default=None)
    parser.add_argument('--runs', default=str(RUNS / 'composition.json'))
    parser.add_argument('--cost', type=float, default=0.05)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--out', default=str(RUNS / 'no_evidence.json'))
    args = parser.parse_args(argv)
    if args.job is not None:
        print(json.dumps(work(json.loads(args.job))))
        return 0
    paths()
    from harness import environment, git_head
    head, out = git_head(), []
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in r12.PATHS))

    def launch(job):
        proc = subprocess.run([sys.executable, '-B', __file__, '--job', json.dumps(job)], capture_output=True,
                              text=True, env=env, timeout=6 * 3600)
        if proc.returncode:
            return {'kind': job['kind'], 'name': job['cfg']['name'], 'error': (proc.stdout + proc.stderr)[-3000:]}
        return json.loads(proc.stdout.strip().splitlines()[-1])

    pending = jobs(Path(args.cache), Path(args.runs), args.cost)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for entry in concurrent.futures.as_completed([pool.submit(launch, job) for job in pending]):
            out.append(entry.result())
            path.write_text(json.dumps({'schema': 'elpis-r13-no-evidence/1', 'post_hoc': True,
                                        'environment': environment(), 'git': head, 'runs': out}, indent=1) + '\n')
            e = out[-1]
            print(json.dumps({k: e.get(k) for k in ('kind', 'arm', 'seed', 'reproduced', 'intact', 'removed',
                                                     'held_out', 'error')}), flush=True)
    failed = [e for e in out if 'error' in e or not e['frozen_unchanged'] or not e.get('reproduced', True)]
    print(f'{len(out)} jobs, {len(failed)} failed -> {path}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
