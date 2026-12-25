#!/usr/bin/env python3
"""R13G post hoc holdouts of the saved composition weights (evaluation only, no training; not a gate).

The study gates the never-trained ``recall_chain`` and unseen identities. This adds R12's never-trained
``register_chain`` (a register letter used as a pointer key) and the recall compositions at twice the trained
sequence length, so longer dependency horizons. ``recall_chain`` at the trained length is recomputed and must
reproduce the stored result exactly.

    python -B tools/r13_holdouts.py --cache DIR --out evidence/R13/runs/holdouts.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r13_experiments as exp  # noqa: E402

r12 = exp.r12
RUNS = ROOT / 'evidence' / 'R13' / 'runs'
ARMS = ('compose_learned', 'compose_predefined_plans', 'compose_fixed_sequence')
TRAINED_LENGTH = 32                          # fixtures.LENGTH, the length of every composition training episode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--runs', default=str(RUNS / 'composition.json'))
    parser.add_argument('--out', default=str(RUNS / 'holdouts.json'))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import elpis_unified
    if not Path(elpis_unified.__file__).resolve().is_relative_to(ROOT):
        raise SystemExit(f'elpis_unified imported from {elpis_unified.__file__}, not from this worktree')
    from harness import environment, git_head

    from elpis_unified.relational import fixtures
    if fixtures.LENGTH != TRAINED_LENGTH:
        raise SystemExit(f'the trained length is {fixtures.LENGTH}, not {TRAINED_LENGTH}')
    cache, head, out = Path(args.cache), git_head(), []
    variants = {'register_chain': {'register_chain': {}},
                'horizon_2x': {family: {'length': 2 * TRAINED_LENGTH}
                               for family in ('recall_lookup', 'update', 'recall_chain')}}
    for run in json.loads(Path(args.runs).read_text())['runs']:
        arm = run['config']['name'].split('/')[0]
        if arm not in ARMS or 'error' in run:
            continue
        cfg = copy.deepcopy(run['config'])
        cfg['load'] = cfg.pop('save')
        cfg['eval'] = {k: v for k, v in cfg.get('eval', {}).items() if k in ('ablate_always', 'routes_mode')}
        cfg['eval'] |= {'families': ['recall_chain'], 'variants': variants}
        result = exp.run(cfg, cache)
        entry = {'arm': arm, 'seed': cfg['seed'],
                 'weights_sha256': hashlib.sha256((cache / cfg['load']).read_bytes()).hexdigest(),
                 'reproduced': result['held_out_pooled']['recall_chain'] == run['held_out_pooled']['recall_chain'],
                 'frozen_unchanged': result['frozen']['unchanged'],
                 'recall_chain': result['held_out_pooled']['recall_chain']['accuracy'],
                 'variants': {name: {kind: value['accuracy'] for kind, value in result['variants'][name]['kinds'].items()}
                              for name in variants}}
        out.append(entry)
        print(json.dumps({k: entry[k] for k in ('arm', 'seed', 'reproduced', 'variants')}), flush=True)
    failed = [e for e in out if not (e['reproduced'] and e['frozen_unchanged'])]
    if len(out) != 3 * len(ARMS):
        raise SystemExit(f'expected {3 * len(ARMS)} runs, evaluated {len(out)}')
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'schema': 'elpis-r13-holdouts/1', 'post_hoc': True, 'environment': environment(),
                                'git': head, 'trained_length': TRAINED_LENGTH, 'runs': out}, indent=1) + '\n')
    print(f'{len(out)} runs, {len(failed)} not reproduced -> {path}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
