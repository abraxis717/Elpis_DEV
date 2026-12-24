#!/usr/bin/env python3
"""R13E post hoc: identities made of byte values that never occur in training.

R12's unseen keys were single letters absent from training. R13's unseen pool is mostly new strings of
letters that do occur in training, so it does not test that condition. Here the identities are strings of
punctuation symbols, which occur in no training input. The saved retrieval weights are only evaluated;
nothing is trained. Not a predeclared gate.

    python -B tools/r13_novel_keys.py --cache DIR --out evidence/R13/runs/novel_keys.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r13_experiments as exp  # noqa: E402

r12 = exp.r12
NOVEL = b'#$%&()*+,-./;<>@[]^_`{|}~'          # 25 symbols outside every fixture alphabet
ARMS = ('retrieval_learned_query', 'retrieval_operand', 'retrieval_gold_pages')
LOOKUPS = ('relation:orient.lookup', 'relation:decide.lookup')


def novel_pool(length: int) -> tuple:
    return tuple(bytes(s) for s in itertools.product(NOVEL, repeat=length))


def training_bytes(families: list, count: int = 200) -> set:
    """Every input byte of the training families (their alphabets are fixed by the fixtures)."""
    from elpis_unified.relational import fixtures13
    seen: set = set()
    for family in families:
        for ep in fixtures13.heldout(family, 1, count):
            seen.update(ep.x.flatten().tolist())
    return seen


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--cost', type=float, default=0.05)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R13' / 'runs' / 'novel_keys.json'))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import elpis_unified
    if not Path(elpis_unified.__file__).resolve().is_relative_to(ROOT):
        raise SystemExit(f'elpis_unified imported from {elpis_unified.__file__}, not from this worktree')
    from harness import environment, git_head

    from elpis_unified.relational import fixtures13
    original = fixtures13.pool
    fixtures13.pool = lambda length, unseen: novel_pool(length) if unseen == 'novel' else original(length, unseen)
    seen = training_bytes(['operand_lookup', 'local'])
    if seen & set(NOVEL):
        raise SystemExit(f'novel symbols occur in training inputs: {sorted(seen & set(NOVEL))}')

    cache = Path(args.cache)
    head, out = git_head(), []
    variants = {'unseen': {'operand_lookup': {'unseen': True}},
                'novel': {'operand_lookup': {'unseen': 'novel'}},
                'novel_length1': {'operand_lookup': {'unseen': 'novel', 'lengths': [1]}}}
    for cfg in exp.studies(args.cost)['retrieval']:
        arm = cfg['name'].split('/')[0]
        if arm not in ARMS:
            continue
        cfg = copy.deepcopy(cfg)
        cfg['load'] = cfg.pop('save')
        lookups = LOOKUPS if arm == 'retrieval_operand' else ()
        cfg['eval'] = {'families': ['operand_lookup', 'local'], 'variants': variants,
                       'variant_interventions': {name: ['harp', 'apra', *lookups]
                                                 for name in ('novel', 'novel_length1')}}
        result = exp.run(cfg, cache)
        pick = lambda kinds: {k: kinds[k]['accuracy'] for k in ('operand1', 'operand2') if k in kinds}  # noqa: E731
        entry = {'arm': arm, 'seed': cfg['seed'],
                 'weights_sha256': hashlib.sha256((cache / cfg['load']).read_bytes()).hexdigest(),
                 'familiar': pick(result['held_out_pooled']),
                 'variants': {v: pick(x['kinds']) for v, x in result['variants'].items()},
                 'interventions': {v: {n: pick(k) for n, k in x.items()}
                                   for v, x in result['variant_interventions'].items()},
                 'frozen_unchanged': result['frozen']['unchanged']}
        out.append(entry)
        print(json.dumps({k: entry[k] for k in ('arm', 'seed', 'familiar', 'variants')}), flush=True)

    tower = r12.build_tower(exp.studies(args.cost)['retrieval'][0], cache)
    import torch

    from elpis_unified.relational import faculties as ops
    namespace = tower.relational.config.namespace.encode()
    identities = [s for length in (1, 2) for s in novel_pool(length)]
    with torch.no_grad():
        keys = ops.page_keys(tower, torch.stack([fixtures13.page(namespace, s, b'a') for s in identities]))
    _, inverse, counts = torch.unique((keys * 1e4).round(), dim=0, return_inverse=True, return_counts=True)
    report = {'schema': 'elpis-r13-novel-keys/1', 'post_hoc': True, 'environment': environment(), 'git': head,
              'symbols': NOVEL.decode(), 'training_input_bytes': len(seen),
              'collisions_length_1_2': {'identities': len(identities),
                                        'colliding_share': float((counts[inverse] > 1).float().mean())},
              'runs': out}
    if len(out) != 7:                     # 3 learned-query, 3 operand, 1 gold-page weights
        raise SystemExit(f'expected 7 saved retrieval weights, evaluated {len(out)}')
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + '\n')
    print(f'{len(out)} runs -> {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
