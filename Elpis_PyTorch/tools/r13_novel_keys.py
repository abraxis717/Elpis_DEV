#!/usr/bin/env python3
"""R13E post hoc diagnostics of the saved retrieval weights (evaluation only, no training).

Identities made of byte values that never occur in training, and which operand source the lookups choose.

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
SELECTION = {'unseen': {'unseen': True}, 'unseen_80_pages': {'unseen': True, 'distractors': 80},
             'unseen_256_pages': {'unseen': True, 'distractors': 256}, 'novel': {'unseen': 'novel'}}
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


def selection(tower, episodes: list) -> dict:
    """On scored identity queries: the operand source each lookup chose and whether it reached the gold page.
    A lookup of the exact identity bytes ranks its own page first (identities differ as byte multisets)."""
    import torch

    from elpis_unified.relational import evolution
    ext = tower.relational.config.extension
    first, second, spans = ext.sources(), ext.sources2(), ext.spans()
    n_ = {k: 0 for k in ('queries', 'exact_span', 'learned', 'page', 'page_given_exact', 'queries2', 'value',
                         'page2')}
    for ep in episodes:
        with torch.no_grad():
            trace = evolution.run(tower, ep, decisions='hard')
        for r, t in (ep.mask & (ep.gold[..., 0] >= 0)).nonzero().tolist():
            gold = int(ep.gold[r, t, 0])
            key = bytes(ep.pages[r, gold, 8:24].tolist()).rstrip(b'\0')
            if bytes(ep.x[r, t - len(key):t].tolist()) != key:
                raise SystemExit('a scored query does not follow its identity')
            chosen = first[int(trace.lookup[r, t].argmax())]
            exact = (1, len(key)) in spans and chosen == f'span1.{len(key)}'
            found = int(trace.index[r, t, 0]) == gold
            n_['queries'] += 1
            n_['exact_span'] += exact
            n_['learned'] += chosen == 'learned'
            n_['page'] += found
            n_['page_given_exact'] += exact and found
            if int(ep.gold[r, t, 1]) >= 0:
                n_['queries2'] += 1
                n_['value'] += second[int(trace.lookup2[r, t].argmax())] == 'value'
                n_['page2'] += int(trace.index[r, t, 1]) == int(ep.gold[r, t, 1])
    share = lambda a, b: None if not n_[b] else round(n_[a] / n_[b], 4)  # noqa: E731
    return {'queries': n_['queries'], 'exact_identity_span': share('exact_span', 'queries'),
            'learned_query_source': share('learned', 'queries'), 'gold_page_first_lookup': share('page', 'queries'),
            'gold_page_given_exact_span': share('page_given_exact', 'exact_span'), 'two_hop_queries': n_['queries2'],
            'value_field_source': share('value', 'queries2'), 'gold_page_second_lookup': share('page2', 'queries2')}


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

    import torch

    chosen = []
    for cfg in exp.studies(args.cost)['retrieval']:
        if cfg['name'].split('/')[0] != 'retrieval_operand':
            continue
        tower = r12.build_tower(cfg, cache)
        tower.relational.load_state_dict(torch.load(cache / cfg['save'], map_location='cpu', weights_only=True))
        entry = {'arm': 'retrieval_operand', 'seed': cfg['seed'], 'variants': {}}
        for name, options in SELECTION.items():
            episodes = exp.heldout_sets(cfg['seed'] + 1, ['operand_lookup'], {'operand_lookup': options})
            entry['variants'][name] = selection(tower, episodes['operand_lookup'])
        chosen.append(entry)
        print(json.dumps(entry), flush=True)

    tower = r12.build_tower(exp.studies(args.cost)['retrieval'][0], cache)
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
              'runs': out, 'selection': chosen}
    if len(out) != 7:                     # 3 learned-query, 3 operand, 1 gold-page weights
        raise SystemExit(f'expected 7 saved retrieval weights, evaluated {len(out)}')
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + '\n')
    print(f'{len(out)} runs -> {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
