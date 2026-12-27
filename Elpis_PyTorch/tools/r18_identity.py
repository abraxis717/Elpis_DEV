"""R18J: which identity primitive helps the HARP query composer choose operands, familiar and fresh?

The composer's inputs are collected from the trained parent with operations, keys, memory and status supplied, then
only the composer (and the variant's identity module) trains on them, so upstream drift cannot enter. Every variant
starts from the parent's composer weights and sees the same batches. Held-out segment accuracy is reported
separately for each key segment and for familiar (A..X) and fresh identity bytes; the fresh ones never appear in
the training pool.

python -B tools/r18_identity.py --r13 DIR --base CHECKPOINT --seed 1 --out FILE [--steps 1500]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

from elpis_unified import TowerConfig, UnifiedTower                                        # noqa: E402
from elpis_unified.native import engine, tasks, train                                      # noqa: E402
from elpis_unified.native.interfaces import NativeConfig, attach                            # noqa: E402
from elpis_unified.native.r17 import R17Config                                              # noqa: E402
from elpis_unified.relational import RelationalConfig                                       # noqa: E402
from elpis_unified.si.attach import attach as attach18                                      # noqa: E402
from elpis_unified.si.identity import features                                              # noqa: E402

FRESH = tuple(range(0xC0, 0xC8)) + tuple(range(0xF1, 0x100))
FAMILIES = ('tchain', 'chase', 'equal', 'sum', 'shared', 'select', 'inverse', 'movedq', 'accum', 'multi')
RELATION = ('works', 'lives', 'owner', 'owned')
FIELDS = ('r', 'h0', 'attr', 'status', 'slots_hot', 'reads_hot', 'content', 'mask', 'valid', 'window', 'recall',
          'present', 'record', 'has', 'held', 'nslot', 'history', 'reads')


def build(seed: int, r13: Path, base: Path, identity: str):
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    tower.relational.load_state_dict(torch.load(r13 / f'compact_cost_0.05-{seed}.pt', map_location='cpu',
                                                weights_only=True))
    attach(tower, NativeConfig(), r17=R17Config(segment='full') if identity == 'segment' else None)
    payload = torch.load(base, map_location='cpu', weights_only=False)
    named = dict(tower.named_parameters())
    with torch.no_grad():
        for name, value in payload['native'].items():
            named['relational.native.' + name].copy_(value)
    if identity not in ('learned', 'segment'):
        attach18(tower, identity=identity)
    tower.set_mode(False)
    return tower


def harvest(tower, names, episodes: int, offset: int) -> dict:
    """Composer inputs at supplied query events, per family group (new families take ``names``)."""
    store: dict = {'composer': []}
    opt = engine.options(oracle=('engage', 'memory', 'ops', 'keys', 'status'), teacher=1.0, supervise=True,
                         collect=store)
    groups = []
    for k in range(episodes):
        family = FAMILIES[k % len(FAMILIES)]
        kw = {'names': names} if family in tasks.NEW else {}
        if family == 'tchain':
            kw.update(depths=(1, 2, 3, 4), variant='mixed')
        ep = tasks.make(family, 7_000_000 + offset + k, 8, **kw)
        engine.run_episode(tower, ep, opt, engine.Losses())
        while len(groups) < len(store['composer']):
            groups.append(family)
    if names == tasks.NAMES:                               # relation questions keep their own alphabet
        for k, question in enumerate(RELATION * (episodes // 16 + 1)):
            ep = tasks.make('relation', 7_500_000 + offset + k, 8, questions_=(question,), symbols=False)
            engine.run_episode(tower, ep, opt, engine.Losses())
            while len(groups) < len(store['composer']):
                groups.append(question)
    data = {f: torch.cat([c[i] for c in store['composer']]) for i, f in enumerate(FIELDS)}
    data['group'] = sum(([g] * len(c[0]) for g, c in zip(groups, store['composer'])), [])
    return data


def scores(tower, batch: dict) -> torch.Tensor:
    nat = tower.relational.native
    emb = tower.core.backbone.embed.weight
    identity = getattr(nat, 'identity', None)
    extra = {}
    if identity is not None:
        extra['identity'] = (identity, features(batch['content'], batch['window'], batch['recall'], batch['present'],
                                                batch['record'], batch['has'], batch['held'], batch['nslot'],
                                                batch['history'], batch['reads']))
    inputs = (emb, batch['r'], batch['h0'], batch['attr'], batch['status'], batch['slots_hot'], batch['reads_hot'],
              batch['content'], batch['mask'])
    if getattr(nat, 'r17', None) is not None:
        from elpis_unified.native import r17
        return r17.compose(nat, nat.r17, *inputs, **extra)
    return nat.compose(*inputs, **extra)


def accuracy(tower, data: dict) -> dict:
    with torch.no_grad():
        seg = scores(tower, data)
    right = data['valid'].gather(2, seg.argmax(-1)[..., None])[..., 0]       # [n, 2]
    out = {'n': len(right), 'segment1': round(float(right[:, 0].float().mean()), 4),
           'segment2': round(float(right[:, 1].float().mean()), 4),
           'both': round(float(right.all(1).float().mean()), 4)}
    by: dict = {}
    for i, group in enumerate(data['group']):
        by.setdefault(group, []).append(bool(right[i].all()))
    out['by_group'] = {g: round(sum(v) / len(v), 4) for g, v in sorted(by.items())}
    return out


def study(seed: int, r13: Path, base: Path, steps: int, variants: tuple) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parent = build(seed, r13, base, 'learned')
    pools = {'train': harvest(parent, tasks.NAMES, 320, 0),
             'familiar': harvest(parent, tasks.NAMES, 80, 100_000),
             'fresh': harvest(parent, FRESH, 80, 200_000)}
    out: dict = {'pool_sizes': {k: len(v['group']) for k, v in pools.items()}, 'steps': steps, 'variants': {}}
    data = pools['train']
    n = len(data['group'])
    for variant in variants:
        started = time.perf_counter()
        tower = build(seed, r13, base, variant)
        nat = tower.relational.native
        for p in tower.parameters():
            p.requires_grad_(False)
        params = [p for name, p in tower.named_parameters()
                  if name.startswith('relational.native.') and name.split('.')[2] in ('composer', 'identity')
                  or name.startswith(('relational.native.byte.composer', 'relational.native.h.composer'))]
        for p in params:
            p.requires_grad_(True)
        added = sum(p.numel() for n_, p in nat.named_parameters() if n_.startswith(('identity.', 'composer.segment')))
        optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
        gen = torch.Generator().manual_seed(seed * 977)
        for step in range(steps):
            pick = torch.randint(n, (256,), generator=gen)
            batch = {f: data[f][pick] for f in FIELDS}
            seg = scores(tower, batch)
            loss = engine.set_ce(seg.reshape(-1, seg.shape[-1]), batch['valid'].reshape(-1, seg.shape[-1])).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        out['variants'][variant] = {'added_parameters': added,
                                    **{k: accuracy(tower, pools[k]) for k in ('familiar', 'fresh')},
                                    'seconds': round(time.perf_counter() - started, 1)}
        print(variant, json.dumps({k: (v['segment1'], v['segment2'], v['both'])
                                   for k, v in out['variants'][variant].items() if isinstance(v, dict)}), flush=True)
    before = copy.deepcopy(parent)
    out['parent_before'] = {k: accuracy(before, pools[k]) for k in ('familiar', 'fresh')}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--variants', default='learned,segment,exact,position,ordered,role,pointer,dense')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = study(args.seed, args.r13, args.base, args.steps, tuple(args.variants.split(',')))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
