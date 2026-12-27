"""Why do identity bytes unseen in training break operand selection?

Two diagnostics on existing checkpoints; nothing is trained.

* ``oracle``: the same question families with familiar and with fresh identity bytes, run autonomously and with the
  engagement, memory operations, operations and keys supplied (diagnostic only). If the supplied run recovers, the
  fixtures are answerable and the loss lies in choosing the operand.
* ``span``: the composer matches keys through a learned projection of the first two bytes' frozen embeddings. This
  reports how much of each fresh byte's centred embedding lies outside the span of the key bytes that default
  training shows it. It is descriptive geometry, not a causal test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import r17_experiments as x
from elpis_unified.native import engine, tasks, train

CASES = {'tchain_d5': ('tchain', 105, {'depths': (5,)}), 'tchain_d10': ('tchain', 110, {'depths': (10,)}),
         'equal': ('equal', 160, {})}
NAME_SETS = {'familiar': tasks.NAMES, 'fresh': x.FRESH}


def oracle_rows(cache: Path, r13: Path, arm: str, seed: int) -> dict:
    tower, _ = x.load(cache, arm, seed, r13)
    supplied = engine.options(oracle=('engage', 'memory', 'ops', 'keys'))
    out: dict = {}
    for label, (family, index, kw) in CASES.items():
        for names_label, names in NAME_SETS.items():
            def entry(s, split, family=family, index=index, names=names, kw=kw):
                return [tasks.make(family, s * 1_000_000 + x.SEALED_OFFSET + 1000 * index + 7, 256, names=names,
                                   questions=1, **kw)]
            for mode, opt in (('autonomous', engine.Options()), ('supplied_engage_memory_ops_keys', supplied)):
                report, _ = x.base.evaluate_entries(tower, {label: entry}, seed, 'sealed', opt=opt, ci=False)
                out.setdefault(label, {}).setdefault(names_label, {})[mode] = {
                    k: round(report[label][k], 4) for k in ('correct', 'joint', 'operand_selection')
                    if report[label].get(k) is not None}
    return out


def key_bytes() -> tuple:
    """The first two bytes of every 8-byte page segment in default training episodes (seed 1, 40 steps a family)."""
    families = sorted({f for stage in x.base.stages_of('c_all2', 0.5) for f in getattr(stage, 'families',
                                                                                     getattr(stage, 'mix', {}))})
    seen: set = set()
    for family in families:
        for step in range(40):
            pages = train.episode(family, 1, 8, 6, step).pages
            pages = pages if torch.is_tensor(pages) else torch.cat([p.reshape(-1, 32) for p in pages])
            seen |= set(pages.reshape(-1, 8)[:, :2].flatten().tolist())
    return sorted(seen - {0}), families


def outside(table: torch.Tensor, ids, basis) -> tuple:
    """Fraction of each centred embedding's squared norm outside the span of ``basis``, and that span's rank."""
    rows = table[list(basis)]
    mean = rows.mean(0)
    _, s, vh = torch.linalg.svd(rows - mean, full_matrices=False)
    span = vh[s > s.max() * 1e-6]
    out = []
    for i in ids:
        v = table[i] - mean
        rest = v - span.T @ (span @ v)
        out.append(float((rest @ rest) / (v @ v)))
    return out, span.shape[0]


def span_report(r13: Path, seed: int, seen: list) -> dict:
    tower, _ = x.build(seed, None, r13)
    table = tower.core.backbone.embed.weight.detach().double()
    fresh, rank = outside(table, x.FRESH, seen)
    return {'embedding_width': table.shape[1], 'key_bytes_seen': len(seen), 'span_rank': rank,
            'fresh_bytes_seen': sorted(set(x.FRESH) & set(seen)),
            'fresh_outside_fraction': {'mean': round(sum(fresh) / len(fresh), 4), 'min': round(min(fresh), 4),
                                       'max': round(max(fresh), 4)}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--arms', default='parent,factored_nocounter')
    p.add_argument('--seeds', default='40001,7,123')
    args = p.parse_args()
    torch.set_num_threads(1)
    seeds = [int(s) for s in args.seeds.split(',')]
    seen, families = key_bytes()
    report = {'familiar_bytes': list(tasks.NAMES), 'fresh_bytes': list(x.FRESH), 'rows_per_case': 256,
              'training_families': families, 'span': {}, 'oracle': {}}
    for seed in seeds:
        report['span'][str(seed)] = span_report(args.r13, seed, seen)
        for arm in args.arms.split(','):
            report['oracle'].setdefault(arm, {})[str(seed)] = oracle_rows(args.cache, args.r13, arm, seed)
            print('done', arm, seed, flush=True)
            args.out.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
