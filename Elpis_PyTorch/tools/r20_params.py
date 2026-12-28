"""R20L parameter audit of a trained R19 or R20 checkpoint: per module, size, how often it runs and receives a
gradient, gradient and update norms (AdamW on a throwaway copy, autonomous rates), time and activation bytes, and
which families and losses reach it.

    python -B tools/r20_params.py --arm r19|r20 --seed 40001 --cache DIR --r13 R13 --out FILE
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_experiments as r19                                                 # noqa: E402

RESPONSIBILITY = {
    'si.controller': 'operation choice, recurrent state and destination queries', 'si.window': 'stimulus bytes',
    'si.byte': 'byte projection for SI', 'si.orientation': 'orientation publication', 'si.resources': 'resources',
    'si.count_code': 'read-count match (R19)', 'si.relations': 'first-byte relations',
    'si.relations2': 'exact relations', 'si.count_value': 'count interpretation', 'si.count_features': 'progress',
    'si.objective': 'persistent objective publication', 'observe.query': 'key pointer query',
    'observe.keys': 'candidate provenance keys', 'observe.phi': 'exact candidate relations',
    'observe.literal': 'literal key bytes', 'observe.condition': 'conditioned second segment',
    'observe.condition_literal': 'conditioned literal', 'observe.previous': 'conditioned successive reads',
    'observe.record': 'record publication', 'observe.status': 'record status', 'observe.byte': 'byte projection',
    'observe.key_token': 'queried-key publications', 'orient.key': 'ERSA key source', 'orient.value': 'ERSA value',
    'orient.read': 'recall source (ERSA, commitment, objective)', 'orient.recall': 'recall publication',
    'orient.byte': 'byte projection', 'decide.byte': 'byte projection', 'decide.record': 'APRA evidence input',
    'decide.z': 'APRA gate input', 'decide.hypothesis': 'hypothesis publication', 'decide.operand':
    'operand publications', 'decide.evidence': 'APRA evidence', 'decide.gates': 'APRA gates',
    'decide.result': 'result publication', 'decide.x_query': 'transformation operand x',
    'decide.y_query': 'transformation operand y', 'decide.keys': 'operand provenance keys',
    'decide.phi': 'operand relations', 'decide.transform': 'transformation adapter',
    'decide.evidence2': 'transformation evidence into APRA', 'decide.anchor': 'transformation APRA input state',
    'decide.interpret': 'reading APRA\'s update', 'act.query': 'copy pointer query', 'act.keys': 'copy keys',
    'act.phi': 'copy relations', 'act.computed': 'compute choice (R19)', 'act.compute': 'compute head (R19)',
    'act.retain': 'commitment retention', 'act.persist': 'objective retention', 'act.commit':
    'commitment publication', 'act.byte': 'byte projection', 'act.z': 'compute input (R19)', 'act.h': 'compute input (R19)',
}


def module_of(name: str) -> str:
    parts = name.split('.')
    if parts[0] == 'si' and parts[1] == 'controller':
        return 'si.controller'
    return '.'.join(parts[:2])


def audit(arm: str, seed: int, cache: Path, r13: Path, steps: int) -> dict:
    if arm == 'r19':
        from elpis_unified.dispatch import train as train19
        tower = r19.load(cache, 'base', seed, r13)
        banks = tower.relational.r19
        trainer = train19.Trainer(tower, seed)
        families = train19.ALL
    else:
        import r20_experiments as r20x
        from elpis_unified.dispatch.r20 import train as train20
        tower = r20x.load(cache, 'r20', seed, r13)
        banks = tower.relational.r20
        trainer = train20.R20Trainer(tower, seed)
        families = train20.ALL
    stats = collections.defaultdict(lambda: collections.defaultdict(float))
    for name, p in banks.named_parameters():
        stats[module_of(name)]['parameters'] += p.numel()
    # activation: forward hooks on the owner's direct submodules (parameters used directly run with their module)
    started: dict = {}
    handles = []
    for owner, bank in banks.items():
        for child_name, child in bank.named_children():
            key = f'{owner}.{child_name}'
            if key not in stats:
                continue

            def pre(module, args, key=key):
                started[key] = time.perf_counter()

            def post(module, args, output, key=key):
                stats[key]['seconds'] += time.perf_counter() - started.get(key, time.perf_counter())
                stats[key]['calls'] += 1
                out = output[0] if isinstance(output, tuple) else output
                if torch.is_tensor(out):
                    stats[key]['rows'] += out.shape[0] if out.dim() else 1
                    stats[key]['bytes'] += out.numel() * out.element_size()
            handles += [child.register_forward_pre_hook(pre), child.register_forward_hook(post)]
    reached = collections.defaultdict(set)
    losses_seen = collections.defaultdict(set)
    original = trainer.update
    current: dict = {}

    def update():
        before = {n: p.detach().clone() for n, p in banks.named_parameters()}
        grads = {n: p.grad.norm().item() for n, p in banks.named_parameters() if p.grad is not None}
        original()
        present = {module_of(n) for n in grads}
        for m in present:
            stats[m]['gradient_batches'] += 1
            stats[m]['gradient_norm'] += sum(v for n, v in grads.items() if module_of(n) == m)
            stats[m]['update_norm'] += sum((p.detach() - before[n]).norm().item()
                                           for n, p in banks.named_parameters() if module_of(n) == m and n in grads)
            reached[m].add(current['family'])
            losses_seen[m].update(current['losses'])
    trainer.update = update
    for i in range(steps):
        family = families[i % len(families)]
        trainer.step = 30_000 + i
        ep = trainer.batch(family, 4)
        step_losses = trainer.train_step
        current['family'] = family
        current['losses'] = ()
        if arm == 'r20':
            means_of = trainer.losses_of

            def losses_of(ep_, rate, means_of=means_of):
                means, env = means_of(ep_, rate)
                current['losses'] = tuple(means)
                return means, env
            trainer.losses_of = losses_of
            step_losses(ep, 0.0)
            trainer.losses_of = means_of
        else:
            out = step_losses(ep, 0.0)
            current['losses'] = tuple(k for k in out if k not in ('total', 'events', 'transactions'))
    for h in handles:
        h.remove()
    out = {}
    for name, v in sorted(stats.items()):
        g = v.get('gradient_batches', 0)
        out[name] = {'owner': name.split('.')[0], 'responsibility': RESPONSIBILITY.get(name, ''),
                     'parameters': int(v['parameters']), 'activation_batches_per_step': round(v.get('calls', 0) / steps, 3),
                     'activation_rows_per_step': round(v.get('rows', 0) / steps, 1),
                     'gradient_frequency': round(g / steps, 3),
                     'mean_gradient_norm': round(v.get('gradient_norm', 0) / g, 5) if g else 0.0,
                     'mean_update_norm': round(v.get('update_norm', 0) / g, 6) if g else 0.0,
                     'milliseconds_per_step': round(1e3 * v.get('seconds', 0) / steps, 4),
                     'activation_bytes_per_call': int(v.get('bytes', 0) / v['calls']) if v.get('calls') else 0,
                     'families': len(reached[name]), 'losses': sorted(losses_seen[name])}
    total = sum(v['parameters'] for v in out.values())
    by_owner = collections.Counter()
    for v in out.values():
        by_owner[v['owner']] += v['parameters']
    return {'arm': arm, 'seed': seed, 'steps': steps, 'total_parameters': total,
            'by_owner': dict(by_owner), 'owner_fraction': {k: round(v / total, 3) for k, v in by_owner.items()},
            'modules': out}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True, choices=('r19', 'r20'))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--steps', type=int, default=94)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = audit(a.arm, a.seed, a.cache, a.r13, a.steps)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(result['by_owner'], result['owner_fraction'])
    top = sorted(result['modules'].items(), key=lambda kv: -kv[1]['parameters'])[:8]
    for name, v in top:
        print(f"{name:24s} {v['parameters']:7d} grad {v['gradient_frequency']:.2f} upd {v['mean_update_norm']:.5f} "
              f"{v['milliseconds_per_step']:.2f} ms")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
