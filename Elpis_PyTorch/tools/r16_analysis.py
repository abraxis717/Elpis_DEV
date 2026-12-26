"""Interface contracts, ownership, parameter distribution, gradient agreement and owner ablations (R16C/J/L).

python -B tools/r16_analysis.py --cache DIR --r13 DIR --evidence evidence/R16 --arm ARM --seed SEED

Writes NATIVE_INTERFACE_CONTRACTS.json, ROUTER_OWNERSHIP.json and PARAMETER_DISTRIBUTION.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r16_experiments as experiments                                           # noqa: E402
from elpis_unified.native import engine, train                                  # noqa: E402
from elpis_unified.native.interfaces import BUDGETS, NativeConfig, NativeInterfaces  # noqa: E402

FIELDS = ('source', 'destination', 'shape', 'purpose', 'validity', 'differentiable', 'lifetime', 'effects',
          'intervention')
CONTRACTS = {
    'orient.request': ('frozen ERSA h and the window bytes', 'every router', 'float32 [w]', 'engage and request '
                       'representation', 'current position and weight generation', 'yes', 'one position (rebuilt '
                       'after a revision)', 'none', 'oracle_engage'),
    'memory.ops': ('bytes t-2..t and h', 'ERSA bank', 'gates and 5/3/5-way sources', 'write, erase, read and their '
                   'operands', 'current byte, once per position', 'gates and operands supervised', 'one position',
                   'bank state (4x32x18) and slot directory', 'no_memory, oracle_memory'),
    'composer.segments': ('request, h0, evidence attributes, counts; visible candidate segments', 'HARP page-key '
                          'encoder', 'logits [2, C+256] -> 16 key bytes', 'the next operand, copied or literal',
                          'candidates of this state only', 'supervised pointer', 'one read', 'one counted resident '
                          'read', 'oracle_keys, ranking_only'),
    'harp.read': ('composed key', 'evidence reader', 'record bytes [32], top, margin', 'frozen ranked retrieval',
                  'resident context and weight generation', 'no (frozen)', 'until the next read', 'candidate '
                  'accounting', 'no_evidence'),
    'observe.evidence': ('record value and key bytes, query bytes, match statistics', 'APRA and routers',
                         'status [7], attributes [w], evidence [128]', 'terminal, reference, moved, negated, '
                         'flagged or missing', 'the accepted record', 'status supervised, evidence downstream',
                         'until the next read', 'none', 'oracle_status'),
    'apra.update': ('h0, hypothesis, evidence, request', 'frozen APRA refine_state', 'base [128] and evidence '
                    '[128] -> z [128]', 'accumulate evidence into the hypothesis', 'orientation revision in force',
                    'downstream', 'one action', 'hypothesis only', 'no_apra, anchored'),
    'decide.operation': ('request, h0, attributes, hypothesis, status, counts, repeat flag', 'executor',
                         'logits [6] over legal operations', 'query, store, refine, revise, finish or unresolved',
                         'masked to legal operations', 'supervised or counterfactual', 'one event', 'the next '
                         'transition', 'oracle_ops'),
    'revision.delta': ('h0, hypothesis, evidence attributes, APRA correction, request, status', 'orientation',
                       'float32 [128], capped at 0.125 rms(h0)', 'reinterpret after late evidence', 'applied once '
                       'per revise', 'downstream', 'the rest of the action', 'h0 and request', 'no_feedback'),
    'output.answer': ('request, h0, attributes, hypothesis, status, counts; visible candidates', 'frozen Decode',
                      'logits [C+1]', 'copy one visible byte or decode the computed latent', 'state at finish',
                      'supervised, answer straight-through', 'one action', 'the published byte', 'oracle_output'),
    'compute.relation': ('request, stored operand payloads and their similarities, attributes, hypothesis',
                         'frozen Decode', 'latent [128]', 'compute an answer over stored operands', 'operand slots '
                         'of this action', 'answer loss', 'one action', 'the published byte', 'no_slots'),
    'binding.slots': ('accepted record value bytes', 'compute and candidates', 'uint8 [S, 8]', 'bounded operand '
                      'store', 'one action; dropped at commit', 'no (bytes)', 'one action', 'S x 8 private bytes',
                      'no_slots'),
}


def macs(module: NativeInterfaces) -> dict:
    """Linear multiply-accumulates of one forward of each owner."""
    out: dict = {}
    for name, m in module.named_modules():
        if isinstance(m, torch.nn.Linear):
            top = name.split('.')[0]
            owner = name.split('.')[1] if top in ('byte', 'h') else top
            out[owner] = out.get(owner, 0) + m.in_features * m.out_features
    return out


def distribution(seed: int) -> dict:
    out = {}
    for name, kw in BUDGETS.items():
        module = NativeInterfaces(NativeConfig(**kw))
        out[name] = {'native': module.parameter_count(), 'with_r13_250185': module.parameter_count() + 250185,
                     'by_owner': module.by_owner(), 'linear_macs_per_call': macs(module)}
    return out


def gradients(tower, families: tuple, seed: int) -> dict:
    """One labelled batch per family: the gradient of each owner, their agreement, and tensors without any."""
    trainer = train.Trainer(tower, (train.Stage('all', 1000, train.ALL_OWNERS, train.ALL_LOSSES, families),), seed)
    per_family: dict = {}
    seen = {n: 0.0 for n, _ in trainer.named}
    for k, family in enumerate(families):
        for _, p in trainer.named:
            p.requires_grad_(True)
        trainer.optimizer.zero_grad(set_to_none=True)
        ep = train.episode(family, seed, 8, 8, 9_000 + k)
        losses = engine.Losses()
        engine.run_episode(tower, ep, engine.options(teacher=0.5, supervise=True), losses)
        total = sum(losses.mean(n) for n in losses.items)
        if not total.requires_grad:
            continue
        total.backward()
        owners: dict = {}
        for name, p in trainer.named:
            if p.grad is not None:
                seen[name] += float(p.grad.norm())
                owners.setdefault(train.owner_of(name), []).append(p.grad.flatten().clone())
            else:
                owners.setdefault(train.owner_of(name), []).append(torch.zeros(p.numel()))
        per_family[family] = {o: torch.cat(v) for o, v in owners.items()}
    agreement = {}
    for owner in train.ALL_OWNERS:
        values = [F.cosine_similarity(per_family[a][owner], per_family[b][owner], dim=0).item()
                  for a, b in combinations(per_family, 2)
                  if per_family[a][owner].norm() > 0 and per_family[b][owner].norm() > 0]
        agreement[owner] = {'pairs': len(values), 'mean_cosine': round(sum(values) / len(values), 4) if values else None,
                            'negative_fraction': round(sum(v < 0 for v in values) / len(values), 4) if values else None}
    return {'families': list(families), 'agreement_by_owner': agreement,
            'tensors_without_gradient': sorted(n for n, v in seen.items() if v == 0)}


def ablations(tower, seed: int) -> dict:
    """Zero each owner's parameters and measure the capability battery."""
    module = tower.relational.native
    base = experiments.battery(tower, seed)
    out = {'served': {k: v[0] for k, v in base.items()}}
    for owner in train.ALL_OWNERS:
        params = [p for n, p in module.named_parameters() if train.owner_of(n) == owner]
        saved = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p in params:
                p.zero_()
        cut = experiments.battery(tower, seed)
        with torch.no_grad():
            for p, v in zip(params, saved):
                p.copy_(v)
        out[owner] = {k: round(v[0] - base[k][0], 4) for k, v in cut.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--arm', default='native')
    parser.add_argument('--seed', type=int, default=40001)
    args = parser.parse_args()
    torch.set_num_threads(1)
    write = lambda name, value: (args.evidence / name).write_text(                           # noqa: E731
        json.dumps(value, indent=1, sort_keys=True) + '\n')
    cost = macs(NativeInterfaces(NativeConfig()))
    owner = {'orient.request': 'orient', 'memory.ops': 'memory', 'composer.segments': 'composer',
             'observe.evidence': 'observe', 'apra.update': 'apra', 'decide.operation': 'decide',
             'revision.delta': 'revision', 'output.answer': 'output', 'compute.relation': 'compute'}
    write('NATIVE_INTERFACE_CONTRACTS.json',
          {k: {**dict(zip(FIELDS, v)), 'owner': owner.get(k, 'executor' if k == 'binding.slots' else 'harp (frozen)'),
               'expense': f'{cost[owner[k]]} linear MACs per call' if k in owner else
               'frozen retrieval' if k == 'harp.read' else 'byte copy'} for k, v in CONTRACTS.items()})
    write('PARAMETER_DISTRIBUTION.json', {'budgets': distribution(args.seed), 'frozen_core': 652972,
                                          'r13_direct_path_trainable': 250185})
    tower, info = experiments.load(args.cache, args.arm, args.seed, args.r13)
    module = tower.relational.native
    owners = {'owners': module.by_owner(), 'linear_macs_per_call': macs(module), **info}
    owners['ablation_battery_change'] = ablations(tower, args.seed)
    tower, _ = experiments.load(args.cache, args.arm, args.seed, args.r13)
    owners['gradients'] = gradients(tower, ('tchain', 'chase', 'counted', 'equal', 'sum', 'movedq', 'register_lookup',
                                            'held', 'accum', 'negq', 'relation', 'multi'), args.seed)
    write('ROUTER_OWNERSHIP.json', owners)
    print('analysis written', flush=True)


if __name__ == '__main__':
    main()
