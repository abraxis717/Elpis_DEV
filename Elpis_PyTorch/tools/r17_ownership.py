"""R17 F: every trainable tensor's owner, operation, shapes, activation, storage, MACs, loss route and removal
experiment, with measured gradients by family and chain depth.

python -B tools/r17_ownership.py NAME SEED --cache DIR --r13 DIR --out evidence/R17/OWNERSHIP_NAME.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r17_experiments as experiments                                           # noqa: E402
from elpis_unified.native import engine, tasks, train                           # noqa: E402

FAMILIES = ('local', 'register_lookup', 'delayed', 'works', 'lives', 'tchain', 'chase', 'movedq', 'redirect',
            'equal', 'sum', 'shared', 'join', 'accum', 'multi', 'counted', 'erase')
OWNER = {
    'orient': ('request representation and engagement', 'every byte', 'engage BCE; downstream losses through r',
               'oracle engage', True),
    'memory': ('bank write, erase, read and operand selection', 'every byte', 'memory gate BCE and operand CE',
               'oracle memory, no_memory', True),
    'composer': ('two 8-byte key pointers or literals', 'every query', 'operand set CE only (hard argmax)',
                 'oracle keys, key0/key1', False),
    'observe': ('record to status, attributes, evidence', 'every query', 'status CE; downstream through attr and e',
                'no_evidence, evidence_swapped, oracle status', False),
    'apra': ('evidence fusion and residual gates into frozen refine', 'every query or refine',
             'downstream losses through the frozen refinement', 'no_apra, anchored', False),
    'decide': ('next legal operation', 'every event', 'operation CE', 'oracle ops, factored/counter arms', False),
    'revision': ('capped orientation change', 'revise only', 'downstream losses only (no labelled target)',
                 'payload_zero, payload_shuffled, revise_removed', False),
    'output': ('copy a visible byte or use the computed latent', 'finish', 'output set CE and answer CE',
               'oracle output', False),
    'compute': ('operand slots to a latent for frozen Decode', 'finish', 'compute CE and answer CE', 'no_slots',
                False),
    'reader': ('R17 event rows: source encoders and destination readers', 'rows once per accepted change; reads '
               'before composer and decide', 'losses of the consuming destination', 'adapter:reader', False),
}


REASON = {
    'orient': 'which positions need control, and what the request asks, depend on the task',
    'memory': 'when to write, erase and read, and which bytes are identity or value, depend on the data',
    'composer': 'which visible segment or literal forms each key half is a learned choice',
    'observe': 'record layout (status byte, fields) is a convention the frozen faculties do not know',
    'apra': 'how returned evidence is gated into the frozen refinement is not fixed by it',
    'decide': 'which legal operation is useful next, and when to stop, is a learned policy',
    'revision': 'how a correction should change orientation has no fixed rule',
    'output': 'which visible byte to copy, or whether to use the computed latent, depends on the question',
    'compute': 'mapping operand slots to an answer latent is the task itself',
    'reader': 'which accepted event rows a consumer needs depends on its state',
}


def initialization(p: torch.Tensor) -> str:
    """How the tensor starts, read from a freshly built tower of the same arm and seed."""
    if not bool(p.any()):
        return 'zeros'
    first = p.flatten()[0]
    if bool((p == first).all()):
        return f'constant {float(first):.4g}'
    return f'random, std {float(p.float().std()):.3g}'


def inventory(nat, config_r17, initial: dict) -> list:
    rows = []
    for name, p in nat.named_parameters():
        owner = train.owner_of(name)
        operation, event, route, removal, direct = OWNER[owner]
        embedding = any(k in name for k in ('.kind', 'count_code'))
        macs = 0 if embedding or p.dim() != 2 else p.shape[0] * p.shape[1]
        inputs, outputs = (None, None)
        if p.dim() == 2:
            inputs, outputs = ('index', p.shape[1]) if embedding else (p.shape[1], p.shape[0])
        rows.append({'name': name, 'owner': owner, 'operation': operation, 'shape': list(p.shape),
                     'input_width': inputs, 'output_width': outputs, 'initialization': initialization(initial[name]),
                     'reason_to_learn': REASON[owner],
                     'parameters': p.numel(), 'bytes': p.numel() * p.element_size(), 'macs_per_activation': macs,
                     'activation': event, 'loss_route': route, 'removal_experiment': removal,
                     'on_direct_path': direct, 'r17_addition': any(k in name for k in (
                         'z17', 'segment', 'present', 'experts', 'route', 'suff', 'count_byte', 'count_code',
                         'count_in', 'anchor', 'reader.'))})
    return rows


def gradients(tower, seed: int, families, depth: int = 4) -> dict:
    nat = tower.relational.native
    named = [(n[len('relational.native.'):], p) for n, p in tower.named_parameters()
             if n.startswith('relational.native.')]
    out = {}
    for family in families:
        for _, p in named:
            p.requires_grad_(True)
            p.grad = None
        for i in range(4):
            ep = train.episode('relation' if family in ('works', 'lives') else family, seed, 8, depth, 480_000 + i)
            losses = engine.Losses()
            engine.run_episode(tower, ep, engine.Options(teacher=1.0, supervise=True, seed=seed + i), losses)
            parts = [losses.mean(k) for k in train.ALL_LOSSES + ('compute',) if k in losses.items]
            if parts and sum(parts).requires_grad:
                sum(parts).backward()
        norms: dict = {}
        silent = []
        for name, p in named:
            owner = train.owner_of(name)
            g = 0.0 if p.grad is None else float(p.grad.norm()) / 4
            norms[owner] = (norms.get(owner, 0.0) ** 2 + g ** 2) ** 0.5
            if g == 0.0:
                silent.append(name)
        out[family] = {'norm_by_owner': {k: round(v, 5) for k, v in sorted(norms.items())},
                       'tensors_without_gradient': silent}
    for _, p in named:
        p.requires_grad_(False)
        p.grad = None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name')
    parser.add_argument('seed', type=int)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    tower, info = experiments.load(args.cache, args.name, args.seed, args.r13)
    nat = tower.relational.native
    fresh, _ = experiments.build(args.seed, experiments.r17_config(experiments.spec_of(args.name)), args.r13)
    initial = {n: q.detach().clone() for n, q in fresh.relational.native.named_parameters()}
    rows = inventory(nat, getattr(nat, 'r17', None), initial)
    owned: dict = {}
    for r in rows:
        owned[r['owner']] = owned.get(r['owner'], 0) + r['parameters']
    train_log = args.cache / f'{args.name}-{args.seed}.train.json'
    frozen = json.loads(train_log.read_text()).get('frozen') if train_log.exists() else None
    silent_everywhere = None
    at_start = gradients(fresh, args.seed, ('works', 'tchain', 'movedq', 'equal'))
    added = {r['name'] for r in rows if r['r17_addition']}
    first_step = {f: {'norm_by_owner': g['norm_by_owner'],
                      'added_tensors_without_gradient': sorted(added & set(g['tensors_without_gradient']))}
                  for f, g in at_start.items()}
    grads = gradients(tower, args.seed, FAMILIES)
    by_depth = {str(d): gradients(tower, args.seed, ('tchain',), d)['tchain']['norm_by_owner'] for d in (2, 4, 8, 16)}       # the R16 generator has no depth-1 'mixed' chain
    for family, g in grads.items():
        s = set(g['tensors_without_gradient'])
        silent_everywhere = s if silent_everywhere is None else silent_everywhere & s
    report = {'arm': args.name, 'seed': args.seed, **info, 'parameters_by_owner': owned,
              'native_parameters': sum(owned.values()), 'frozen_tensors': frozen,
              'optimizer_membership': 'every native parameter, one group; frozen faculties and R13 are excluded and '
                                      'never receive updates', 'tensors': rows, 'gradients_by_family': grads,
              'gradients_by_chain_depth': by_depth, 'gradients_at_initialization': first_step, 'no_gradient_in_any_family': sorted(silent_everywhere or [])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n')
    print(args.name, report['native_parameters'], 'silent', len(report['no_gradient_in_any_family']), flush=True)


if __name__ == '__main__':
    main()
