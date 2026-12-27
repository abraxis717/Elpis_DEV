"""Structural R18 evidence, measured on the code (no training run needed except for ``attention``).

python -B tools/r18_evidence.py ownership|eligibility|isolation|lifetimes --r13 DIR --base DIR --out DIR
python -B tools/r18_evidence.py attention ARM SEED --cache DIR --r13 DIR --base DIR --out DIR

ownership   PARAMETER_OWNERSHIP.json: every native tensor's one owner, per configuration.
eligibility LEARNING_ELIGIBILITY.json: the permission tables and stage owners.
isolation   GRADIENT_ISOLATION.json and OPTIMIZER_CONSERVATION.json: per loss, which owners receive gradient under
            ordinary and selective training, and which values and optimizer states move (AdamW, weight decay 0.1).
lifetimes   STATE_LIFETIMES.json: what persists, what is transaction local, its size and its resets.
attention   ATTENTION_TOPOLOGY.json: tokens, destinations and the mean attention a trained arm pays each token.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r18_experiments as experiments                                           # noqa: E402
from elpis_unified.native import engine, train                                  # noqa: E402
from elpis_unified.si import credit, ownership, training                        # noqa: E402
from elpis_unified.si.config import SIConfig                                    # noqa: E402
from elpis_unified.si import core as si_core                                    # noqa: E402

CONFIGURATIONS = {'parent': {}, 'combined': None, 'si_dest': None, 'identity': None}
PROBE_FAMILIES = ('movedq', 'relation', 'equal', 'register_lookup', 'assoc', 'accum', 'again')


def tower_of(arm: str, args, seed: int = 1):
    spec = experiments.spec_of(arm) if arm != 'parent' else {'base': 'parent'}
    tower, _ = experiments.build(dict(spec, base='parent'), seed, args.r13, args.base)
    return tower


def write(args, name: str, value) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / name).write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')
    print(name, flush=True)


def ownership_report(args) -> None:
    out = {}
    for arm in CONFIGURATIONS:
        tower = tower_of(arm, args)
        table = ownership.parameter_table(tower)
        registry = ownership.registry(tower)
        frozen = sum(p.numel() for n, p in tower.named_parameters() if not n.startswith('relational.native.'))
        out[arm] = {**table, 'owners': registry['owners'], 'frozen_never_updated': frozen,
                    'duplicate_ownership': len(registry['shared_tensors'])}
    out['faculties'] = ownership.FACULTY
    out['si_adapter_owner'] = ownership.ADAPTER_OWNER
    write(args, 'PARAMETER_OWNERSHIP.json', out)


def eligibility_report(args) -> None:
    write(args, 'LEARNING_ELIGIBILITY.json', {
        'rule': 'eligible = declared training permission AND causal participation AND a valid learning signal',
        'permitted_by_loss': credit.CREDIT, 'delayed_credit': credit.DELAYED, 'backward_classes': credit.CLASS,
        'decision_preservation_owners': training.DECISIONS,
        'participation': 'no mask: a parameter the computation did not use has no gradient path',
        'exclusion': 'excluded parameters keep grad None, so AdamW applies no decay, moment or step update',
        'continuation_stages': [{'name': s.name, 'steps_at_scale_1': s.steps, 'owners': list(s.owners),
                                 'teacher': list(s.teacher), 'losses': list(s.losses)}
                                for s in training.continuation(1.0)]})


def isolation_report(args) -> None:
    torch.set_num_threads(1)
    gradient, optimizer = {}, {}
    for selective in (False, True):
        tower = tower_of('combined', args)
        trainer = training.Trainer(tower, training.continuation(0.02), 40001, selective=selective, weight_decay=0.1)
        for _ in range(4):
            trainer.step()                                           # create optimizer state for every owner
        for name, p in trainer.named:
            p.requires_grad_(True)
        label = 'selective' if selective else 'ordinary'
        reach = collections.defaultdict(set)
        unauthorized = collections.Counter()
        for index, family in enumerate(PROBE_FAMILIES):
            ep = trainer.draw(family, 8, 8, 700 + index)
            losses = engine.Losses()
            engine.run_episode(tower, ep, engine.Options(teacher=1.0, supervise=True, seed=index), losses)
            for name in [k for k in training.LOSSES if k in losses.items]:
                tower.zero_grad(set_to_none=True)
                if selective:
                    groups = credit.signatures(losses, [name], frozenset(training.OWNERS))
                    credit.backward(groups, trainer.named, ownership.owner_of)
                else:
                    losses.mean(name).backward(retain_graph=True)
                got = {ownership.owner_of(n) for n, p in trainer.named if p.grad is not None and p.grad.abs().sum() > 0}
                reach[name] |= got
                if selective:
                    allowed = set(credit.CREDIT[name]) | set(credit.DELAYED.get(name, ()))
                    unauthorized[name] += len(got - allowed)
        tower.zero_grad(set_to_none=True)
        gradient[label] = {k: sorted(v) for k, v in sorted(reach.items())}
        if selective:
            gradient['unauthorized_owner_updates'] = dict(unauthorized)
        probes = {}
        stage_of = lambda loss: (train.Stage('probe', 10 ** 6, training.OWNERS, (loss,), ('movedq',), depth=6),)  # noqa
        for loss in ('operation', 'status', 'operand', 'engage', 'memory_gate', 'answer'):
            trainer.stages = stage_of(loss)
            before = ownership.snapshot(trainer.named, trainer.optimizer)
            frozen = trainer.frozen_conservation()['after']
            trainer.step()
            delta = ownership.changed(before, ownership.snapshot(trainer.named, trainer.optimizer))
            allowed = set(credit.CREDIT[loss]) | set(credit.DELAYED.get(loss, ()))
            probes[loss] = {'changed_values': {o: v for o, (v, _) in delta.items() if v},
                            'changed_optimizer_states': {o: s for o, (_, s) in delta.items() if s},
                            'frozen_and_direct_unchanged': trainer.frozen_conservation()['after'] == frozen}
            if selective:
                probes[loss]['outside_permission'] = sorted(o for o, (v, s) in delta.items()
                                                            if (v or s) and o not in allowed)
        optimizer[label] = probes
    write(args, 'GRADIENT_ISOLATION.json', gradient)
    write(args, 'OPTIMIZER_CONSERVATION.json', {'optimizer': 'AdamW, weight decay 0.1 for this check', **optimizer})


def lifetimes_report(args) -> None:
    tower = tower_of('si_dest', args)
    si = tower.relational.native.si
    state = si.initial_state(1, tower.dtype)
    write(args, 'STATE_LIFETIMES.json', {
        'session_persistent': {
            'ERSA recurrence (direct path and native perception)': 'reset: session creation; conditioned by temporal '
                                                                  'publications',
            'ERSA explicit memory bank (16 identity slots)': 'reset: session creation, context replacement',
            'resident HARP table': 'reset: context replacement, retirement',
            'direct-path carrier': 'reset: retirement',
            'SI state': {k: {'shape': list(v.shape), 'bytes': v.numel() * v.element_size()} for k, v in state.items()},
        },
        'si_rules': {'accepted': 'on commit only (pending until then), so a retried prepare recomputes the same action',
                     'reset': 'context replacement, retirement, a new session', 'shared_between_sessions': False},
        'transaction_local': ['record', 'attr', 'status', 'evidence', 'z', 'correction d', 'operand slots (4)',
                              'query history (16)', 'request r', 'orientation revision', 'SI publications',
                              'R17 event rows (8)'],
        'per_action_bounds': {'events': 'cap = 4*reads + 8', 'reads': 16, 'operand_slots': tower.relational.native.
                              config.slots, 'si_history': si.cfg.history},
    })


def attention_report(args) -> None:
    torch.set_num_threads(1)
    tower, info = experiments.load(args.arm, args.seed, args.cache, args.r13, args.base)
    si = tower.relational.native.si
    out = {'arm': args.arm, 'seed': args.seed, **info, 'config': si.cfg.to_dict(), 'tokens': list(si_core.SOURCES),
           'destinations': list(si_core.READS)}
    if si.cfg.attention == 'faculty':
        read, mix = collections.defaultdict(lambda: torch.zeros(len(si_core.SOURCES))), torch.zeros(len(si_core.SOURCES))
        counts, mixes = collections.Counter(), 0
        entries = experiments.entries_of('full')
        for name in ('tchain_d4', 'works', 'register_chase', 'equal', 'join', 'again'):
            for ep in entries[name](args.seed, 'test')[:1]:
                trace: list = []
                with torch.no_grad():
                    engine.run_episode(tower, ep, engine.Options(trace=trace))
                for record in trace:
                    if 'destination_weights' in record:
                        weights = record['destination_weights'].float().mean(1)        # [m, D, K] over heads
                        for j, d in enumerate(record['destinations'].tolist()):
                            read[si_core.READS[d]] += weights[:, j, :len(si_core.SOURCES)].sum(0)
                            counts[si_core.READS[d]] += len(weights)
                    if 'faculty_weights' in record:
                        weights = record['faculty_weights'].float().mean(1)[:, 0]          # the SI token's attention
                        mix += weights[:, :len(si_core.SOURCES)].sum(0)
                        mixes += len(weights)
        named = lambda v: {s: round(float(x), 4) for s, x in zip(si_core.SOURCES, v)}              # noqa: E731
        out['destination_attention'] = {d: named(v / max(1, counts[d])) for d, v in sorted(read.items())}
        out['si_token_attention'] = named(mix / max(1, mixes))
    write(args, f'ATTENTION_TOPOLOGY_{args.arm}_{args.seed}.json', out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('ownership', 'eligibility', 'isolation', 'lifetimes', 'attention'))
    parser.add_argument('arm', nargs='?')
    parser.add_argument('seed', nargs='?', type=int, default=1)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    {'ownership': ownership_report, 'eligibility': eligibility_report, 'isolation': isolation_report,
     'lifetimes': lifetimes_report, 'attention': attention_report}[args.command](args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
