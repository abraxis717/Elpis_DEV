"""R18A: what the R17 parent actually owns, changes, executes and passes gradients to.

python -B tools/r18_audit.py --r13 DIR --parent-dir DIR --out evidence/R18 [--seed 1]

``--parent-dir`` holds the R17 parent's per-stage checkpoints (``parent-SEED-STAGE.pt``), so stage changes are
measured from the real training run, not inferred from ``requires_grad``.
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

from elpis_unified import TowerConfig, UnifiedTower                                        # noqa: E402
from elpis_unified.native import engine, train                                             # noqa: E402
from elpis_unified.native.interfaces import NativeConfig, attach                            # noqa: E402
from elpis_unified.relational import RelationalConfig                                       # noqa: E402
from elpis_unified.si import ownership                                                      # noqa: E402

CONTROL_GRAPH = {
    'per_byte': [
        {'node': 'ERSA orientation (direct path)', 'owner': 'frozen', 'reads': ['byte', 'recurrent state A']},
        {'node': 'ERSA orientation (native perception)', 'owner': 'frozen', 'reads': ['byte', 'recurrent state B']},
        {'node': 'memory interface: write/erase/read gates and operands', 'owner': 'memory', 'reads': ['h', 'x3']},
        {'node': 'frozen delta recurrence over the explicit bank', 'owner': 'frozen', 'reads': ['bank', 'gates']},
        {'node': 'engage router and request r', 'owner': 'orient', 'reads': ['window', 'h', 'recall', 'present']},
        {'node': 'R13 direct readout', 'owner': 'frozen', 'reads': ['resident HARP', 'state A']},
    ],
    'per_engaged_event': [
        {'node': 'decide', 'owner': 'decide', 'reads': ['r', 'h0', 'attr', 'z', 'status', 'has', 'reads',
                                                          'slots', 'seen', 'revised', 'recalled'],
         'writes': ['operation'], 'boundary': 'discrete argmax over legal operations'},
        {'node': 'query', 'owner': 'composer', 'reads': ['r', 'h0', 'attr', 'status', 'slots', 'reads',
                                                          'visible candidates'], 'writes': ['key'],
         'boundary': 'discrete candidate or literal per 8-byte segment'},
        {'node': 'HARP resident ranking', 'owner': 'frozen', 'reads': ['key', 'resident table'],
         'writes': ['record'], 'boundary': 'discrete record selection'},
        {'node': 'interpret record', 'owner': 'observe', 'writes': ['status', 'attr', 'evidence']},
        {'node': 'fuse and gate evidence', 'owner': 'apra', 'writes': ['APRA stimulus']},
        {'node': 'APRA refinement', 'owner': 'frozen', 'writes': ['z', 'correction d']},
        {'node': 'store operand', 'owner': 'decide', 'writes': ['operand slot']},
        {'node': 'revise', 'owner': 'revision', 'writes': ['h0', 'r']},
        {'node': 'finish: copy pointer', 'owner': 'output', 'writes': ['latent'],
         'boundary': 'discrete candidate or computed'},
        {'node': 'finish: relation latent', 'owner': 'compute', 'writes': ['latent']},
        {'node': 'Decode', 'owner': 'frozen', 'writes': ['logits']},
    ],
    'state': {
        'single_slot_overwritten_by_each_read': ['record', 'has', 'attr', 'status', 'evidence'],
        'kept_one_step_back': ['z (z_before)', 'attr_prev and status_prev (R17 rows only)'],
        'bounded': {'operand slots': 4, 'query history': 16, 'R17 event rows': 8},
        'persistent_across_bytes': ['ERSA recurrent state', 'ERSA explicit bank (16 identity slots)',
                                    'resident HARP table', 'direct-path carrier'],
        'transaction_local': ['record', 'attr', 'status', 'evidence', 'z', 'd', 'slots', 'history', 'h0 revision', 'r'],
    },
    'bypasses': ['unengaged positions are answered by R13 alone',
                 'finish can copy any visible candidate without APRA (copy path)',
                 'the compute head reads operand slots and r directly (it can answer relations without APRA)'],
}


def parent(seed: int, r13: Path, checkpoint: Path | None):
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    tower.relational.load_state_dict(torch.load(r13 / f'compact_cost_0.05-{seed}.pt', map_location='cpu',
                                                weights_only=True))
    attach(tower, NativeConfig())
    if checkpoint is not None:
        load(tower, checkpoint)
    tower.set_mode(False)
    return tower


def load(tower, checkpoint: Path) -> None:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    named = dict(tower.named_parameters())
    with torch.no_grad():
        for name, value in payload['native'].items():
            named['relational.native.' + name].copy_(value)


def stage_changes(seed: int, r13: Path, parent_dir: Path) -> dict:
    log = json.loads((parent_dir / f'parent-{seed}.train.json').read_text())
    stages = log['stages']
    tower = parent(seed, r13, None)
    previous = {n: p.detach().clone() for n, p in ownership.named_native(tower)}
    out = []
    for stage in stages:
        load(tower, parent_dir / f"parent-{seed}-{stage['name']}.pt")
        current = {n: p.detach().clone() for n, p in ownership.named_native(tower)}
        by: dict = {}
        for name, value in current.items():
            delta = value - previous[name]
            row = by.setdefault(ownership.owner_of(name), [0, 0.0, 0])
            row[0] += bool(delta.any())
            row[1] += float(delta.pow(2).sum())
            row[2] += 1
        permitted = set(stage['owners'])
        changed = {o for o, (c, _, _) in by.items() if c}
        out.append({'stage': stage['name'], 'steps': stage['steps'], 'permitted': sorted(permitted),
                    'changed': {o: {'tensors_changed': c, 'tensors': n, 'l2_change': round(s ** 0.5, 4)}
                                for o, (c, s, n) in by.items() if c},
                    'changed_without_permission': sorted(changed - permitted),
                    'permitted_without_change': sorted(permitted - changed)})
        previous = current
    return {'seed': seed, 'schedule': 'R17 parent (R16 c_all2), half scale', 'measured_from': 'stage checkpoints',
            'stages': out}


def gradient_graph(tower) -> dict:
    """Which owners each supervised loss alone gives a nonzero gradient, over every family (ordinary training)."""
    for name, p in tower.named_parameters():
        p.requires_grad_(name.startswith('relational.native.'))
    reach: dict = collections.defaultdict(set)
    executed: collections.Counter = collections.Counter()
    positions = engaged = 0
    for i, family in enumerate(train.ALL):
        ep = train.episode(family, 1, 8, 8, 480_000 + i)
        for teacher in (1.0, 0.0):
            losses = engine.Losses()
            res = engine.run_episode(tower, ep, engine.Options(teacher=teacher, supervise=True, seed=i), losses)
            for loss in losses.items:
                value = losses.mean(loss)
                if not value.requires_grad:
                    continue
                params = [(n, p) for n, p in ownership.named_native(tower)]
                grads = torch.autograd.grad(value, [p for _, p in params], retain_graph=True, allow_unused=True)
                for (n, _), g in zip(params, grads):
                    if g is not None and g.abs().sum() > 0:
                        reach[loss].add(ownership.owner_of(n))
            if teacher == 0.0:
                action = res['action']
                positions += ep.x.numel()
                engaged += len(res['rows'])
                ops = action.get('ops')
                if ops is not None and len(res['rows']):
                    for k, label in enumerate(('query', 'store', 'refine', 'revise', 'finish', 'unresolved')):
                        executed[label] += int((ops == k).sum())
    return {'ordinary_training_gradient_reach': {k: sorted(v) for k, v in sorted(reach.items())},
            'autonomous_executions': {'bytes': positions, 'engaged_positions': engaged, **dict(executed),
                                      'ersa_steps_per_byte': 2, 'memory_interface_per_byte': 1,
                                      'engage_router_per_byte': 1}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--parent-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    tower = parent(args.seed, args.r13, args.parent_dir / f'parent-{args.seed}.pt')
    table = ownership.parameter_table(tower)
    frozen = collections.Counter()
    for name, p in tower.named_parameters():
        if not name.startswith('relational.native.'):
            key = 'R13 direct substrate (relational, not updated)' if name.startswith('relational.') else \
                'conserved frozen core'
            frozen[key] += p.numel()
    ownership_report = {**table, 'frozen_groups': dict(frozen),
                        'optimizer_membership': 'every native parameter in one AdamW group, weight decay 0; frozen '
                                                'and R13 parameters excluded (requires_grad False)',
                        'faculty': {o: ownership.FACULTY.get(o) for o in table['by_owner']}}
    (args.out / 'BASELINE_OWNERSHIP.json').write_text(json.dumps(ownership_report, indent=1) + '\n')
    (args.out / 'BASELINE_GRADIENT_GRAPH.json').write_text(json.dumps(
        {**gradient_graph(tower), 'stage_changes': stage_changes(args.seed, args.r13, args.parent_dir)},
        indent=1) + '\n')
    (args.out / 'BASELINE_CONTROL_GRAPH.json').write_text(json.dumps(CONTROL_GRAPH, indent=1) + '\n')
    print('audit written')


if __name__ == '__main__':
    main()
