#!/usr/bin/env python3
"""R4: differentiable execution and gradient ownership.

Explicit trainability and optimizer ownership, gradient presence for every
intended-trainable tensor across all paths, update and frozen conservation,
recurrent gradient continuity and truncation boundaries, the discrete-selection
contract, deterministic operators, exact optimizer/checkpoint restoration,
bounded memory, controlled optimization and hand-back to sessions. Synthetic
data: structural and optimization qualification only.
"""
from __future__ import annotations

import gc
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

SEED = 40001


def make_batch(seed, evidence=True, signal=True, rows=4, length=96, task='random'):
    """Deterministic synthetic batch; ``task='echo'`` makes y a fixed byte map of x (learnable)."""
    from elpis_unified.training import Batch, EvidenceTarget
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(32, 127, (rows, length), generator=g)
    y = torch.randint(32, 127, (rows, length), generator=g) if task == 'random' else 32 + (x - 32 + 7) % 95
    pages = torch.randint(32, 127, (16, 32), dtype=torch.uint8, generator=g)
    targets = ()
    if evidence:
        archive = torch.randint(32, 127, (1, 24 * 32), generator=g)
        targets = (EvidenceTarget(0, 70, archive, x[0:1, 47:71], 5), EvidenceTarget(2, 30, archive, x[2:3, 7:31], 11))
    values = torch.linspace(-1, 1, rows) if signal else None
    return Batch(x, y, pages=pages, signal=values, evidence=targets)


def tensor_count():
    gc.collect()
    return sum(1 for o in gc.get_objects() if issubclass(type(o), torch.Tensor))


def rss_mb():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) / 1024
    return float('nan')


def main() -> int:
    suite = Suite('q4_gradients', 'R4', seed=SEED)
    torch.manual_seed(SEED)
    from elpis_unified.config import TowerConfig
    from elpis_unified.session import TowerSession
    from elpis_unified.tower import UnifiedTower
    from elpis_unified.training import FROZEN_POLICY, Trainer, TrainingConfig

    cases = (('default', TowerConfig(), False), ('full', TowerConfig.full(), True))

    # -------------------------------------------------- ownership and trainability
    for label, config, evidence in cases:
        trainer = Trainer(UnifiedTower(config), TrainingConfig(tbptt=48))
        tower = trainer.tower
        names = [n for n, _ in tower.named_parameters()]
        frozen, trainable = trainer.policy['frozen'], trainer.policy['trainable']
        suite.check(sorted(trainable + list(frozen)) == sorted(names) and
                    all(tower.get_parameter(n).requires_grad for n in trainable) and
                    not any(tower.get_parameter(n).requires_grad for n in frozen),
                    f'{label}: every parameter is either trainable or frozen with a stated reason',
                    frozen=frozen)
        dense = [id(p) for g in trainer.dense.param_groups for p in g['params']]
        sparse = [] if trainer.sparse is None else [id(p) for g in trainer.sparse.param_groups for p in g['params']]
        suite.check(not set(dense) & set(sparse) and len(set(dense + sparse)) == len(dense + sparse) and
                    set(dense + sparse) == {id(tower.get_parameter(n)) for n in trainable},
                    f'{label}: optimizers own exactly the trainable parameters, each once')
        suite.check(len(sparse) == (0 if config.lexical is None else 1),
                    f'{label}: the sparse optimizer owns exactly the PLE row table')

        # -------------------------------------------------- gradient presence
        batch = make_batch(1, evidence=evidence)
        report = trainer.backward([batch])
        grads = trainer.gradient_report()
        missing = [n for n, g in grads.items() if g is None or g == 0.0 or g != g or g == float('inf')]
        suite.check(not missing, f'{label}: every trainable tensor receives a finite, non-zero gradient',
                    missing=missing)
        suite.check(all(tower.get_parameter(n).grad is None for n in frozen),
                    f'{label}: frozen parameters accumulate no gradient')
        by_component = {}
        for n, g in grads.items():
            by_component.setdefault('.'.join(n.split('.')[:2]), []).append(g)
        suite.metric(f'{label}_gradient_norm_range', {k: [min(v), max(v)] for k, v in by_component.items()})
        active_tensors = sum(tower.get_parameter(n).numel() for n, g in grads.items() if g)
        dense_of = lambda p: p.grad.to_dense() if p.grad.is_sparse else p.grad  # noqa: E731
        active_elements = sum(int((dense_of(p) != 0).sum()) for p in tower.parameters() if p.grad is not None)
        suite.metric(f'{label}_parameter_counts', {
            'total': sum(p.numel() for p in tower.parameters()),
            'trainable': sum(tower.get_parameter(n).numel() for n in trainable),
            'active_tensors': active_tensors, 'active_elements': active_elements})
        suite.metric(f'{label}_first_batch', report)

        # -------------------------------------------------- update and conservation
        before = {n: p.detach().clone() for n, p in tower.named_parameters()}
        touched_rows = None
        if trainer.sparse is not None:
            table = tower.lexical.ple.table.weight
            touched_rows = (table.grad.to_dense() != 0).any(1)
        trainer.step([batch])
        unchanged = [n for n in trainable if torch.equal(before[n], tower.get_parameter(n))]
        suite.check(not unchanged, f'{label}: one optimizer step changes every trainable tensor',
                    unchanged=unchanged)
        if touched_rows is not None:
            changed_rows = (tower.lexical.ple.table.weight != before['lexical.ple.table.weight']).any(1)
            suite.check(bool((changed_rows <= touched_rows).all()) and bool(changed_rows.any()),
                        'sparse updates touch only rows that received gradient',
                        changed=int(changed_rows.sum()), touched=int(touched_rows.sum()))
        for i in range(2, 5):
            trainer.step([make_batch(i, evidence=evidence)])
        suite.check(all(torch.equal(before[n], tower.get_parameter(n)) for n in frozen),
                    f'{label}: frozen parameters are bitwise conserved over several steps')
        suite.check(torch.equal(tower.geometry.key, UnifiedTower(config).geometry.key) and
                    torch.equal(tower.core.backbone.walsh, UnifiedTower(config).core.backbone.walsh),
                    f'{label}: deterministic operator tables are buffers and are not learned')

    joint = Trainer(UnifiedTower(), TrainingConfig(train_correction=True))
    joint.backward([make_batch(3, evidence=False)])
    correction = {n: g for n, g in joint.gradient_report().items() if n.startswith('core.correction.')}
    suite.check(len(correction) == 4 and all(correction.values()),
                'joint (fixed-profile) training unfreezes and trains core.correction', grads=correction)

    # -------------------------------------------------- recurrent gradient continuity
    tower = UnifiedTower().train()
    leaves = []

    def leaf_hook(module, args, out):
        leaf = out.detach().requires_grad_(True)
        leaves.append(leaf)
        return leaf
    handle = tower.core.backbone.embed.register_forward_hook(leaf_hook)
    x = make_batch(5, evidence=False).x
    h, _, _, state = tower.features(x, chunk=16)
    tower.core.read(tower.latent(h[:, -4:].reshape(-1, 128))).logsumexp(-1).sum().backward()
    early = float(leaves[0].grad.norm())
    suite.check(len(leaves) == 6 and early > 0,
                'late-position loss reaches first-chunk inputs through the recurrent state', first_chunk_grad=early)
    leaves.clear()
    from elpis_unified.training import detach_state
    _, _, _, state = tower.features(x[:, :48], chunk=16)
    first = list(leaves)
    detach_state(state)
    suite.check(all(t.grad_fn is None for t in state.cells + state.tails), 'truncation boundary drops the graph')
    h, _, _, _ = tower.features(x[:, 48:], state=state, chunk=16)
    tower.core.read(tower.latent(h[:, -4:].reshape(-1, 128))).logsumexp(-1).sum().backward()
    suite.check(all(leaf.grad is None for leaf in first) and leaves[-1].grad is not None,
                'no gradient crosses the explicit truncation boundary')
    handle.remove()
    with torch.no_grad():
        reference = UnifiedTower().train()
        whole = reference.features(x)[0]
        state = reference.new_state(len(x))
        parts = torch.cat([reference.features(x[:, i:i + 32], state=state)[0] for i in (0, 32, 64)], 1)
    suite.check(float((whole - parts).abs().max()) <= 1e-5, 'windowing does not change the numerical state',
                error=float((whole - parts).abs().max()))

    # -------------------------------------------------- discrete selection contract
    tower = UnifiedTower(TowerConfig.full()).train()
    batch = make_batch(7)
    target = batch.evidence[0]
    h = torch.randn(1, 128, generator=torch.Generator().manual_seed(2)) * 0.5
    with torch.no_grad():
        hard_z, hard_trace = tower.evidence_refine(h, target.archive, target.query)
    soft_z, soft_trace = tower.evidence_refine(h, target.archive, target.query)
    gap = float((soft_z.detach() - hard_z).abs().max())
    suite.check(soft_trace['path'] == hard_trace['path'] and gap <= 1e-5,
                'training forward takes the hard inference path (straight-through gradient only)', gap=gap)
    tower.zero_grad(set_to_none=True)
    soft_z.sum().backward()
    address = [p.grad for p in tower.evidence.addressing.parameters()]
    suite.check(all(g is not None and float(g.abs().sum()) > 0 for g in address),
                'the page proposal bank receives gradient through the selection without a retrieval loss')

    # -------------------------------------------------- checkpoint and optimizer restoration
    suite.check(not torch.are_deterministic_algorithms_enabled(),
                'the trainer restores the caller determinism setting after each step')
    for label, config, evidence in cases:
        batches = [make_batch(100 + i, evidence=evidence, task='echo') for i in range(6)]
        full_run = Trainer(UnifiedTower(config), TrainingConfig(tbptt=48))
        full_losses = [full_run.step([b])['loss'] for b in batches]
        first_half = Trainer(UnifiedTower(config), TrainingConfig(tbptt=48))
        losses = [first_half.step([b])['loss'] for b in batches[:3]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trainer.pt'
            first_half.save(path)
            resumed = Trainer.load(path, tower=UnifiedTower(config).train())
            losses += [resumed.step([b])['loss'] for b in batches[3:]]
            same = all(torch.equal(a, b) for a, b in zip(full_run.tower.state_dict().values(),
                                                         resumed.tower.state_dict().values()))
            suite.check(same and losses == full_losses and resumed.step_count == 6,
                        f'{label}: resumed training is bitwise identical to uninterrupted training',
                        losses=losses, expected=full_losses)
            payload = torch.load(path, weights_only=True)
            payload['model']['core.backbone.final.weight'][0] += 1
            torch.save(payload, path)
            suite.expect_raise(lambda: Trainer.load(path), RuntimeError, f'{label}: altered checkpoint rejected',
                               match='digest')

    # -------------------------------------------------- controlled optimization and memory
    for label, config, evidence in cases:
        trainer = Trainer(UnifiedTower(config), TrainingConfig(tbptt=48))
        fixed = make_batch(11, evidence=evidence, task='echo')
        start = trainer.evaluate([fixed])
        trainer.step([fixed])
        counts, rss = [], []
        for i in range(30):
            trainer.step([fixed])
            if i in (4, 29):
                counts.append(tensor_count())
                rss.append(rss_mb())
        end = trainer.evaluate([fixed])
        suite.check(end['byte_ce'] < start['byte_ce'] * 0.7,
                    f'{label}: controlled optimization reduces the fixed-batch loss',
                    start=start['byte_ce'], end=end['byte_ce'])
        suite.check(counts[1] <= counts[0] and rss[1] - rss[0] < 64,
                    f'{label}: repeated steps retain no growing graph or tensors', tensors=counts, rss_mb=rss)
        suite.metric(f'{label}_optimization', {'start': start, 'end': end, 'rss_mb': rss, 'live_tensors': counts})

        # -------------------------------------------------- hand-back to inference
        tower = trainer.close()
        session = TowerSession(tower)
        session.admit_initial(fixed.pages.expand(1, -1, -1)[0] if fixed.pages.ndim == 3 else fixed.pages,
                              fixed.pages[0, :24])
        session.step('direct')
        suite.check(not tower.training and session.commits == 1,
                    f'{label}: a trained tower seals into a working inference session')
        session.retire()

    suite.metric('frozen_policy', dict(FROZEN_POLICY))
    suite.metric('torch_threads', torch.get_num_threads())
    suite.metric('pid_rss_mb', rss_mb())
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
