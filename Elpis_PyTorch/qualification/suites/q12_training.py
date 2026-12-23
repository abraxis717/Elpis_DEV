#!/usr/bin/env python3
"""R12D: frozen-faculty training mechanics: ownership, gradients, recurrence, determinism and resume.

Learned quality is measured by the experiments (tools/relational_experiments.py), not here.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()


def build(torch, config=None, seed=40001):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    return UnifiedTower(TowerConfig(seed=seed, relational=config or RelationalConfig()))


def params(torch, tower):
    return torch.cat([p.detach().flatten() for p in tower.relational.parameters()]).clone()


def main() -> int:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from elpis_unified.relational import RelationalConfig, fixtures, forward
    from elpis_unified.relational.training import FrozenTrainer, TrainSpec, evaluate, frozen_digest
    suite = Suite('q12_training', 'R12', seed=40001)

    tower = build(torch)
    trainer = FrozenTrainer(tower, TrainSpec(steps=64, curriculum=()))
    optimized = {id(p) for group in trainer.optimizer.param_groups for p in group['params']}
    relational = {id(p) for p in tower.relational.parameters()}
    suite.check(optimized == relational, 'the optimizer owns exactly the relational parameters')
    suite.check(all(not p.requires_grad for n, p in tower.named_parameters() if not n.startswith('relational.')),
                'every faculty parameter is frozen')
    before = frozen_digest(tower, trainer.frozen_names)
    buffers = {n: b.clone() for n, b in tower.named_buffers()}
    history = trainer.train(24)
    suite.check(all(torch.isfinite(torch.tensor(h['loss'])) for h in history), 'finite training losses')
    conservation = trainer.frozen_conservation()
    suite.check(conservation['unchanged'] and conservation['before'] == before
                and all(torch.equal(b, buffers[n]) for n, b in tower.named_buffers()),
                'frozen parameters and buffers are unchanged after training', **conservation)
    suite.metric('frozen_parameters', conservation['frozen_parameters'])
    suite.metric('trainable_parameters', conservation['trainable_parameters'])

    ep = fixtures.chain(7, rows=4)
    trainer.backward(ep, 30)
    report = trainer.gradient_report()
    suite.check(not report['frozen_parameters_with_gradient'], 'no frozen parameter receives a gradient')
    suite.check(all(report['faculty'][f] > 0 and torch.isfinite(torch.tensor(report['faculty'][f]))
                    for f in ('orient', 'observe', 'decide', 'act')),
                'nonzero finite gradients attribute to the orient, observe, decide and act interfaces',
                faculty=report['faculty'])
    heads = {k: v for k, v in report['relationship_head'].items() if v is not None}
    suite.check(all(heads.get(h, 0) > 0 for h in ('orient_route', 'orient_query', 'observe_evidence',
                                                   'decide_correct', 'decide_continue', 'decide_query',
                                                   'act_integrate')),
                'retrieval, evidence, continuation, query and integration interfaces receive gradients',
                heads=heads)
    suite.metric('gradient_by_faculty', report['faculty'])

    # temporal and geometric interpretation and publication relationships
    ep = fixtures.temporal(9, rows=4)
    trainer.backward(ep, 31)
    report = trainer.gradient_report()
    suite.check(report['relationship_head']['temporal_condition'] > 0
                and report['relationship_head']['geometry_condition'] > 0,
                'temporal and geometry interfaces receive gradients',
                heads={k: report['relationship_head'][k] for k in ('temporal_condition', 'geometry_condition')})

    # recurrent continuity: the loss at later positions reaches the publications made earlier
    tower.relational.zero_grad()
    with torch.no_grad():
        tower.relational.faculties['state'].heads['state_recall'].weight.add_(0.05)
    ep = fixtures.register_lookup(3, rows=4)
    trace = forward.run(tower, ep)
    trace.write_o.retain_grad(), trace.write_e.retain_grad()
    logits = forward.plan_logits(tower, trace)
    expected = (trace.plan_probabilities()[..., None] * logits).sum(0)
    later = ep.mask & (ep.horizon >= 8)
    loss = torch.nn.functional.cross_entropy(expected[later], ep.y[later])
    grads = torch.autograd.grad(loss, (trace.write_e,), retain_graph=False)[0]
    suite.check(float(grads[:, 0].abs().sum()) > 0,
                'the loss 8 or more positions later reaches the publication decision at position 0',
                gradient=float(grads[:, 0].abs().sum()))

    # recurrence through ERSA itself (observe.stimulate)
    stim = build(torch, RelationalConfig(relationships=RelationalConfig().relationships + ('observe.stimulate',)))
    st = FrozenTrainer(stim, TrainSpec(steps=16, curriculum=()))
    with torch.no_grad():
        stim.relational.faculties['observe'].heads['observe_stimulate'].weight.add_(0.05)
        stim.relational.faculties['orient'].heads['orient_route'].bias.fill_(2.0)
    ep = fixtures.lookup(4, rows=2)
    trace = forward.run(stim, ep, decisions='soft')
    stimulus_param = stim.relational.faculties['observe'].heads['observe_stimulate'].weight
    g = torch.autograd.grad(trace.h[:, -1].pow(2).sum(), stimulus_param)[0]
    suite.check(float(g.abs().sum()) > 0,
                'the last orientation depends differentiably on stimulation at earlier steps (recurrent gradient)',
                gradient=float(g.abs().sum()))
    st.close()

    # deterministic initialization and training
    a, b = build(torch), build(torch)
    suite.check(torch.equal(params(torch, a), params(torch, b)), 'deterministic initialization')
    ta, tb = FrozenTrainer(a, TrainSpec(steps=64)), FrozenTrainer(b, TrainSpec(steps=64))
    ta.train(10), tb.train(10)
    suite.check(torch.equal(params(torch, a), params(torch, b)), 'deterministic training for one configuration')

    # exact resume, for two routing methods
    for method in ('expected', 'reinforce'):
        spec = TrainSpec(steps=64, method=method)
        full = build(torch)
        t_full = FrozenTrainer(full, spec)
        t_full.train(12)
        half = build(torch)
        t_half = FrozenTrainer(half, spec)
        t_half.train(6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ck.pt'
            t_half.save(path)
            resumed = FrozenTrainer.load(path, build(torch))
        resumed.train(6)
        suite.check(torch.equal(params(torch, full), params(torch, resumed.tower)) and resumed.step_count == 12,
                    f'{method}: a resumed run equals the uninterrupted run bit for bit')
    spec = TrainSpec(steps=8)
    half = build(torch)
    t_half = FrozenTrainer(half, spec)
    t_half.train(2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'ck.pt'
        t_half.save(path)
        suite.expect_raise(lambda: FrozenTrainer.load(path, build(torch, seed=7)), RuntimeError,
                           'a checkpoint refuses a tower with different frozen faculties')

    # training and serving are separate: closing seals the tower, evaluation takes hard decisions
    sealed = trainer.close()
    suite.check(all(not p.requires_grad for p in sealed.parameters()), 'closing the trainer freezes every parameter')
    result = evaluate(sealed, [fixtures.local(1, rows=2)])
    suite.check(set(result['kinds']) == {'local'}, 'serving evaluation runs on the sealed tower')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
