#!/usr/bin/env python3
"""R6: shared expert substrate and MoE integration.

Ownership and accounting, reference routing, neutral/disabled paths (forward,
sessions, traced plan), bounded residuals, gradient attribution, utilization,
the predecessor's recorded negative results, and a controlled placement
comparison: experts trained on a frozen base at matched budgets, with ablation.
Synthetic data: mechanism and optimization evidence only.

Predeclared contribution gate: for each task and seed, at least one placement
lowers held-out byte cross-entropy by >= 5% of the frozen base, and disabling
that placement restores the base loss exactly.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 40001
SITES = ('observe', 'orient', 'decide', 'cross', 'geometry', 'decode')
BASE_STEPS, EXPERT_STEPS, TASKS, SEEDS = 80, 120, ('smallsum', 'delay4'), (40001, 7)
MIN_RELATIVE_GAIN = 0.05
# Recorded predecessor results (UCB/QUALIFICATION_MATRIX.json): L1 1.5549->1.6391, L2 1.4040->1.4980.
RECORDED_NEGATIVE = {'L1': (1.5549, 1.6391), 'L2': (1.4040, 1.4980)}


def batch(seed, task, rows=8, length=64):
    from elpis_unified.training import Batch
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(32, 48 if task == 'smallsum' else 127, (rows, length), generator=g)
    shifted = x.clone()
    k = 1 if task == 'smallsum' else 4
    shifted[:, k:] = x[:, :-k]
    y = 32 + (x - 32 + shifted - 32) % 16 if task == 'smallsum' else shifted
    return Batch(x, y, pages=torch.randint(32, 127, (16, 32), dtype=torch.uint8, generator=g),
                 signal=torch.linspace(-1, 1, rows))


def tower(sites=None, seed=SEED, routing='top2', full=False, **changes):
    from elpis_unified import ExpertConfig, TowerConfig, UnifiedTower
    experts = None if sites is None else ExpertConfig(sites=sites, routing=routing)
    make = TowerConfig.full if full else TowerConfig
    return UnifiedTower(make(seed=seed, experts=experts, **changes))


def sealed(t):
    t.eval().requires_grad_(False)
    t.authority.capture()
    return t


def nonzero_down(t, scale=0.02, seed=3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        t.experts.bank.down.normal_(0, scale, generator=g)
    return t


def session_logits(t, pages, *, specialized=False):
    from elpis_unified.session import TowerSession
    session = TowerSession(t, specialized=specialized)
    prompt = pages[0, :24]
    session.admit_initial(pages, prompt)
    out = []
    for i in range(3):
        ticket, logits, _ = session.hypothesize('direct')
        out.append(logits)
        session.commit(ticket, torch.tensor([[65 + i]]))
    session.observe(prompt)
    ticket, logits = session.prepare_refined()
    out.append(logits)
    session.commit(ticket, torch.tensor([[70]]))
    if t.evidence is not None:
        ticket, logits = session.prepare_recurrent()
        out.append(logits)
        session.commit(ticket, torch.tensor([[71]]))
    session.retire()
    return torch.cat(out)


def forward_logits(t, x, pages, signal=None, state=None):
    with torch.no_grad():
        return t(x, pages, signal=signal, state=state)[0]


def ownership(suite):
    from elpis_unified import checkpoint, inventory
    base, expert = tower(full=True), tower(SITES, full=True)
    suite.check(base.experts is None and not any(n.startswith('experts') for n, _ in base.named_parameters()),
                'the default tower owns no expert parameters')
    names = [n for n, _ in expert.named_parameters()]
    suite.check(len(names) == len(set(names)) and len({id(p) for p in expert.parameters()}) == len(names),
                'every expert parameter is registered exactly once')
    base_state, expert_state = base.state_dict(), expert.state_dict()
    suite.check(all(torch.equal(v, expert_state[k]) for k, v in base_state.items()),
                'enabling experts does not change any other initial weight')
    suite.check(sum(n.startswith('experts.bank.') for n in names) == 3,
                'one shared bank (up, down, router) serves every site')
    acc = expert.experts.accounting()
    measured = sum(p.numel() for n, p in expert.named_parameters() if n.startswith('experts.'))
    active = 2 * (expert.experts.bank.up[0].numel() + expert.experts.bank.down[0].numel()) \
        + expert.experts.bank.router.weight.numel() + 128
    suite.check(acc['total_parameters'] == measured and acc['active_per_row'] == active,
                'total and active parameter accounting match the tensors', **acc)
    records = [m for m in inventory.parameter_inventory(expert)['modules'] if m['component'] == 'expert substrate']
    suite.check(records and sum(m['parameters'] for m in records) == measured, 'the inventory attributes experts')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'experts.pt'
        checkpoint.save_tower(expert, path)
        loaded, _ = checkpoint.load_tower(path)
        x = torch.randint(32, 127, (2, 64), generator=torch.Generator().manual_seed(4))
        pages = batch(1, 'delay4').pages
        suite.check(loaded.config == expert.config and checkpoint.state_digest(checkpoint.cpu_state(loaded))
                    == checkpoint.state_digest(checkpoint.cpu_state(expert)) and
                    torch.equal(forward_logits(loaded.eval(), x, pages), forward_logits(expert.eval(), x, pages)),
                    'expert configuration and weights round-trip exactly')
    total = sum(p.numel() for p in expert.parameters())
    suite.metric('parameters', {'full_without_experts': sum(p.numel() for p in base.parameters()),
                                'full_with_experts': total, 'experts': acc})


def routing(suite):
    from elpis_unified.experts import _rms
    t = nonzero_down(tower(('orient',)), scale=0.02)
    bank, norm = t.experts.bank, t.experts.norms['orient']
    x = torch.randn(64, 128, generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        inp = norm(x)
        scores = inp @ bank.router.weight.T
        values, ids = scores.topk(2, dim=-1)
        weights = values.softmax(-1)
        expected = torch.zeros_like(x)
        for row in range(len(x)):
            for slot in range(2):
                i = int(ids[row, slot])
                gate, value = (inp[row] @ bank.up[i].T).chunk(2)
                expected[row] += weights[row, slot] * (bank.down[i] @ (torch.nn.functional.silu(gate) * value))
        expected = expected * (t.config.experts.cap * _rms(x) / _rms(expected)).clamp(max=1)
        actual = t.experts.residual('orient', x)
    suite.check(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5),
                'top-2 routing matches an independent reference (selection, gates, SwiGLU, cap)',
                max_error=float((actual - expected).abs().max()))
    selected, _ = bank.selection(inp)
    suite.check(torch.equal(selected, ids), 'the bank selects the two highest router scores')
    suite.check(len({tuple(sorted(r)) for r in ids.tolist()}) >= 3, 'selection is state conditioned')

    hybrid = nonzero_down(tower(('orient',), routing='hybrid'))
    with torch.no_grad():
        h_ids, _ = hybrid.experts.bank.selection(hybrid.experts.norms['orient'](x))
        scores = hybrid.experts.norms['orient'](x) @ hybrid.experts.bank.router.weight.T
    suite.check(bool((h_ids[:, 0] == 0).all()) and torch.equal(h_ids[:, 1], scores[:, 1:].argmax(-1) + 1),
                'hybrid routing keeps expert 0 and adds the best routed expert')

    again = nonzero_down(tower(('orient',)), scale=0.02)
    with torch.no_grad():
        suite.check(torch.equal(again.experts.residual('orient', x), actual) and
                    torch.equal(again.experts.bank.selection(again.experts.norms['orient'](x))[0], ids),
                    'expert selection and output are reproducible')

    one = x[:1]
    t.experts.bank.down.requires_grad_(True)
    t.experts.residual('orient', one).sum().backward()
    used = set(bank.selection(norm(one))[0].flatten().tolist())
    grads = bank.down.grad.flatten(1).abs().sum(1)
    suite.check(all((float(grads[i]) > 0) == (i in used) for i in range(len(grads))),
                'sparse routing: only the selected experts receive gradient')


def neutrality(suite):
    base, expert = sealed(tower(full=True)), sealed(tower(SITES, full=True))
    x = torch.randint(32, 127, (2, 80), generator=torch.Generator().manual_seed(2))
    b = batch(3, 'delay4', rows=2)
    signal = torch.tensor([0.5, -0.5])
    suite.check(torch.equal(forward_logits(base, x, b.pages, signal), forward_logits(expert, x, b.pages, signal)),
                'fresh experts are exactly neutral in the training forward')
    suite.check(torch.equal(session_logits(base, b.pages), session_logits(expert, b.pages)),
                'fresh experts are exactly neutral in direct, refined and recurrent sessions')

    loud_base, loud = sealed(tower(full=True)), tower(SITES, full=True)
    sealed(nonzero_down(loud))
    reference = session_logits(loud_base, b.pages)
    enabled = session_logits(loud, b.pages)
    loud.experts.disabled = set(SITES)
    disabled = session_logits(loud, b.pages)
    suite.check(not torch.equal(enabled, reference) and torch.equal(disabled, reference),
                'disabling every site restores the base outputs exactly')

    paths = {
        'observe': lambda t: session_logits(t, b.pages)[3],
        'orient': lambda t: forward_logits(t, x, None),
        'decide': lambda t: forward_logits(t, x, None),
        'cross': lambda t: forward_logits(t, x, None),
        'decode': lambda t: forward_logits(t, x, None),
        'geometry': lambda t: forward_logits(t, x[:, 40:], None, signal, state=_warm(t, x[:, :40])),
    }
    for site, run in paths.items():
        loud.experts.disabled = set(SITES) - {site}
        on = run(loud)
        loud.experts.disabled = set(SITES)
        off = run(loud)
        suite.check(not torch.equal(on, off), f'site {site} affects its path when enabled alone')
    loud.experts.disabled = set(SITES) - {'decide'}
    on = session_logits(loud, b.pages)[4]
    loud.experts.disabled = set(SITES)
    suite.check(not torch.equal(on, session_logits(loud, b.pages)[4]),
                'the decide site acts inside the evidence recurrence hops')
    loud.experts.disabled = set()

    plain, mod = sealed(tower()), sealed(nonzero_down(tower(('orient', 'decode'))))
    plain.install_inference_plan()
    mod.install_inference_plan()
    pages = b.pages
    eager, special = session_logits(mod, pages), session_logits(mod, pages, specialized=True)
    suite.check(not mod.plan_eligible('one', None) and plain.plan_eligible('one', None)
                and torch.equal(eager, special), 'active experts bypass the traced plan (specialized == canonical)')
    mod.experts.disabled = {'orient', 'decode'}
    suite.check(mod.plan_eligible('one', None)
                and torch.equal(session_logits(mod, pages, specialized=True), session_logits(plain, pages,
                                                                                             specialized=True)),
                'with experts disabled the traced plan serves the base outputs')


def _warm(t, prefix):
    state = t.new_state(len(prefix))
    with torch.no_grad():
        t.orient(prefix, state)
    return state


def bounds_and_gradients(suite):
    from elpis_unified.experts import _rms
    from elpis_unified.training import EvidenceTarget, Trainer, TrainingConfig
    big = nonzero_down(tower(SITES), scale=5.0)
    x = torch.randn(32, 128, generator=torch.Generator().manual_seed(6))
    ratios = {}
    with torch.no_grad():
        for site in SITES:
            ratios[site] = float((_rms(big.experts.residual(site, x)) / _rms(x)).max())
    suite.check(all(v <= big.config.experts.cap + 1e-6 for v in ratios.values()),
                'every residual is bounded to cap x target RMS even with large weights', max_ratios=ratios)

    t = tower(SITES, full=True)
    trainer = Trainer(t, TrainingConfig(tbptt=32))
    data = batch(11, 'delay4', rows=4)
    archive = torch.randint(32, 127, (1, 24 * 32), generator=torch.Generator().manual_seed(12))
    data.evidence = (EvidenceTarget(0, 40, archive, data.x[0:1, 17:41], 5),)
    trainer.step([data])
    t.experts.reset_usage()
    trainer.backward([data])
    grads = t.experts.gradient_attribution()
    report = {n: g for n, g in trainer.gradient_report().items() if n.startswith('experts.')}
    suite.check(report and all(g is not None and g > 0 and g < float('inf') for g in report.values()),
                'every expert tensor receives finite nonzero gradient after the first step', report=report)
    usage = t.experts.usage()
    used = {i for site in usage.values() for i, c in enumerate(site['selections']) if c}
    suite.check(all((g > 0) == (i in used) for i, g in enumerate(grads['per_expert'])),
                'gradient attribution is zero exactly for experts that were never selected')
    suite.metric('gradient_attribution', grads)
    suite.metric('usage_one_batch', usage)
    suite.check(all(u['rows'] > 0 for u in usage.values()), 'every site was exercised and instrumented')
    suite.check(all(u['contribution_rms_ratio'] <= t.config.experts.cap + 1e-6 for u in usage.values()),
                'measured contribution ratios respect the cap at every site')
    frozen = Trainer(tower(SITES, full=True), TrainingConfig(only=('experts.',)))
    suite.check(all(n.startswith('experts.') for n in frozen.policy['trainable']) and frozen.policy['trainable'],
                'TrainingConfig.only trains the expert substrate alone')


def recorded_negatives(suite):
    sys.path.insert(0, str(ROOT / 'UCB' / 'src'))
    try:
        from learning.bounded_training import train_candidate
        measured = {}
        for level, (first, last) in RECORDED_NEGATIVE.items():
            r = train_candidate(level, steps=80, seed=1)
            measured[level] = (round(r['train_first'], 4), round(r['train_last'], 4), r['learned'])
    finally:
        sys.path.remove(str(ROOT / 'UCB' / 'src'))
    suite.check(all(measured[k][:2] == v and measured[k][2] is False for k, v in RECORDED_NEGATIVE.items()),
                'the predecessor negative learning results reproduce exactly (L1, L2; seed 1, 80 steps)',
                measured=measured)
    suite.metric('predecessor_negative_results', measured)


def placements(suite):
    from elpis_unified.training import Trainer, TrainingConfig
    configs = {s: (s,) for s in SITES}
    configs['all'] = SITES
    configs['orient_hybrid'] = ('orient',)
    results = {}
    for task in TASKS:
        for seed in SEEDS:
            key = f'{task}/seed{seed}'
            base = tower(seed=seed)
            trainer = Trainer(base, TrainingConfig(tbptt=32))
            for step in range(BASE_STEPS):
                trainer.step([batch(seed * 10_000 + step, task)])
            held = [batch(seed * 10_000 + 9_000 + i, task) for i in range(3)]
            base_eval = trainer.evaluate(held)
            base_state = {k: v.clone() for k, v in base.state_dict().items()}
            row = {'base_ce': base_eval['byte_ce'], 'base_accuracy': base_eval['byte_accuracy'], 'placements': {}}
            for name, sites in configs.items():
                t = tower(sites, seed=seed, routing='hybrid' if name == 'orient_hybrid' else 'top2')
                missing, unexpected = t.load_state_dict(base_state, strict=False)
                assert not unexpected and all(k.startswith('experts.') for k in missing)
                substrate = Trainer(t, TrainingConfig(tbptt=32, only=('experts.',)))
                for step in range(EXPERT_STEPS):
                    substrate.step([batch(seed * 10_000 + 1_000 + step, task)])
                t.experts.reset_usage()
                after = substrate.evaluate(held)
                usage = t.experts.usage()
                t.experts.disabled = set(sites)
                ablated = substrate.evaluate(held)
                t.experts.disabled = set()
                gain = (base_eval['byte_ce'] - after['byte_ce']) / base_eval['byte_ce']
                row['placements'][name] = {
                    'held_ce': after['byte_ce'], 'held_accuracy': after['byte_accuracy'],
                    'relative_gain': gain, 'ablated_ce': ablated['byte_ce'],
                    'ablation_restores_base': ablated['byte_ce'] == base_eval['byte_ce'],
                    'trainable_parameters': sum(p.numel() for p in t.parameters() if p.requires_grad),
                    'expert_rows_on_held': sum(u['rows'] for u in usage.values()),     # execution budget
                    'usage': {s: {k: u[k] for k in ('rows', 'utilization', 'load_entropy', 'routing_entropy',
                                                     'contribution_rms_ratio', 'capped_fraction',
                                                     'zero_target_fraction')}
                              for s, u in usage.items()},
                }
                print(f'  {key:18s} {name:14s} base {base_eval["byte_ce"]:.4f} -> {after["byte_ce"]:.4f} '
                      f'(gain {gain:+.1%}), ablated {ablated["byte_ce"]:.4f}', flush=True)
            single = {n: p['relative_gain'] for n, p in row['placements'].items() if n != 'all'}
            row['best_single_site'] = max(single, key=single.get)                # execution matched
            results[key] = row
            best = max(row['placements'], key=lambda n: row['placements'][n]['relative_gain'])
            top = row['placements'][best]
            suite.check(all(p['ablation_restores_base'] for p in row['placements'].values()),
                        f'{key}: disabling experts restores the frozen base loss exactly')
            suite.check(top['relative_gain'] >= MIN_RELATIVE_GAIN,
                        f'{key}: a placement contributes >= {MIN_RELATIVE_GAIN:.0%} held-out improvement',
                        best=best, gain=top['relative_gain'])
    suite.metric('placements', results)
    negative = sorted({f'{key}:{name}' for key, row in results.items() for name, p in row['placements'].items()
                       if p['relative_gain'] < 0.01})
    suite.metric('placements_without_contribution', negative)
    suite.note(f'Placements with < 1% held-out gain (negative results, preserved): {negative or "none"}')
    suite.note('On these fixtures decide and decode are the same computation (both transform the one-hop APRA '
               'latent with identically initialized norms); they differ only when evidence hops run.')
    suite.note('observe and geometry receive inputs that carry no target information here (random pages, ramp '
               'signal). Their near-zero gains are not evidence about their utility.')
    suite.note('The "all" placement shares one bank but runs it once per enabled site, so it is not '
               'execution-budget matched with single sites (see expert_rows_on_held).')
    suite.note('Post-hoc diagnostic (not a gate): tools/probe_expert_budget.py.')


def main() -> int:
    suite = Suite('q6_experts', 'R6', seed=SEED)
    torch.manual_seed(SEED)
    suite.run_groups([('ownership', ownership), ('routing', routing), ('neutrality', neutrality),
                      ('bounds_gradients', bounds_and_gradients), ('recorded_negatives', recorded_negatives),
                      ('placements', placements)])
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
