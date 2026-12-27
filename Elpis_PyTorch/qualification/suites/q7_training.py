#!/usr/bin/env python3
"""R7: controlled training and component utilization on synthetic fixtures.

Reduced-scale CPU optimization evidence on deterministic synthetic data. It shows
whether training uses a component, not that anything generalizes.

Gates (pass/fail, written before the recorded run):
  harness    the runner writes its artifacts; a resumed run equals an uninterrupted
             one bit for bit; the same seed gives the same weights; two identical
             micro-batches accumulate to the single-batch gradient
  training   finite losses and gradients; every model trained with its component
             improves held-out cross-entropy over initialization
  fixtures   no model trained without a component beats that task's blind bound by
             more than 0.10 accuracy (otherwise the fixture leaks)
  ablation   an ablated evaluation leaves no trace
  memory     resident set grows by at most 100 MB over the second half of a run

Utilization is measured, never gated. Classification, fixed here:
  used     ablating the component costs >= 0.10 held-out accuracy AND the model
           trained with it beats the model trained without it by >= 0.10
  partial  exactly one of those
  unused   neither
"""
from __future__ import annotations

import io
import json
import contextlib
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))

SEEDS, STEPS, MARGIN, RSS_LIMIT = (40001, 7), 400, 0.10, 100 * 2 ** 20
PURITY_STEPS = 10                                     # fixture length of the CI-only purity group
INTEGRATED_SEED = 40001
ABLATIONS = ('experts', 'retrieval', 'temporal', 'geometry_code', 'retention', 'refinement', 'apra')
NEUTRAL = ('retrieval', 'temporal', 'refinement')     # optional inputs removed while training


def tower(seed, experts=None):
    from elpis_unified import EvidenceRefinerConfig, ExpertConfig, TowerConfig, UnifiedTower
    sites = None if experts is None else ExpertConfig(sites=experts)
    return UnifiedTower(TowerConfig(seed=seed, evidence=EvidenceRefinerConfig(), experts=sites))


def train(task, seed, steps, *, disable=(), experts=None):
    """A fresh tower trained on ``task`` with matched seed, data and budget."""
    from elpis_unified import assays
    from elpis_unified.training import Trainer, TrainingConfig
    torch.manual_seed(seed)
    trainer = Trainer(tower(seed, experts), TrainingConfig(tbptt=assays.TBPTT, disable=disable))
    tasks = list(assays.TASKS) if task == 'mixed' else [task]
    held = {t: assays.heldout(t, seed) for t in tasks}
    before = {t: assays.measure(trainer, t, held[t]) for t in tasks}
    finite, middle, started = True, None, time.monotonic()
    for step in range(steps):
        report = trainer.step([assays.training_batch(task, seed, step)])
        finite &= math.isfinite(report['loss']) and math.isfinite(report['grad_norm'])
        if step == steps // 2:
            middle = trainer.memory_report()['rss_bytes']
    end = trainer.memory_report()
    info = {'steps': steps, 'seconds': round(time.monotonic() - started, 1), 'finite': finite,
            'rss_growth_bytes': end['rss_bytes'] - middle, 'peak_rss_bytes': end['peak_rss_bytes'],
            'last_train_loss': report['loss']}
    return trainer, held, before, info


def classify(on, ablated, off) -> str:
    cost, gain = on - ablated, on - off
    hits = int(cost >= MARGIN) + int(gain >= MARGIN)
    return ('unused', 'partial', 'used')[hits]


def harness_mechanics(suite):
    import train as runner
    from elpis_unified import assays
    from elpis_unified.training import Trainer, TrainingConfig
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = ['--task', 'temporal', '--seed', '40001', '--eval-every', '10']
        with contextlib.redirect_stdout(io.StringIO()):
            runner.main(base + ['--steps', '20', '--out', str(tmp / 'full')])
            runner.main(base + ['--steps', '20', '--out', str(tmp / 'again')])
            runner.main(base + ['--steps', '10', '--out', str(tmp / 'resumed')])
            runner.main(base + ['--steps', '20', '--out', str(tmp / 'resumed'), '--resume'])
        lines = [json.loads(x) for x in (tmp / 'full' / 'metrics.jsonl').read_text().splitlines()]
        suite.check((tmp / 'full' / 'config.json').is_file() and len(lines) == 20 and lines[-1]['step'] == 20
                    and all(math.isfinite(x['loss']) for x in lines) and 'held' in lines[-1],
                    'the runner writes its configuration, per-step losses, evaluations and a checkpoint')

        def digest(name):
            return torch.load(tmp / name / 'checkpoint.pt', map_location='cpu', weights_only=True)['state_sha256']

        suite.check(digest('full') == digest('again'), 'the same seed and schedule give bit-identical weights')
        suite.check(digest('full') == digest('resumed'),
                    'a run resumed from its checkpoint is bit-identical to the uninterrupted run')
        again = [json.loads(x) for x in (tmp / 'resumed' / 'metrics.jsonl').read_text().splitlines()]
        suite.check([x['loss'] for x in again] == [x['loss'] for x in lines], 'the loss history is identical too')

    trainer = Trainer(tower(40001), TrainingConfig(tbptt=assays.TBPTT))
    batch = assays.training_batch('evidence', 40001, 0)
    one = trainer.backward([batch])
    single = {n: p.grad.to_dense().clone() if p.grad.is_sparse else p.grad.clone()
              for n, p in trainer.tower.named_parameters() if p.grad is not None}
    two = trainer.backward([batch, batch])
    double = {n: p.grad.to_dense() if p.grad.is_sparse else p.grad
              for n, p in trainer.tower.named_parameters() if p.grad is not None}
    worst = max(float((single[n] - double[n]).abs().max()) for n in single)
    suite.check(single.keys() == double.keys() and worst < 1e-6 and abs(one['loss'] - two['loss']) < 1e-6,
                'accumulating two identical micro-batches equals the single-batch gradient', max_error=worst)


def evaluation_purity(suite, trainer, held, task):
    from elpis_unified import assays
    first = assays.measure(trainer, task, held)
    assays.measure(trainer, task, held, disable=ABLATIONS)
    suite.check(assays.measure(trainer, task, held) == first, f'{task}: ablated evaluation leaves no trace')
    suite.check(assays.measure(trainer, task, held, disable=('experts',)) == first,
                f'{task}: disabling experts is a no-op for a model without experts')


def per_task(suite):
    from elpis_unified import assays
    table, growth = {}, []
    for task in assays.TASKS:
        component = assays.COMPONENT[task]
        for seed in SEEDS:
            key = f'{task}/seed{seed}'
            on, held, before, info = train(task, seed, STEPS)
            after = assays.measure(on, task, held[task])
            ablated = assays.measure(on, task, held[task], disable=(component,))
            if seed == SEEDS[0]:
                evaluation_purity(suite, on, held[task], task)
            off, _, _, off_info = train(task, seed, STEPS, disable=(component,))
            without = assays.measure(off, task, held[task])
            verdict = classify(after['accuracy'], ablated['accuracy'], without['accuracy'])
            table[key] = {'component': component, 'before': before[task], 'with': after, 'ablated': ablated,
                          'trained_without': without, 'classification': verdict, 'run': info, 'run_without': off_info}
            growth += [info['rss_growth_bytes'], off_info['rss_growth_bytes']]
            print(f'  {key:20s} {component:10s} acc with {after["accuracy"]:.3f}  ablated {ablated["accuracy"]:.3f}  '
                  f'without {without["accuracy"]:.3f}  -> {verdict}', flush=True)
            suite.check(info['finite'] and off_info['finite'] and after['ce'] < before[task]['ce'],
                        f'{key}: finite training and held-out CE below initialization',
                        before=before[task]['ce'], after=after['ce'])
            if task in assays.BLIND_ACCURACY:
                bound = assays.BLIND_ACCURACY[task] + MARGIN
                suite.check(without['accuracy'] <= bound, f'{key}: the fixture cannot be solved without {component}',
                            without=without['accuracy'], bound=bound)
    suite.metric('utilization', table)
    return growth


def variants(suite):
    """Harder fixtures that probes showed not to learn; measured so they are not dropped."""
    from elpis_unified import assays
    table = {}
    for task in assays.VARIANTS:
        trainer, held, _, info = train(task, INTEGRATED_SEED, STEPS)
        result = assays.measure(trainer, task, held[task])
        table[task] = {**result, 'run': info}
        print(f'  variant {task:12s} acc {result["accuracy"]:.3f} ce {result["ce"]:.3f}', flush=True)
        suite.check(info['finite'], f'{task}: finite training')
    suite.metric('harder_variants', table)


def integrated(suite):
    from elpis_unified import assays
    from elpis_unified.config import EXPERT_SITES
    steps = STEPS * len(assays.TASKS)                     # the same per-task budget as the single-task runs
    configs = {'integrated': {'experts': EXPERT_SITES}, 'without_experts': {}, 'neutral': {'disable': NEUTRAL}}
    table, growth, models = {}, [], {}
    for name, options in configs.items():
        trainer, held, before, info = train('mixed', INTEGRATED_SEED, steps, **options)
        models[name] = (trainer, held)
        table[name] = {'tasks': {t: assays.measure(trainer, t, held[t]) for t in assays.TASKS}, 'run': info,
                       'parameters': sum(p.numel() for p in trainer.tower.parameters()),
                       'trainable': sum(p.numel() for p in trainer.tower.parameters() if p.requires_grad)}
        growth.append(info['rss_growth_bytes'])
        print(f'  {name:16s} ' + '  '.join(f'{t} {r["accuracy"]:.3f}' for t, r in table[name]['tasks'].items()),
              flush=True)
        suite.check(info['finite'], f'mixed/{name}: finite training')
        suite.check(sum(table[name]['tasks'][t]['ce'] for t in assays.TASKS)
                    < sum(before[t]['ce'] for t in assays.TASKS), f'mixed/{name}: summed held-out CE decreases')
    trainer, held = models['integrated']
    trainer.tower.experts.reset_usage()
    for task in assays.TASKS:
        assays.measure(trainer, task, held[task])
    suite.metric('integrated_expert_usage', trainer.tower.experts.usage())
    ablations = {}
    for ablation in ABLATIONS:
        ablations[ablation] = {t: assays.measure(trainer, t, held[t], disable=(ablation,)) for t in assays.TASKS}
        print(f'  integrated - {ablation:13s} ' +
              '  '.join(f'{t} {ablations[ablation][t]["accuracy"]:.3f}' for t in assays.TASKS), flush=True)
    costs = {a: {t: table['integrated']['tasks'][t]['accuracy'] - ablations[a][t]['accuracy'] for t in assays.TASKS}
             for a in ABLATIONS}
    suite.metric('mixed_configurations', table)
    suite.metric('integrated_ablations', ablations)
    suite.metric('integrated_ablation_accuracy_cost', costs)
    suite.metric('integrated_components_used', sorted(a for a, c in costs.items() if max(c.values()) >= MARGIN))
    return growth


def purity(suite):
    """The campaign's evaluation-purity assertions on briefly trained towers, without the campaign (CI only)."""
    from elpis_unified import assays
    for task in assays.TASKS:
        trainer, held, _, _ = train(task, SEEDS[0], PURITY_STEPS)
        evaluation_purity(suite, trainer, held[task], task)


def campaign(suite):
    growth = per_task(suite)
    variants(suite)
    growth += integrated(suite)
    suite.check(max(growth) <= RSS_LIMIT, 'resident set growth over the second half of every run is bounded',
                max_growth_bytes=max(growth), limit=RSS_LIMIT)
    table = suite.metrics['utilization']
    suite.metric('negative_results', sorted(
        [f'{k}: {v["component"]} {v["classification"]}' for k, v in table.items() if v['classification'] != 'used']
        + [f'{t}: accuracy {r["accuracy"]:.3f}' for t, r in suite.metrics['harder_variants'].items()
           if r['accuracy'] < 0.5]))
    suite.note('Synthetic fixtures only: these results show component use under training, not generalization.')
    suite.note('retrieval16, evidence2 and evidence8 are the harder variants; earlier probes showed them not learning, '
               'with the evidence read collapsing onto its null slot when a distractor page is present.')


def main() -> int:
    suite = Suite('q7_training', 'R7', seed=SEEDS[0])
    suite.run_groups([('mechanics', harness_mechanics), ('campaign', campaign)], optional=[('purity', purity)])
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
