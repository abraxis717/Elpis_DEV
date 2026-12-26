#!/usr/bin/env python3
"""R14C: where the soft-hard gap comes from, and what the stimulation train/serve discrepancy did.

    python -B tools/r14_commitment.py --cache R13_CACHE --out evidence/R14

Evaluation only, on R13 relational weights, held-out episodes. ``hard_commitment.json``: the learned composition
under hard serving with one decision part relaxed at a time, and fully relaxed with one part hard.
``stimulation_weighting.json``: evidence stimulation served as R13 served it (hard), with the training weighting
(continuous), and without it (the separately trained no-stimulation arm), with the executed stimulus size.
Relaxed variants are diagnoses, not serving policies.

``--only instability`` (R14 cache) replays the first steps of the hard-forward stimulation training arms and
records the unclipped gradient norm in float64 and the raw payload the gate multiplies: the straight-through
arm's gradient overflow and the separately declared bounded estimator (``stimulation_gradients.json``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402

SEEDS = (40001, 7, 123)
PARTS = ('retrieval', 'retention', 'source', 'publication', 'copy', 'route')
COMPOSITION = ('recall_lookup', 'update', 'operand_lookup', 'local')
STIM_FAMILIES = ('local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'mixed')


def r13_config(study: str, label: str, seed: int) -> dict:
    report = json.loads((ROOT / 'evidence' / 'R13' / 'runs' / f'{study}.json').read_text())
    for run in report['runs']:
        if run['config']['name'] == f'{label}/random/seed{seed}':
            return run['config']
    raise KeyError((study, label, seed))


def load(cache: Path, study: str, label: str, seed: int):
    import torch
    tower = r12.build_tower(r13_config(study, label, seed), cache)
    tower.relational.load_state_dict(torch.load(cache / f'{label}-{seed}.pt', map_location='cpu', weights_only=True))
    tower.seal_inference()
    return tower


def expected_accuracy(trace, logits, ep) -> tuple:
    """Plan-probability-weighted correctness of scored positions (binary probabilities give plain accuracy)."""
    correct = (trace.plan_probabilities() * (logits.argmax(-1) == ep.y)).sum(0)
    return float(correct[ep.mask].sum()), int(ep.mask.sum())


def commitment(cache: Path) -> dict:
    import torch

    from elpis_unified.relational import evolution, fixtures13
    variants = {'hard': frozenset()}
    variants.update({f'relax_{p}': frozenset({p}) for p in PARTS})
    variants['soft'] = frozenset(PARTS)
    variants.update({f'soft_except_{p}': frozenset(PARTS) - {p} for p in PARTS})
    out: dict = {}
    for seed in SEEDS:
        tower = load(cache, 'composition', 'compose_learned', seed)
        entry = out[str(seed)] = {}
        for family in COMPOSITION:
            episodes = fixtures13.heldout(family, seed, 4)
            row = entry[family] = {}
            for name, relax in variants.items():
                right = total = 0
                for ep in episodes:
                    with torch.no_grad():
                        trace = evolution.run(tower, ep, decisions='hard', relax=relax)
                        a, b = expected_accuracy(trace, evolution.plan_logits(tower, trace), ep)
                    right, total = right + a, total + b
                row[name] = right / total
        print(seed, {f: {k: round(v, 3) for k, v in entry[f].items() if not k.startswith('soft_except')}
                     for f in ('recall_lookup', 'update')}, flush=True)
    return out


def stimulation(cache: Path) -> dict:
    import torch

    from elpis_unified.relational import fixtures13, forward
    out: dict = {}
    arms = (('conserved', 'stim_evidence', None), ('continuous', 'stim_evidence', 'soft'),
            ('removed', 'stim_none', None))
    for seed in SEEDS:
        entry = out[str(seed)] = {}
        for name, label, mode in arms:
            tower = load(cache, 'stimulation', label, seed)
            row = entry[name] = {}
            for family in STIM_FAMILIES:
                right = total = hops = positions = 0.0
                sizes, routes = [], []
                for ep in fixtures13.heldout(family, seed, 4):
                    with torch.no_grad():
                        trace = forward.run(tower, ep, decisions='hard', stimulus_mode=mode)
                        a, b = expected_accuracy(trace, forward.plan_logits(tower, trace), ep)
                    right, total = right + a, total + b
                    hops, positions = hops + float(trace.plan().sum()), positions + trace.plan().numel()
                    routes.append(torch.sigmoid(trace.logits['route']).mean())
                    if 'stimulus_rms' in trace.logits:
                        sizes.append(trace.logits['stimulus_rms'].mean())
                row[family] = {'accuracy': right / total, 'hops_per_position': hops / positions,
                               'route_probability': float(torch.stack(routes).mean()),
                               'executed_stimulus_rms_over_embedding':
                                   float(torch.stack(sizes).mean()) if sizes else 0.0}
        print(seed, {n: {f: round(v['accuracy'], 3) for f, v in r.items()} for n, r in entry.items()}, flush=True)
    return out


def instability(cache: Path, steps: int = 200) -> dict:
    """Training gradients of the hard-forward stimulation arms, first ``steps`` steps (or until the float32 norm
    the trainer requires overflows). Norms are of the unclipped gradient, computed in float64."""
    import math

    import torch

    import r14_experiments as r14
    from elpis_unified.relational.training import FrozenTrainer, TrainSpec
    torch.use_deterministic_algorithms(True)
    configs = {c['name']: c for study in (r14.stimulation_studies, r14.stimulation_bounded_studies) for c in study()}
    out: dict = {}
    for label in ('stim_hard_forward', 'stim_hard_bounded'):
        for seed in SEEDS:
            config = configs[f'{label}/random/seed{seed}']
            tower = r12.build_tower(config, cache)
            trainer = FrozenTrainer(tower, TrainSpec(seed=seed, **config['train']))
            names = {id(q): n for n, q in tower.named_parameters()}
            sub = tower.relational
            sizes: list = []
            emit = sub.emit

            def recorded(name, *args, _emit=emit, **kwargs):
                value = _emit(name, *args, **kwargs)
                if name == 'observe.stimulate':
                    sizes.append(float(value.detach().pow(2).mean(-1).sqrt().mean()))
                return value
            sub.emit = recorded
            embedding = float(tower.core.backbone.embed.weight.pow(2).mean().sqrt())
            trace, overflow, top = [], None, []
            for step in range(min(steps, trainer.spec.steps)):
                sizes.clear()
                metrics = trainer.backward(trainer.episode(step), step)
                grads = [(float(q.grad.double().norm()), names.get(id(q), '?'), bool(torch.isfinite(q.grad).all()))
                         for q in trainer.parameters if q.grad is not None]
                norm = math.sqrt(sum(n * n for n, _, _ in grads))
                trace.append({'step': step, 'loss': round(metrics['loss'], 4), 'gradient_norm': norm,
                              'payload_rms_over_embedding': sum(sizes) / max(1, len(sizes)) / embedding})
                clipped = torch.nn.utils.clip_grad_norm_(trainer.parameters, trainer.spec.grad_clip)
                if not math.isfinite(float(clipped)):
                    overflow = step
                    top = [{'parameter': name, 'gradient_norm': n} for n, name, _ in sorted(grads, reverse=True)[:6]]
                    break
                trainer.optimizer.step()
                trainer.step_count += 1
            sub.emit = emit
            norms = [t['gradient_norm'] for t in trace]
            row = {'steps_run': len(trace), 'overflow_step': overflow,
                   'every_gradient_element_finite': all(f for _, _, f in grads),
                   'gradient_norm_median': sorted(norms)[len(norms) // 2], 'gradient_norm_max': max(norms),
                   'payload_rms_over_embedding_last': trace[-1]['payload_rms_over_embedding'],
                   'stimulus_cap': tower.relational.config.stimulus_cap,
                   'largest_at_overflow': top, 'trace': trace[::8] + [trace[-1]]}
            out.setdefault(label, {})[str(seed)] = row
            print(label, seed, {k: row[k] for k in ('steps_run', 'overflow_step', 'gradient_norm_median',
                                                    'gradient_norm_max', 'payload_rms_over_embedding_last')},
                  flush=True)
            trainer.close()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14'))
    parser.add_argument('--only', default='commitment,stimulation')
    parser.add_argument('--steps', type=int, default=200, help='training steps replayed by instability')
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import torch
    from harness import environment, git_head
    torch.set_num_threads(1)
    out = Path(args.out)
    for name in args.only.split(','):
        report = {'schema': f'elpis-r14-{name}/1', 'environment': environment(), 'git': git_head()}
        if name == 'instability':
            report.update(steps=args.steps, arms=instability(Path(args.cache), args.steps))
            filename = 'stimulation_gradients.json'
        else:
            builder = commitment if name == 'commitment' else stimulation
            report.update(weights='R13 local runs (not published)', seeds=builder(Path(args.cache)))
            filename = 'hard_commitment.json' if name == 'commitment' else 'stimulation_weighting.json'
        (out / filename).write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
