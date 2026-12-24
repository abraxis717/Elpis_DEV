#!/usr/bin/env python3
"""R12 experiments: frozen-faculty relational training, controls and causal interventions.

    python -B tools/relational_experiments.py --study principal          # -> evidence/R12/runs/principal.json
    python -B tools/relational_experiments.py --run '{"name": ...}'      # one configuration, JSON on stdout

Every run is one process with one intra-op thread and deterministic algorithms, so a
run is reproduced by its configuration; ``--workers`` runs that many at once.
Pretrained-condition weights are derived once per seed into ``--cache`` (never
published). Studies are defined in ``studies()``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS = ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')
SEEDS = (40001, 7, 123)
CONDITIONS = ('random', 'pretrained')
STEPS = 6000
EVAL_FAMILIES = ('local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric',
                 'register_chain')
INTERVENTIONS = ('ersa', 'ersa_recurrence', 'harp', 'harp_permute', 'evidence_substitution', 'query_noise', 'apra',
                 'apra_permute', 'geometry', 'geometry_permute', 'temporal', 'temporal_permute', 'register')
RELATIONS = ('orient.route', 'orient.query', 'orient.guide', 'orient.publish', 'observe.evidence', 'observe.publish',
             'decide.correct', 'decide.continue', 'decide.query', 'geometry.condition', 'temporal.condition',
             'state.recall')
# held-out variants: longer horizons, more distractors, more pointer queries, keys never queried
VARIANTS = {
    'long': {'length': 48},
    'distractors': {'distractors': 8, 'foreign': 8},
    'dense_queries': {'rate': 0.6},
    'unseen_keys': {'direct_keys': list(range(65, 73)) + list(range(81, 89)), 'keys': list(range(81, 89))},
}
NO_FACULTY = ('harp', 'apra', 'geometry', 'temporal', 'ersa_recurrence')


# ------------------------------------------------------------------ one run
def build_tower(cfg: dict, cache: Path):
    import torch

    from elpis_unified import ExpertConfig, TowerConfig, UnifiedTower
    from elpis_unified.config import EXPERT_SITES
    from elpis_unified.relational import RelationalConfig
    arm, seed = cfg['arm'], cfg['seed']
    experts = ExpertConfig(sites=EXPERT_SITES) if arm == 'shared_moe' else None
    relational = None
    if arm == 'relational':
        relational = RelationalConfig(**cfg.get('relational', {}))
    tower = UnifiedTower(TowerConfig(seed=seed, experts=experts, relational=relational))
    if cfg['condition'] == 'pretrained':
        state = torch.load(cache / f'pretrained-{seed}.pt', map_location='cpu', weights_only=True)
        missing, unexpected = tower.load_state_dict(state, strict=False)
        assert not unexpected and all(n.startswith(('relational.', 'experts.')) for n in missing), (missing, unexpected)
        tower.authority.capture()
    return tower


def evaluation_sets(seed: int) -> dict:
    from elpis_unified.relational import fixtures
    return {f: fixtures.heldout(f, seed, 4) for f in EVAL_FAMILIES}


def variant_sets(seed: int, name: str) -> dict:
    from elpis_unified.relational import fixtures
    options = dict(VARIANTS[name])
    for key in ('direct_keys', 'keys'):
        if key in options:
            options[key] = tuple(options[key])
    families = {'long': EVAL_FAMILIES, 'distractors': EVAL_FAMILIES, 'dense_queries': ('lookup', 'chain'),
                'unseen_keys': ('lookup',)}[name]
    out = {}
    for f in families:
        given = {k: v for k, v in options.items()
                 if not (k == 'rate' and f not in ('lookup', 'chain')) and not (k == 'keys' and f != 'lookup')}
        out[f] = fixtures.heldout(f, seed + 1, 4, **given)
    return out


def by_kind(result: dict) -> dict:
    return {k: {'accuracy': round(v['accuracy'], 4), 'hops': round(v['hops'], 3)} for k, v in result['kinds'].items()}


def pooled(results: dict) -> dict:
    """One table over families: accuracy by kind (weighted by scored positions) and operation rates."""
    import collections
    totals = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])
    for r in results.values():
        for k, v in r['kinds'].items():
            t = totals[k]
            t[0] += v['accuracy'] * v['n']
            t[1] += v['soft_accuracy'] * v['n']
            t[2] += v['ce'] * v['n']
            t[3] += v['hops'] * v['n']
            t[4] += v['n']
    return {k: {'accuracy': round(t[0] / t[4], 4), 'soft_accuracy': round(t[1] / t[4], 4), 'ce': round(t[2] / t[4], 4),
                'hops': round(t[3] / t[4], 3), 'n': t[4]} for k, t in totals.items()}


def rates(results: dict) -> dict:
    keys = ('hops_per_position', 'publications_per_position', 'unnecessary_hop_rate', 'missing_hop_rate',
            'destination_accuracy')
    out = {k: round(sum(r[k] for r in results.values()) / len(results), 4) for k in keys}
    counts = [sum(r['plan_counts'][i] for r in results.values()) for i in range(3)]
    out['plan_counts'] = counts
    total = sum(counts)
    import math
    out['plan_entropy'] = round(-sum(c / total * math.log(c / total) for c in counts if c) / math.log(3), 4)
    return out


def shared_moe_logits(tower, ep):
    logits, _, _ = tower(ep.x, ep.pages, signal=ep.signal)
    return logits


def evaluate_direct(tower, episodes) -> dict:
    """Arms without routing (frozen base, shared MoE): the predecessor's forward with its soft retrieval."""
    import torch
    from elpis_unified.relational import fixtures
    totals: dict = {}
    with torch.no_grad():
        for ep in episodes:
            logits = shared_moe_logits(tower, ep)
            correct = logits.argmax(-1) == ep.y
            ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ep.y, reduction='none')
            for kind in ep.kind[ep.mask].unique().tolist():
                at = ep.mask & (ep.kind == kind)
                e = totals.setdefault(fixtures.KINDS[kind], {'n': 0, 'correct': 0.0, 'ce': 0.0})
                e['n'] += int(at.sum())
                e['correct'] += float(correct[at].sum())
                e['ce'] += float(ce[at].sum())
    return {'kinds': {k: {'n': v['n'], 'accuracy': v['correct'] / v['n'], 'soft_accuracy': v['correct'] / v['n'],
                          'ce': v['ce'] / v['n'], 'hops': 0.0} for k, v in totals.items()},
            'hops_per_position': 0.0, 'publications_per_position': 0.0, 'unnecessary_hop_rate': 0.0,
            'missing_hop_rate': 0.0, 'destination_accuracy': 0.0, 'plan_counts': [1, 0, 0]}


def train_shared_moe(tower, cfg: dict, train: dict) -> dict:
    """Arm B: the conserved shared residual expert bank at every site, on the frozen base.

    The same episodes and curriculum as the relational arms; the predecessor forward reads exactly 16
    pages, so curriculum contexts are padded by repeating their pages (any selection then reads a page
    of the smaller context)."""
    import torch
    from elpis_unified.relational import fixtures
    from elpis_unified.relational.training import TrainSpec
    from elpis_unified.training import Batch, Trainer, TrainingConfig
    spec_seed, steps = cfg['seed'], train['steps']
    trainer = Trainer(tower, TrainingConfig(only=('experts.',), tbptt=64, lr=train.get('lr', 3e-3)))
    spec = TrainSpec(steps=steps, seed=spec_seed)
    losses: dict = {}
    for step in range(steps):
        family = spec.families[step % len(spec.families)]
        size = None
        for fraction, keys in spec.curriculum:
            if step >= fraction * steps:
                size = keys
        options = {} if size is None or size >= len(fixtures.KEYS) or family not in spec.curriculum_families \
            else {'size': size}
        ep = fixtures.training_episode(spec_seed, step, spec.families, **options)
        if ep.pages.shape[1] < fixtures.PAGES:
            repeat = -(-fixtures.PAGES // ep.pages.shape[1])
            ep.pages = ep.pages.repeat(1, repeat, 1)[:, :fixtures.PAGES]
        report = trainer.step([Batch(ep.x, ep.y, mask=ep.mask, pages=ep.pages, signal=ep.signal)])
        losses.setdefault(ep.family, []).append(report['loss'])
    trainer.close()
    return {f: round(sum(v[-50:]) / len(v[-50:]), 4) for f, v in losses.items()}


def router_gradient(trainer, episodes: int = 16) -> dict:
    """Noise of the retrieval router's gradient at the trained point, over fresh training episodes."""
    import torch
    head = trainer.tower.relational.faculties['orient'].heads['orient_route']
    grads = []
    for i in range(episodes):
        step = trainer.spec.steps + i
        trainer.backward(trainer.episode(step), step)
        g = head.weight.grad
        grads.append(torch.zeros(head.weight.numel()) if g is None else g.detach().flatten().clone())
    stacked = torch.stack(grads)
    mean = stacked.mean(0)
    variance = float(((stacked - mean) ** 2).sum(1).mean())
    return {'episodes': episodes, 'mean_gradient_norm': float(mean.norm()), 'variance': variance,
            'relative_variance': variance / max(float(mean.norm()) ** 2, 1e-30)}


def run(cfg: dict, cache: Path) -> dict:
    import torch

    from elpis_unified.relational import RelationalConfig, accounting, forward
    from elpis_unified.relational.training import FrozenTrainer, TrainSpec, evaluate, frozen_digest, ownership
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    tower = build_tower(cfg, cache)
    seed, arm, train = cfg['seed'], cfg['arm'], dict(cfg.get('train', {}))
    train.setdefault('steps', STEPS)
    out: dict = {'config': cfg, 'parameters': {'total': sum(p.numel() for p in tower.parameters())}}
    held = evaluation_sets(seed)
    spec = None
    trainer = None
    if arm == 'relational':
        if 'routes' in train:
            train['routes'] = forward.Routes(**{**train['routes'],
                                                **({'probabilities': tuple(train['routes']['probabilities'])}
                                                   if 'probabilities' in train['routes'] else {})})
        spec = TrainSpec(seed=seed, **train)
        trainer = FrozenTrainer(tower, spec)
        curve: list = []
        window: dict = {}
        for _ in range(spec.steps):
            m = trainer.step()
            window.setdefault(m['family'], []).append(m['task'] if 'task' in m else m['loss'])
            if trainer.step_count % max(1, spec.steps // 10) == 0:
                curve.append({'step': trainer.step_count, 'p_hop1': round(m['p_hop1'], 3),
                              'task_loss': {f: round(sum(v) / len(v), 3) for f, v in window.items()}})
                window = {}
        out['training'] = {'curve': curve, 'seconds': round(time.perf_counter() - started, 1),
                           'spec': spec.to_dict()}
        out['frozen'] = trainer.frozen_conservation()
        report = tower.relational.parameter_report()
        out['parameters'].update(relational=sum(v['total'] for v in report.values()), by_faculty=report,
                                 trainable=sum(p.numel() for p in trainer.parameters),
                                 active_per_route=accounting.active_parameters(tower),
                                 macs=accounting.executed_macs(tower))
        attribution = {}
        for family in ('lookup', 'chain', 'register_lookup', 'temporal'):
            if family in spec.families:
                trainer.backward(held[family][0], spec.steps)
                attribution[family] = trainer.gradient_report()
        out['gradient_attribution'] = attribution
        if spec.routes.mode in ('learned', 'value'):
            out['router_gradient'] = router_gradient(trainer)
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.close()
        if cfg.get('save'):                                   # local weights for benchmarks, never published
            torch.save(tower.relational.state_dict(), cache / cfg['save'])
    elif arm == 'shared_moe':
        names = ownership(tower)['frozen']
        names = [n for n in names if not n.startswith('experts.')]
        before = frozen_digest(tower, names)
        out['training'] = {'final_loss': train_shared_moe(tower, cfg, train),
                           'seconds': round(time.perf_counter() - started, 1)}
        after = frozen_digest(tower, names)
        out['frozen'] = {'before': before, 'after': after, 'unchanged': before == after,
                         'trainable_parameters': sum(p.numel() for n, p in tower.named_parameters()
                                                     if n.startswith('experts.'))}
        out['parameters'].update(trainable=out['frozen']['trainable_parameters'],
                                 expert_accounting=tower.experts.accounting())
    else:
        tower.eval().requires_grad_(False)
        tower.authority.capture()

    wanted = cfg.get('eval', {})
    always = tuple(wanted.get('ablate_always', ()))
    routes = forward.Routes(**wanted.get('routes_mode', {}))
    if arm == 'relational' and spec.method == 'value':
        routes = forward.Routes(mode='value', cost=spec.cost)
    elif arm == 'relational' and spec.routes.mode != 'learned':
        routes = spec.routes
    oracle_pages = bool(spec.oracle_pages) if spec else False

    def measure(episodes, **kwargs):
        if arm == 'relational':
            kwargs.setdefault('routes', routes)
            kwargs['ablate'] = tuple(kwargs.get('ablate', ())) + always
            generator = torch.Generator().manual_seed(seed)
            return evaluate(tower, episodes, oracle_pages=oracle_pages, generator=generator,
                            gate_temperature=spec.gate_temperature, **kwargs)
        return evaluate_direct(tower, episodes)

    results = {f: measure(held[f]) for f in EVAL_FAMILIES}
    out['held_out'] = {f: by_kind(r) for f, r in results.items()}
    out['held_out_pooled'] = pooled(results)
    out['rates'] = rates(results)
    out['family_rates'] = {f: {k: r[k] for k in ('hops_per_position', 'unnecessary_hop_rate', 'missing_hop_rate')}
                           for f, r in results.items()}
    out['horizons'] = {f: results[f]['kinds'][k]['horizon_accuracy'] for f, k in
                       (('register', 'register'), ('register_lookup', 'register_lookup'), ('delayed', 'delayed'),
                        ('register_chain', 'register_chain')) if f in results and k in results[f]['kinds']
                       and results[f]['kinds'][k].get('horizon_accuracy')}
    if arm == 'relational':
        out['interventions'] = {}
        for name in wanted.get('interventions', ()):
            out['interventions'][name] = pooled({f: measure(held[f][:2], ablate=(name,)) for f in EVAL_FAMILIES})
        out['route_controls'] = {}
        for name, control in wanted.get('route_controls', {}).items():
            r = {f: measure(held[f][:2], routes=forward.Routes(**control)) for f in EVAL_FAMILIES}
            out['route_controls'][name] = {'kinds': pooled(r), 'rates': rates(r)}
        out['variants'] = {}
        for name in wanted.get('variants', ()):
            sets = variant_sets(seed, name)
            r = {f: measure(sets[f]) for f in sets}
            out['variants'][name] = {'kinds': pooled(r), 'rates': rates(r)}
        if tower.relational.expert_blocks():
            counts = {}
            for family in ('lookup', 'chain', 'register', 'temporal'):
                for block in tower.relational.expert_blocks().values():
                    block.counts = torch.zeros(block.relation_bias.shape[0], block.experts, dtype=torch.long)
                measure(held[family][:2])
                counts[family] = {n: b.counts.sum(0).tolist() for n, b in tower.relational.expert_blocks().items()}
                for block in tower.relational.expert_blocks().values():
                    block.counts = None
            out['expert_utilization'] = counts
    out['seconds'] = round(time.perf_counter() - started, 1)
    return out


# ------------------------------------------------------------------ studies
def relational(name: str, condition: str, seed: int, *, relational_config=None, train=None, evaluation=None) -> dict:
    return {'name': f'{name}/{condition}/seed{seed}', 'label': name, 'arm': 'relational', 'condition': condition,
            'seed': seed, 'relational': relational_config or {}, 'train': train or {}, 'eval': evaluation or {}}


FULL_EVAL = {'interventions': list(INTERVENTIONS) + [f'relation:{r}' for r in RELATIONS],
             'variants': list(VARIANTS),
             'route_controls': {'oracle': {'mode': 'oracle'}, 'act_only': {'mode': 'fixed', 'hops': 0},
                                'one_hop': {'mode': 'fixed', 'hops': 1}, 'two_hops': {'mode': 'fixed', 'hops': 2},
                                'random': {'mode': 'random', 'probabilities': [0.25, 0.5, 0.05]}}}
LIGHT_EVAL = {'interventions': ['harp', 'apra', 'ersa', 'ersa_recurrence', 'geometry', 'temporal', 'register']}


def studies(hybrid_sites=('decide',), steps=STEPS) -> dict:
    out: dict = {}
    principal = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            base = {'condition': condition, 'seed': seed}
            principal.append({'name': f'frozen/{condition}/seed{seed}', 'label': 'frozen', 'arm': 'frozen', **base})
            principal.append({'name': f'shared_moe/{condition}/seed{seed}', 'label': 'shared_moe',
                              'arm': 'shared_moe', 'train': {'steps': steps}, **base})
            dense = relational('dense', condition, seed, train={'steps': steps}, evaluation=FULL_EVAL)
            dense['save'] = f'dense-{condition}-{seed}.pt'       # local weights for the benchmarks
            principal.append(dense)
            principal.append(relational('dense_small', condition, seed, relational_config={'dense_hidden': 64},
                                        train={'steps': steps}, evaluation=LIGHT_EVAL))
            principal.append(relational('sparse', condition, seed, relational_config={'substrate': 'sparse'},
                                        train={'steps': steps}, evaluation=FULL_EVAL))
            principal.append(relational('joint', condition, seed, train={'steps': steps, 'joint': True},
                                        evaluation=LIGHT_EVAL))
            principal.append(relational('no_faculty', condition, seed,
                                        train={'steps': steps, 'ablate': list(NO_FACULTY)},
                                        evaluation={'ablate_always': list(NO_FACULTY)}))
    out['principal'] = principal
    # site screening with one seed chooses where the hybrid puts its sparse bank; the hybrid itself is a
    # principal arm with three seeds
    out['hybrid_sites'] = [relational(f'sparse_{site}', 'random', SEEDS[0],
                                      relational_config={'substrate': 'hybrid', 'sparse': [site]},
                                      train={'steps': steps}, evaluation=LIGHT_EVAL)
                           for site in ('orient', 'observe', 'decide', 'act')]
    out['hybrid'] = [relational('hybrid', condition, seed,
                                relational_config={'substrate': 'hybrid', 'sparse': list(hybrid_sites)},
                                train={'steps': steps}, evaluation=FULL_EVAL)
                     for condition in CONDITIONS for seed in SEEDS]
    credit = []
    for seed in SEEDS:
        for method in ('gumbel', 'reinforce', 'value'):
            credit.append(relational(f'method_{method}', 'random', seed, train={'steps': steps, 'method': method},
                                     evaluation=LIGHT_EVAL))
        for label, routes in (('fixed_one', {'mode': 'fixed', 'hops': 1}), ('fixed_two', {'mode': 'fixed', 'hops': 2}),
                              ('random_routes', {'mode': 'random', 'probabilities': [0.25, 0.5, 0.05]})):
            credit.append(relational(label, 'random', seed, train={'steps': steps, 'routes': routes}))
    seed = SEEDS[0]                      # diagnostic bounds and variants: one seed
    credit.append(relational('fixed_act', 'random', seed, train={'steps': steps, 'routes': {'mode': 'fixed'}}))
    credit.append(relational('oracle_routes', 'random', seed, train={'steps': steps, 'routes': {'mode': 'oracle'}}))
    credit.append(relational('oracle_pages', 'random', seed, train={'steps': steps, 'oracle_pages': True}))
    credit.append(relational('no_curriculum', 'random', seed, train={'steps': steps, 'curriculum': []}))
    out['credit'] = credit
    out['economy'] = [relational(f'cost_{cost}', 'random', seed, train={'steps': steps, 'cost': cost})
                      for cost in (0.03, 0.1, 0.3) for seed in SEEDS] \
        + [relational('cost_1.0', 'random', SEEDS[0], train={'steps': steps, 'cost': 1.0})]
    without = []
    for label, ablate in (('harp', ['harp']), ('apra', ['apra']), ('ersa_recurrence', ['ersa_recurrence']),
                          ('geometry_temporal', ['geometry', 'temporal']),
                          ('register', ['relation:state.recall', 'register']),
                          ('second_hop', ['relation:decide.query'])):
        for condition in CONDITIONS:
            for seed in SEEDS:
                without.append(relational(f'without_{label}', condition, seed,
                                          train={'steps': steps, 'ablate': ablate},
                                          evaluation={'ablate_always': ablate}))
    out['without'] = without
    from elpis_unified.relational.contracts import RELATIONSHIPS
    families = ['local', 'lookup', 'delayed', 'register']
    out['stimulation'] = [relational('stimulation', 'random', seed,
                                     relational_config={'relationships': list(RELATIONSHIPS)},
                                     train={'steps': steps, 'families': families},
                                     evaluation={'interventions': ['relation:observe.stimulate', 'register',
                                                                   'ersa', 'ersa_recurrence', 'harp']})
                          for seed in SEEDS]
    # post hoc, after stimulation at seed 40001: the same task mix without the stimulation relationship
    out['stimulation_control'] = [relational('stimulation_control', 'random', seed,
                                             train={'steps': steps, 'families': families},
                                             evaluation={'interventions': ['register', 'ersa', 'ersa_recurrence',
                                                                           'harp']})
                                  for seed in SEEDS]
    # post hoc, after the principal results: does the integration cap explain the pretrained condition?
    # not part of any gate
    out['posthoc_cap'] = [relational('cap4', 'pretrained', seed, relational_config={'integrate_cap': 4.0},
                                     train={'steps': steps}, evaluation=LIGHT_EVAL) for seed in SEEDS]
    return out


def pretrain_cache(cache: Path, seeds, workers: int) -> dict:
    """Derive the pretrained-condition weights once per seed."""
    reports = {}
    missing = [s for s in seeds if not (cache / f'pretrained-{s}.pt').is_file()]

    def one(seed):
        proc = subprocess.run([sys.executable, '-B', __file__, '--pretrain', str(seed), '--cache', str(cache)],
                              capture_output=True, text=True, env=child_env(), timeout=3600)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-3000:])

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, missing))
    for seed in seeds:
        reports[seed] = json.loads((cache / f'pretrained-{seed}.json').read_text())
    return reports


def child_env() -> dict:
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = os.pathsep.join(str(ROOT / p) for p in PATHS)
    return env


def launch(cfg: dict, cache: Path) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--run', json.dumps(cfg), '--cache', str(cache)],
                          capture_output=True, text=True, env=child_env(), timeout=7200)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-4000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def same_sources(commit: str) -> bool:
    """Whether ``src/`` is unchanged since ``commit`` (documentation and evidence commits do not matter)."""
    proc = subprocess.run(['git', '-C', str(ROOT), 'diff', '--quiet', commit, '--', 'src'], capture_output=True)
    return proc.returncode == 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', default=None, help='comma-separated study names')
    parser.add_argument('--run', default=None, help='one run configuration (JSON)')
    parser.add_argument('--pretrain', type=int, default=None, help='internal: derive one seed of condition 2')
    parser.add_argument('--cache', default=str(Path(tempfile.gettempdir()) / 'elpis-r12-cache'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--hybrid-sites', default='decide')
    parser.add_argument('--only', default=None, help='comma-separated prefixes of run names to execute')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R12' / 'runs'))
    args = parser.parse_args(argv)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    if args.pretrain is not None:
        import torch
        from elpis_unified.relational import pretrain
        torch.set_num_threads(1)
        state, report = pretrain.pretrain(args.pretrain)
        torch.save(state, cache / f'pretrained-{args.pretrain}.pt')
        (cache / f'pretrained-{args.pretrain}.json').write_text(json.dumps(report))
        return 0
    if args.run is not None:
        print(json.dumps(run(json.loads(args.run), cache)))
        return 0
    sys.path[:0] = [str(ROOT / p) for p in PATHS] + [str(ROOT / 'qualification')]
    from harness import environment, git_head
    table = studies(tuple(args.hybrid_sites.split(',')), args.steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    head = git_head()
    reports, queue, started = {}, [], time.perf_counter()
    for name in args.study.split(','):                # one pool for every requested study
        configs = table[name]
        if args.only:
            configs = [c for c in configs if any(c['name'].startswith(p) for p in args.only.split(','))]
        target = out / f'{name}.json'
        report = {'schema': 'elpis-relational-study/1', 'study': name, 'environment': environment(),
                  'git': head, 'steps': args.steps, 'seeds': list(SEEDS), 'runs': []}
        if target.is_file():                                # keep completed runs of an interrupted study
            previous = json.loads(target.read_text())
            if previous['steps'] == args.steps and same_sources(previous['git']['commit']):
                report['runs'] = [r for r in previous['runs'] if 'error' not in r]
                report['pretraining'] = previous.get('pretraining')
        done_names = {r['config']['name'] for r in report['runs']}
        reports[name] = (target, report)
        queue += [(name, c) for c in configs if c['name'] not in done_names]
    if any(c['condition'] == 'pretrained' for _, c in queue):
        pretraining = pretrain_cache(cache, SEEDS, args.workers)
        for name, (target, report) in reports.items():
            if any(n == name and c['condition'] == 'pretrained' for n, c in queue):
                report['pretraining'] = pretraining

    def save(name):
        target, report = reports[name]
        report['runs'].sort(key=lambda r: r['config']['name'])
        report['seconds'] = round(time.perf_counter() - started, 1)
        target.write_text(json.dumps(report, indent=1) + '\n')

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(launch, cfg, cache): name for name, cfg in queue}
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            name, result = futures[future], future.result()
            reports[name][1]['runs'].append(result)
            save(name)
            pooled_ = result.get('held_out_pooled', {})
            print(json.dumps({'done': f'{done}/{len(queue)}', 'study': name, 'name': result['config']['name'],
                              'seconds': result.get('seconds'),
                              'accuracy': {k: v['accuracy'] for k, v in pooled_.items()},
                              'error': result.get('error', '')[-500:]}), flush=True)
    for name in reports:
        save(name)
        print(f'{name}: {len(reports[name][1]["runs"])} runs -> {reports[name][0]}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
