#!/usr/bin/env python3
"""R14 experiments: explicit ERSA memory control against the R13 reference, faculties frozen.

    python -B tools/r14_experiments.py --study calibration --cache DIR --out DIR
    python -B tools/r14_experiments.py --study memory,credit --cache DIR --out DIR
    python -B tools/r14_experiments.py --run '{...}' --cache DIR      # one configuration, JSON on stdout

One run is one process with one thread and deterministic algorithms. Completed runs of an existing study file
whose sources are unchanged are kept. Relational weights go to ``--cache`` and are never published. The
training settings of the memory studies are the ones ``calibration`` selects on seed 1 (predeclared grid).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402

SEEDS = (40001, 7, 123)
CALIBRATION_SEED = 1
COMPACT = {'dense_hidden': 64}
HOP_COST = 0.05                                   # the R13 selection, not re-selected
PUBLICATIONS = ('orient.publish', 'observe.publish', 'state.recall')
GRID = {'lr': (1e-3, 3e-3), 'steps': (2000, 4000), 'supervision_end': (0.5, 0.75)}
ABLATIONS = ('memory', 'resident', 'ersa')
ABLATION_ENTRIES = ('assoc4', 'register', 'retain16', 'register_lookup', 'delayed', 'memory_mixed', 'overwrite',
                    'local', 'lookup')
SOFT_ENTRIES = ('assoc4', 'register_lookup', 'delayed', 'memory_mixed')
CALIBRATION_ENTRIES = ('assoc1', 'assoc2', 'assoc4', 'overwrite', 'erase', 'register', 'retain16', 'retain128',
                       'register_lookup', 'delayed', 'memory_mixed', 'local', 'lookup', 'assoc8', 'assoc16')
CRITERION = CALIBRATION_ENTRIES[:11]              # the memory entries
CONTEXT_MIX = ('contextual', 'contextual', 'assoc', 'local', 'lookup')
R13_EVAL = ('local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric',
            'register_chain')                     # the R12/R13 held-out families
R13_STEPS = 6000
MEMORY_ONLY_FAMILIES = {'assoc', 'overwrite', 'erase', 'retain', 'contextual', 'memory_mixed'}
# R13C's stimulation mix (tools/r13_experiments.MIX_STIM)
MIX_STIM = ('lookup', 'local', 'chain', 'lookup', 'register', 'chain', 'lookup', 'register_lookup', 'register',
            'delayed', 'temporal', 'geometric', 'mixed', 'mixed', 'mixed')
SECOND_HOP_ARMS = {'hop2_message': ({'second_hop': 'message'}, {}),
                   'hop2_from_neutral': ({'second_hop': 'from_neutral'}, {}),
                   'hop2_content': ({'second_hop': 'content'}, {}),
                   'hop2_page': ({}, {'hop2_page_weight': 0.5})}


def relational_config(memory: dict | None = None, extension: dict | None = None, *, publications: bool = False,
                      drop=()) -> dict:
    """The compact R13 relationships; memory arms drop the publication register so recall goes through memory."""
    from elpis_unified.relational.config import RelationalConfig
    removed = set(drop) | (set() if publications or memory is None else set(PUBLICATIONS))
    config = {**COMPACT, 'relationships': [r for r in RelationalConfig().relationships if r not in removed]}
    if memory is not None:
        config['memory'] = memory
    if extension is not None:
        config['extension'] = extension
    return config


def cfg(name: str, seed: int, relational: dict, train: dict, evaluation: dict, *, save: bool = True,
        condition: str = 'random') -> dict:
    out = {'name': f'{name}/{condition}/seed{seed}', 'label': name, 'seed': seed, 'condition': condition,
           'arm': 'relational', 'relational': relational, 'train': train, 'eval': evaluation}
    if save:
        out['save'] = f'{name}-{condition}-{seed}.pt'
    return out


def memory_train(settings: dict, **extra) -> dict:
    from elpis_unified.relational import fixtures14
    return {'families': list(fixtures14.MEMORY_MIX), 'curriculum_families': ['lookup'], 'cost': HOP_COST,
            'steps': settings['steps'], 'lr': settings['lr'], 'supervision_end': settings['supervision_end'], **extra}


def memory_eval(**extra) -> dict:
    from elpis_unified.relational import fixtures14
    return {'entries': [n for n in fixtures14.EVALUATION if not n.startswith('contextual')],
            'ablations': list(ABLATIONS),
            'ablation_entries': list(ABLATION_ENTRIES), 'soft_entries': list(SOFT_ENTRIES), **extra}


# ------------------------------------------------------------------ one run
def run(config: dict, cache: Path) -> dict:
    import torch

    from elpis_unified.relational import accounting, forward, memory_training as mt
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    tower = r12.build_tower(config, cache)
    seed, train = config['seed'], dict(config.get('train', {}))
    if 'routes' in train:
        train['routes'] = forward.Routes(**{**train['routes'], **(
            {'probabilities': tuple(train['routes']['probabilities'])} if 'probabilities' in train['routes'] else {})})
    if tower.relational.config.memory is not None or set(train.get('families', ())) & MEMORY_ONLY_FAMILIES:
        spec = mt.MemorySpec(seed=seed, **train)
        trainer = mt.MemoryTrainer(tower, spec)
    else:                                  # R13-style arms: R13's trainer and episodes, exactly
        from elpis_unified.relational.training import FrozenTrainer, TrainSpec
        spec = TrainSpec(seed=seed, **train)
        trainer = FrozenTrainer(tower, spec)
    spec = trainer.spec
    out: dict = {'config': config, 'parameters': {'total': sum(p.numel() for p in tower.parameters())}}
    if config.get('load'):
        tower.relational.load_state_dict(torch.load(cache / config['load'], map_location='cpu', weights_only=True))
    curve, window = [], []
    for _ in range(0 if config.get('load') else spec.steps):
        window.append(trainer.step())
        if trainer.step_count % max(1, spec.steps // 10) == 0:
            mean = lambda k: round(sum(m[k] for m in window if k in m) / max(1, sum(k in m for m in window)), 4)  # noqa
            point = {'step': trainer.step_count, **{k: mean(k) for k in
                     ('loss', 'writes', 'erases', 'reads', 'supervision', 'credit', 'cf_write_useful', 'p_hop1')
                     if any(k in m for m in window)}}
            curve.append(point)
            window = []
    out['training'] = {'curve': curve, 'seconds': round(time.perf_counter() - started, 1), 'spec': spec.to_dict()}
    out['frozen'] = trainer.frozen_conservation()
    report = tower.relational.parameter_report()
    out['parameters'].update(relational=sum(v['total'] for v in report.values()), by_part=report,
                             trainable=sum(p.numel() for p in trainer.parameters),
                             active_per_route=accounting.active_parameters(tower))
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.close()
    if config.get('save') and not config.get('load'):
        cache.mkdir(parents=True, exist_ok=True)
        torch.save(tower.relational.state_dict(), cache / config['save'])
    if config.get('eval', {}).get('operand_variants'):
        out['evaluation'] = {'operands': evaluate_operands(tower, config, cache, seed)}
    else:
        out['evaluation'] = evaluate_run(tower, config, spec, seed)
    out['seconds'] = round(time.perf_counter() - started, 1)
    return out


def stimulus_profile(tower, held: list) -> dict:
    """Executed stimulus size (relative to the input embedding) and route probability under hard serving."""
    import torch

    from elpis_unified.relational import forward
    sizes, routes = [], []
    for ep in held:
        with torch.no_grad():
            trace = forward.run(tower, ep, decisions='hard')
        routes.append(float(torch.sigmoid(trace.logits['route']).mean()))
        if 'stimulus_rms' in trace.logits:
            sizes.append(float(trace.logits['stimulus_rms'].mean()))
    return {'route_probability': sum(routes) / len(routes),
            'executed_stimulus_rms_over_embedding': sum(sizes) / len(sizes) if sizes else 0.0}


def evaluate_families(tower, wanted: dict, seed: int) -> dict:
    """The R12/R13 held-out families with hard execution (and the relaxation beside it), per scored kind."""
    from elpis_unified.relational import fixtures13
    from elpis_unified.relational.training import evaluate
    out = {'families': {}, 'ablations': {}}
    for family in wanted['families']:
        held = fixtures13.heldout(family, seed, wanted.get('count', 4))
        report = evaluate(tower, held)
        out['families'][family] = {'accuracy': report['accuracy'], 'soft_accuracy': report['soft_accuracy'],
                                   'hops_per_position': report['hops_per_position'],
                                   'unnecessary_hop_rate': report['unnecessary_hop_rate'],
                                   'missing_hop_rate': report['missing_hop_rate'],
                                   'kinds': {k: {'accuracy': v['accuracy'], 'soft_accuracy': v['soft_accuracy'],
                                                 'n': v['n']} for k, v in report['kinds'].items()}}
        if wanted.get('stimulus_profile'):
            out.setdefault('stimulus', {})[family] = stimulus_profile(tower, held)
        for intervention in wanted.get('ablations', ()):
            ablated = evaluate(tower, held, ablate=(intervention,))
            out['ablations'].setdefault(intervention, {})[family] = {
                k: v['accuracy'] for k, v in ablated['kinds'].items()}
    return out


def substitution_following(tower, seed: int) -> dict:
    """Two-hop positions whose second page's value alone changes: the share of originally correct answers that
    follow the new value (hard serving)."""
    import torch

    from elpis_unified.relational import fixtures14, memory_training as mt
    sys.path.insert(0, str(ROOT / 'tools'))
    import r14_localize

    g = torch.Generator().manual_seed(seed)
    base = fixtures14.heldout('chain', seed, fixtures14.INTEGRATED_EVALUATION)
    swapped = [r14_localize.substitute(ep, g) for ep in base]
    right = followed = 0
    for a, b in zip(base, swapped):
        with torch.no_grad():
            first, _ = mt._execute(tower, a, 'hard', (), None, __import__('elpis_unified').relational.forward.Routes(),
                                   None, False)
            second, _ = mt._execute(tower, b, 'hard', (), None,
                                    __import__('elpis_unified').relational.forward.Routes(), None, False)
            pick = lambda t: torch.gather(mt._logits(tower, t), 0, t.plan()[None, :, :, None].expand(  # noqa: E731
                1, *a.x.shape, 256))[0].argmax(-1)
            at = a.mask & (a.hops == 2) & (pick(first) == a.y)
            right += int(at.sum())
            followed += int((pick(second) == b.y)[at].sum())
    return {'originally_correct': right, 'follow_rate': followed / right if right else None}


def evaluate_run(tower, config: dict, spec, seed: int) -> dict:
    from elpis_unified.relational import fixtures14, memory_training as mt
    wanted = config.get('eval', {})
    if 'families' in wanted:
        return evaluate_families(tower, wanted, seed)
    rates = getattr(spec, 'random_rates', ()) or None
    entries = wanted.get('entries', ())
    soft = set(wanted.get('soft_entries', ()))
    suite = fixtures14.INTEGRATED_EVALUATION if wanted.get('suite') == 'integrated' else fixtures14.EVALUATION
    always = tuple(wanted.get('always', ()))
    out = {'held_out': {}}
    for name in entries:
        out['held_out'].update(mt.evaluate(tower, (name,), seed, ablate=always, rates=rates, soft=name in soft,
                                           evaluation=suite))
    ablations = {}
    chosen = [n for n in wanted.get('ablation_entries', ()) if n in entries]
    for intervention in wanted.get('ablations', ()):
        if intervention == 'memory' and tower.relational.config.memory is None:
            continue
        report = mt.evaluate(tower, chosen, seed, ablate=always + (intervention,), rates=rates, evaluation=suite)
        ablations[intervention] = {n: {'accuracy': report[n]['accuracy'],
                                       'kinds': report[n]['kinds']} for n in chosen}
    out['ablations'] = ablations
    if wanted.get('substitution'):
        out['substitution'] = substitution_following(tower, seed)
    return out


# ------------------------------------------------------------------ studies
def calibration_studies(settings=None) -> list:
    out = []
    for lr in GRID['lr']:
        for steps in GRID['steps']:
            for end in GRID['supervision_end']:
                name = f'calibrate_lr{lr:g}_steps{steps}_end{end:g}'
                out.append(cfg(name, CALIBRATION_SEED, relational_config(memory={}),
                               memory_train({'lr': lr, 'steps': steps, 'supervision_end': end}),
                               {'entries': list(CALIBRATION_ENTRIES)}, save=True))
    return out


def select(result: dict) -> dict:
    """The calibration's choice: the best seed-1 mean accuracy over the memory entries (ties: fewer steps)."""
    scored = []
    for run_ in result['runs']:
        if run_.get('error'):
            continue
        held = run_['evaluation']['held_out']
        score = sum(held[n]['accuracy'] for n in CRITERION) / len(CRITERION)
        spec = run_['training']['spec']
        scored.append((round(score, 4), -spec['steps'], -spec['lr'],
                       {'lr': spec['lr'], 'steps': spec['steps'], 'supervision_end': spec['supervision_end']},
                       run_['config']['name']))
    best = max(scored, key=lambda s: s[:3])
    return {'settings': best[3], 'score': best[0], 'run': best[4],
            'table': {s[4]: s[0] for s in sorted(scored, reverse=True)}}


def memory_studies(settings: dict) -> list:
    """R14D: the same mix, seeds, steps and hop cost for every arm."""
    learned = lambda **memory: relational_config(memory=memory)           # noqa: E731
    train = memory_train(settings)
    arms = {
        'mem_reference': (relational_config(publications=True), train),
        'mem_indirect': (relational_config(extension={'relationships': ['orient.stimulate']}, publications=True),
                         train),
        'mem_internal': (relational_config(extension={'relationships': ['orient.stimulate', 'orient.evolve']},
                                           publications=True), train),
        'mem_fixed': (learned(controller='fixed'), train),
        'mem_oracle': (learned(controller='oracle'), train),
        'mem_exact': (learned(), train),
        'mem_dense': (learned(addressing='dense'), train),
        'mem_random': (learned(controller='random'), train),
        'mem_noaccess': (learned(read_access=False), train),
        'mem_augment': (learned(policy='augment'), train),
        'mem_override': (learned(policy='override'), train),
    }
    return [cfg(label, s, rc, t, memory_eval()) for label, (rc, t) in arms.items() for s in SEEDS]


def credit_studies(settings: dict) -> list:
    """R14D temporal credit: the principal with one source of operation credit at a time (the principal itself,
    'combined', is mem_exact)."""
    base = memory_train(settings)
    arms = {
        'credit_immediate': {**base, 'immediate_only': True},
        'credit_delayed': {**base, 'supervision': 0.0, 'credit_write': False, 'credit_read': False},
        'credit_cfwrite': {**base, 'supervision': 0.0, 'credit_read': False},
        'credit_cfread': {**base, 'supervision': 0.0, 'credit_write': False},
    }
    return [cfg(label, s, relational_config(memory={}), train, memory_eval()) for label, train in arms.items()
            for s in SEEDS]


def temporal_studies(settings: dict) -> list:
    """R14G: contextual two-byte identities; dense addresses composed from bounded history."""
    train = {**memory_train(settings), 'families': list(CONTEXT_MIX), 'loads': [[0.0, [1, 2]], [0.3, [2, 3, 4]]]}
    entries = ['contextual', 'contextual_reversed', 'contextual_shared', 'assoc4', 'retain16', 'local']
    evaluation = {'entries': entries, 'ablations': ['memory'], 'ablation_entries': ['contextual']}
    arms = {name: dict(addressing='dense', temporal=name) for name in
            ('present', 'displaced', 'multiscale', 'subspaces', 'history_control')}
    return [cfg(f'temporal_{label}', s, relational_config(memory=memory), train, evaluation)
            for label, memory in arms.items() for s in SEEDS]


def frozen_studies(settings: dict) -> list:
    """R14I: the principal on synthetically pretrained faculties, with and without fixed input calibration."""
    train = memory_train(settings)
    calibrated = {**train, 'calibration': ['h', 'z']}
    out = []
    for label, t in (('frozen_pretrained', train), ('frozen_calibrated', calibrated)):
        out += [cfg(label, s, relational_config(memory={}), t, memory_eval(), condition='pretrained') for s in SEEDS]
    return out


def second_hop_config(label: str, seed: int) -> dict:
    """R14E: a successor of the R13 selected configuration (same mix, steps and hop cost as R13)."""
    from elpis_unified.relational import fixtures
    relational, train = SECOND_HOP_ARMS[label]
    base = {'steps': R13_STEPS, 'cost': HOP_COST, 'families': list(fixtures.TRAIN_MIX), **train}
    return cfg(label, seed, {**COMPACT, **relational}, base,
               {'families': list(R13_EVAL), 'ablations': ['harp', 'apra']})


def hop2_calibration_studies(settings=None) -> list:
    return [second_hop_config(label, CALIBRATION_SEED) for label in SECOND_HOP_ARMS]


def two_hop(run_: dict) -> float:
    return run_['evaluation']['families']['chain']['kinds']['lookup2']['accuracy']


def select_second_hop(result: dict) -> str:
    """The successor with the best seed-1 two-hop accuracy."""
    return max((r for r in result['runs'] if not r.get('error')), key=two_hop)['config']['label']


def hop2_studies(settings) -> list:
    chosen = settings['second_hop']
    return [second_hop_config(chosen, s) for s in SEEDS]


def stimulation_studies(settings=None) -> list:
    """R14C: R13's evidence stimulation arm trained with hard selection (straight-through) and with annealed
    commitment; the conserved, continuous and removed arms are measured on the R13 weights (r14_commitment)."""
    from elpis_unified.relational.config import RelationalConfig
    relational = {**COMPACT, 'relationships': list(RelationalConfig().relationships) + ['observe.stimulate']}
    out = []
    for label, commitment in (('stim_hard_forward', 'st'), ('stim_annealed', 'annealed')):
        train = {'steps': R13_STEPS, 'cost': HOP_COST, 'families': list(MIX_STIM),
                 'stimulus_commitment': commitment}
        evaluation = {'families': ['local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'mixed'],
                      'stimulus_profile': True}
        out += [cfg(label, s, relational, train, evaluation) for s in SEEDS]
    return out


def retrieval_variants() -> dict:
    """R14F held-out operand lookups: (generator options, episodes)."""
    unseen = {'unseen': True}
    out = {'familiar': ({}, 4), 'unseen': (unseen, 4), 'prefix': ({**unseen, 'prefix_distractors': 8}, 4),
           'anagrams': ({**unseen, 'anagrams': 8}, 4), 'two_hop': ({**unseen, 'chain_share': 1.0}, 4),
           'never_trained_bytes': ({'alphabet': list(range(113, 123))}, 4)}
    for candidates in (32, 64, 96, 272, 1024):
        out[f'candidates_{candidates}'] = ({**unseen, 'distractors': candidates - 16}, 2 if candidates > 100 else 4)
    return out


def selection_config(label: str, seed: int, *, verify: int = 0) -> dict:
    """The R13 operand-retrieval configuration (lookups over window spans, bounded to 1,024 candidates)."""
    extension = {'relationships': ['orient.lookup', 'decide.lookup'], 'candidate_limit': 1024}
    if verify:
        extension['verify_top_k'] = verify
    relational = relational_config(extension=extension, publications=True)
    train = {'steps': R13_STEPS, 'cost': HOP_COST, 'families': ['operand_lookup', 'local'], 'curriculum': []}
    if label == 'selection_supervised':
        train['span_supervision'] = 1.0
    if label == 'selection_curriculum':
        train.update(span_supervision=1.0, span_anneal=True)
    return cfg(label, seed, relational, train, {'operand_variants': True})


def selection_studies(settings=None) -> list:
    autonomous = []
    for s in SEEDS:                               # the R13 autonomous weights, evaluated only
        config = selection_config('selection_autonomous', s)
        config['load'], config['save'] = f'r13_retrieval_operand-{s}.pt', None
        autonomous.append(config)
    return autonomous + [selection_config(label, s) for label in ('selection_supervised', 'selection_curriculum')
                         for s in SEEDS]


def source_profile(tower, episodes: list) -> dict:
    """Which operand the first lookup selects at query positions (argmax)."""
    import torch

    from elpis_unified.relational import evolution
    ext = tower.relational.config.extension
    names = ext.sources()
    counts = {k: 0 for k in ('complete', 'partial', 'over_complete', 'offset0', 'learned', 'register')}
    total = 0
    for ep in episodes:
        with torch.no_grad():
            trace = evolution.run(tower, ep, decisions='hard')
        letters = (ep.x >= 65) & (ep.x <= 90) | (ep.x >= 113) & (ep.x <= 122)
        for r, t in (ep.mask & (ep.x == ord('?'))).nonzero().tolist():
            n = 0
            while t - n - 1 >= 0 and letters[r, t - n - 1]:
                n += 1
            chosen = names[int(trace.lookup[r, t].argmax())]
            if chosen in ('learned', 'register'):
                kind = chosen
            else:
                offset, length = map(int, chosen[4:].split('.'))
                kind = 'offset0' if offset == 0 else 'complete' if length == n else \
                    'partial' if length < n else 'over_complete'
            counts[kind] += 1
            total += 1
    return {k: v / max(1, total) for k, v in counts.items()}


def evaluate_operands(tower, config: dict, cache_dir, seed: int) -> dict:
    """Every variant with ranking alone and with the exact key-byte check among the top eight."""
    import torch

    from elpis_unified.relational import fixtures13
    from elpis_unified.relational.training import evaluate
    verified = r12.build_tower({**config, 'relational': {**config['relational'], 'extension': {
        **config['relational']['extension'], 'verify_top_k': 8}}}, cache_dir)
    verified.relational.load_state_dict(tower.relational.state_dict())
    verified.seal_inference()
    out = {}
    for name, (options, count) in retrieval_variants().items():
        options = {k: (tuple(v) if k == 'lengths' else v) for k, v in options.items()}
        base = seed * 1_000_000 + 500_000 + 60_000 + 100 * list(retrieval_variants()).index(name)
        held = [fixtures13.operand_lookup(base + i, **options) for i in range(count)]
        entry = out[name] = {}
        for label, t in (('ranked', tower), ('verified', verified)):
            report = evaluate(t, held)
            entry[label] = {'accuracy': report['accuracy'], 'kinds': {k: v['accuracy'] for k, v in
                                                                      report['kinds'].items()}}
            entry[label]['first_page_top1'] = first_page_top1(t, held)
        if name in ('unseen', 'anagrams', 'two_hop', 'never_trained_bytes'):
            entry['source_profile'] = source_profile(tower, held)
    return out


def first_page_top1(tower, episodes: list) -> float:
    import torch

    from elpis_unified.relational import evolution
    right = total = 0
    for ep in episodes:
        with torch.no_grad():
            trace = evolution.run(tower, ep, decisions='hard')
        at = ep.mask & (ep.gold[..., 0] >= 0) & (ep.x == ord('?'))
        right += int((trace.index[..., 0] == ep.gold[..., 0])[at].sum())
        total += int(at.sum())
    return right / max(1, total)


INTEGRATED_ABLATIONS = ('memory', 'resident', 'ersa', 'apra')
INTEGRATED_ABLATED = ('lookup', 'chain', 'chain_64', 'assoc4', 'register', 'register_lookup', 'delayed',
                      'memory_mixed', 'register_chain', 'local', 'temporal', 'geometric')
INTEGRATED_SOFT = ('lookup', 'chain', 'assoc4', 'register_lookup', 'delayed', 'memory_mixed', 'register_chain')


def integrated_train(settings: dict, steps: int, **extra) -> dict:
    from elpis_unified.relational import fixtures14
    return {**memory_train(settings), 'families': list(fixtures14.INTEGRATED_MIX), 'steps': steps,
            'curriculum_families': ['lookup', 'chain'], **extra}


def integrated_eval(**extra) -> dict:
    from elpis_unified.relational import fixtures14
    return {'suite': 'integrated', 'entries': list(fixtures14.INTEGRATED_EVALUATION),
            'ablations': list(INTEGRATED_ABLATIONS), 'ablation_entries': list(INTEGRATED_ABLATED),
            'soft_entries': list(INTEGRATED_SOFT), 'substitution': True, **extra}


def integrated_parts(settings: dict) -> tuple:
    """(memory or None, relational extras, training extras) of the integrated principal from the qualifications."""
    memory = {} if settings.get('qualified_memory', True) else None
    successor = settings.get('qualified_second_hop')
    relational, train = SECOND_HOP_ARMS[successor] if successor else ({}, {})
    return memory, relational, train


def integrated_arms(settings: dict, steps: int) -> dict:
    memory, relational, train_extra = integrated_parts(settings)
    base = integrated_train(settings, steps)
    with_parts = {**base, **train_extra}
    principal = lambda **m: {**relational_config(memory=None if memory is None else {**memory, **m}),  # noqa: E731
                             **relational}
    arms = {
        'integ_r13_selected': (relational_config(publications=True), base),
        'integ_indirect': (relational_config(extension={'relationships': ['orient.stimulate']}, publications=True),
                           base),
        'integ_explicit': (relational_config(memory={}), base),
        'integ_integrated': (principal(), with_parts),
        'integ_fixed_ops': (principal(controller='fixed'), with_parts),
        'integ_random_ops': (principal(controller='random'), with_parts),
        'integ_oracle_ops': (principal(controller='oracle'), with_parts),
        'integ_no_access': (principal(read_access=False), {**with_parts, 'ablate': ['resident']}),
    }
    return arms


def integrated_arm_eval(label: str) -> dict:
    # the no-access control is also served without resident reads
    return integrated_eval(always=['resident']) if label == 'integ_no_access' else integrated_eval()


def integrated_calibration_studies(settings=None) -> list:
    out = []
    for steps in (4000, 6000):
        relational, train = integrated_arms(settings, steps)['integ_integrated']
        out.append(cfg(f'integrate_steps{steps}', CALIBRATION_SEED, relational, train, integrated_eval()))
    return out


def select_integrated(result: dict) -> int:
    """The steps with the best seed-1 mean accuracy over the integrated entries."""
    def score(run_):
        held = run_['evaluation']['held_out']
        return (sum(v['accuracy'] for v in held.values()) / len(held), -run_['training']['spec']['steps'])
    return max((r for r in result['runs'] if not r.get('error')), key=score)['training']['spec']['steps']


def integrated_studies(settings) -> list:
    steps = settings['integrated_steps']
    return [cfg(label, s, relational, train, integrated_arm_eval(label))
            for label, (relational, train) in integrated_arms(settings, steps).items() for s in SEEDS]


STUDIES = {'calibration': calibration_studies, 'integrated_calibration': integrated_calibration_studies,
           'integrated': integrated_studies, 'selection': selection_studies, 'stimulation': stimulation_studies, 'hop2_calibration': hop2_calibration_studies, 'hop2': hop2_studies, 'memory': memory_studies, 'credit': credit_studies,
           'temporal': temporal_studies, 'frozen': frozen_studies}


def launch(config: dict, cache: Path) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--run', json.dumps(config), '--cache', str(cache)],
                          capture_output=True, text=True, env=r12.child_env(), timeout=6 * 3600)
    if proc.returncode:
        return {'config': config, 'error': (proc.stdout + proc.stderr)[-4000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', default=None, help='comma-separated study names')
    parser.add_argument('--only', default=None, help='comma-separated label prefixes')
    parser.add_argument('--run', default=None)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'runs'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    cache = Path(args.cache)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS]
    if args.run:
        print(json.dumps(run(json.loads(args.run), cache)))
        return 0
    from harness import environment, git_head                                   # noqa: E402
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    head = git_head()
    studies = args.study.split(',')
    settings = {}
    if any(s not in ('calibration', 'hop2_calibration', 'hop2', 'stimulation', 'selection') for s in studies):
        settings.update(select(json.loads((out / 'calibration.json').read_text()))['settings'])
    if 'integrated_calibration' in studies or 'integrated' in studies:
        qualified = out / 'integration_qualification.json'
        if qualified.is_file():
            settings.update(json.loads(qualified.read_text()))
        if 'integrated' in studies:
            settings['integrated_steps'] = select_integrated(json.loads((out / 'integrated_calibration.json')
                                                                        .read_text()))
    if 'hop2' in studies:
        settings['second_hop'] = select_second_hop(json.loads((out / 'hop2_calibration.json').read_text()))
    queue, reports = [], {}
    for name in studies:
        path = out / f'{name}.json'
        report = json.loads(path.read_text()) if path.is_file() else {'runs': []}
        kept = [r for r in report['runs'] if not r.get('error') and r12.same_sources(r.get('commit', ''))]
        report.update(study=name, environment=environment(), runs=kept, settings=settings)
        if name == 'calibration':
            report['grid'] = {k: list(v) for k, v in GRID.items()}
        reports[name] = (path, report)
        done = {r['config']['name'] for r in kept}
        for config in STUDIES[name](settings):
            if config['name'] in done or args.only and not config['label'].startswith(tuple(args.only.split(','))):
                continue
            queue.append((name, config))

    def save(name):
        path, report = reports[name]
        if name == 'calibration' and report['runs']:
            report['selected'] = select(report)
        if name == 'hop2_calibration' and report['runs']:
            report['selected'] = select_second_hop(report)
        report['git'] = git_head()
        path.write_text(json.dumps(report, indent=1) + '\n')

    total = len(queue)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(launch, config, cache): name for name, config in queue}
        for done_, future in enumerate(concurrent.futures.as_completed(futures), 1):
            name, result = futures[future], future.result()
            result['commit'] = head['commit']
            reports[name][1]['runs'].append(result)
            save(name)
            evaluation = result.get('evaluation', {})
            held = evaluation.get('held_out') or evaluation.get('families', {}) or \
                {k: v['ranked'] for k, v in evaluation.get('operands', {}).items()}
            print(json.dumps({'done': f'{done_}/{total}', 'study': name, 'name': result['config']['name'],
                              'seconds': result.get('seconds'),
                              'accuracy': {k: round(v['accuracy'], 3) for k, v in held.items()},
                              'error': result.get('error', '')[-800:]}), flush=True)
    return 0


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'qualification'))
    sys.exit(main())
