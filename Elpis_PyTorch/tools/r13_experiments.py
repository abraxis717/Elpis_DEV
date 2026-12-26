#!/usr/bin/env python3
"""R13 experiments: frozen-faculty relational training over mixed, recall, stimulation and operand tasks.

    python -B tools/r13_experiments.py --study economy            # -> evidence/R13/runs/economy.json
    python -B tools/r13_experiments.py --run '{"name": ...}'      # one configuration, JSON on stdout

One run is one process with one thread and deterministic algorithms (as R12). Studies are defined in
``studies()``; ``--workers`` runs that many at once and completed runs of an existing study file with
the same sources are kept.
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
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402

SEEDS, STEPS = r12.SEEDS, r12.STEPS
CALIBRATION_SEED = 1
RETENTION = (1, 4, 16, 64, 128)
ALL_EXTENSION = ('orient.stimulate', 'orient.lookup', 'decide.lookup', 'orient.retain', 'observe.retain',
                 'state.operand', 'state.copy')
COMPACT = {'dense_hidden': 64}
# the R12 training mix with mixed trajectories added (register, delayed, lookup and local kinds in one row)
MIX_STIM = ('lookup', 'local', 'chain', 'lookup', 'register', 'chain', 'lookup', 'register_lookup', 'register',
            'delayed', 'temporal', 'geometric', 'mixed', 'mixed', 'mixed')
# compositions; recall_chain and register_chain are never trained
MIX_COMPOSE = ('operand_lookup', 'recall_lookup', 'update', 'local', 'register', 'temporal', 'mixed',
               'operand_lookup', 'recall_lookup')
EVAL_STIM = list(r12.EVAL_FAMILIES) + ['mixed']
EVAL_COMPOSE = ['operand_lookup', 'recall_lookup', 'recall_chain', 'update', 'local', 'register', 'temporal', 'mixed']


def relational(name: str, seed: int, *, condition: str = 'random', relational_config=None, train=None,
               evaluation=None, save: bool = False) -> dict:
    cfg = r12.relational(name, condition, seed, relational_config=relational_config, train=train,
                         evaluation=evaluation)
    if save:                                     # local weights, never published (as the wave-1 runs name them)
        cfg['save'] = f'{name}-{seed}.pt'
    return cfg


# ------------------------------------------------------------------ one run
def heldout_sets(seed: int, families: list, options: dict | None = None, count: int = 4) -> dict:
    from elpis_unified.relational import fixtures13
    options = options or {}
    return {f: fixtures13.heldout(f.split(':')[0], seed, count, **_options(options.get(f, {}))) for f in families}


def _options(given: dict) -> dict:
    out = dict(given)
    for key in ('direct_keys', 'keys', 'lengths'):
        if key in out:
            out[key] = tuple(out[key])
    return out


def run(cfg: dict, cache: Path) -> dict:
    import torch

    from elpis_unified.relational import accounting, evolution, fixtures13, forward, operands as opn
    from elpis_unified.relational.training import FrozenTrainer, TrainSpec, evaluate, uses_evolution
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    tower = r12.build_tower(cfg, cache)
    if cfg.get('geometry_code'):
        synthetic_temporal_code(tower)
    seed, train = cfg['seed'], dict(cfg.get('train', {}))
    train.setdefault('steps', STEPS)
    if 'routes' in train:
        train['routes'] = forward.Routes(**{**train['routes'],
                                            **({'probabilities': tuple(train['routes']['probabilities'])}
                                               if 'probabilities' in train['routes'] else {})})
    spec = TrainSpec(seed=seed, **train)
    out: dict = {'config': cfg, 'parameters': {'total': sum(p.numel() for p in tower.parameters())}}
    wanted = cfg.get('eval', {})
    trainer = FrozenTrainer(tower, spec)
    if cfg.get('load'):                                          # evaluation of saved relational weights
        tower.relational.load_state_dict(torch.load(cache / cfg['load'], map_location='cpu', weights_only=True))
    curve, window = [], {}
    for _ in range(0 if cfg.get('load') else spec.steps):
        m = trainer.step()
        window.setdefault(m['family'], []).append(m['task'] if 'task' in m else m['loss'])
        if trainer.step_count % max(1, spec.steps // 10) == 0:
            point = {'step': trainer.step_count, 'p_hop1': round(m['p_hop1'], 3),
                     'task_loss': {f: round(sum(v) / len(v), 3) for f, v in window.items()}}
            if 'credit_positive' in m:
                point['credit_positive'] = round(m['credit_positive'], 3)
            curve.append(point)
            window = {}
    out['training'] = {'curve': curve, 'seconds': round(time.perf_counter() - started, 1), 'spec': spec.to_dict()}
    out['frozen'] = trainer.frozen_conservation()
    report = tower.relational.parameter_report()
    out['parameters'].update(relational=sum(v['total'] for v in report.values()), by_faculty=report,
                             trainable=sum(p.numel() for p in trainer.parameters),
                             active_per_route=accounting.active_parameters(tower),
                             macs=accounting.executed_macs(tower))
    attribution = {}
    for family in wanted.get('attribution', ()):
        if not cfg.get('load'):
            trainer.backward(fixtures13.heldout(family, seed, 1)[0], spec.steps)
            attribution[family] = trainer.gradient_report()
    out['gradient_attribution'] = attribution
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.close()
    if cfg.get('save') and not cfg.get('load'):                 # local weights, never published
        torch.save(tower.relational.state_dict(), cache / cfg['save'])

    routes = forward.Routes(**wanted.get('routes_mode', {}))
    if spec.method == 'value':
        routes = forward.Routes(mode='value', cost=spec.cost)
    elif spec.routes.mode != 'learned' or spec.routes.writes is not None:
        routes = spec.routes
    always = tuple(wanted.get('ablate_always', ()))
    encoder = None
    if tower.relational.config.extension is not None:
        encoder = opn.OperandEncoder(tower, tower.relational.config.namespace.encode())

    def measure(episodes, **kwargs):
        kwargs.setdefault('routes', routes)
        kwargs['ablate'] = tuple(kwargs.get('ablate', ())) + always
        kwargs.setdefault('oracle_pages', spec.oracle_pages)
        generator = torch.Generator().manual_seed(seed)
        return evaluate(tower, episodes, generator=generator, gate_temperature=spec.gate_temperature,
                        stimulate_timing=spec.stimulate_timing, encoder=encoder, **kwargs)

    families = wanted.get('families', list(r12.EVAL_FAMILIES))
    split = lambda names: tuple(names.split('+'))              # 'apra+register' removes both
    held = heldout_sets(seed, families, wanted.get('options'))
    results = {f: measure(held[f]) for f in families}
    out['held_out'] = {f: r12.by_kind(r) for f, r in results.items()}
    out['held_out_pooled'] = r12.pooled(results)
    out['rates'] = r12.rates(results)
    extra = ('stimulations_per_position', 'retentions_per_position', 'publications_per_position')
    out['family_rates'] = {f: {k: round(r[k], 4) for k in ('hops_per_position', 'unnecessary_hop_rate',
                                                           'missing_hop_rate') + extra} for f, r in results.items()}
    out['horizons'] = {f: {k: v['horizon_accuracy'] for k, v in r['kinds'].items() if v.get('horizon_accuracy')}
                       for f, r in results.items()}
    retention = {}
    for horizon in wanted.get('retention', ()):
        episodes = [fixtures13.retain(seed * 1_000_000 + fixtures13.fx.HELD_OFFSET + 40_000 + 97 * horizon + i,
                                      horizon) for i in range(4)]
        r = measure(episodes)
        retention[str(horizon)] = r['kinds']['register']['accuracy']
    if retention:
        out['retention'] = retention
    out['interventions'] = {}
    for name in wanted.get('interventions', ()):
        out['interventions'][name] = r12.pooled({f: measure(held[f][:2], ablate=split(name)) for f in families})
    if out['interventions']:                # the unablated reference on the same two batches as the ablations
        out['interventions_baseline'] = r12.pooled({f: measure(held[f][:2]) for f in families})
    out['route_controls'] = {}
    for name, control in wanted.get('route_controls', {}).items():
        control = dict(control)
        pages = control.pop('oracle_pages', spec.oracle_pages)        # oracle selection may also give the pages
        r = {f: measure(held[f][:2], routes=forward.Routes(**control), oracle_pages=pages) for f in families}
        out['route_controls'][name] = {'kinds': r12.pooled(r), 'rates': r12.rates(r)}
    out['timing_variants'] = {}
    for timing in wanted.get('timing', ()):
        r = {f: evaluate(tower, held[f][:2], routes=routes, ablate=always, stimulate_timing=timing, encoder=encoder,
                         generator=torch.Generator().manual_seed(seed), oracle_pages=spec.oracle_pages)
             for f in families}
        out['timing_variants'][timing] = r12.pooled(r)
    if wanted.get('state_probe'):
        out['state_probe'] = state_probe(tower, seed, spec)
    if wanted.get('rank'):
        out['rank'] = query_rank(tower, {f: held[f] for f in wanted['rank']})
    if wanted.get('cap_activation'):
        out['cap_activation'] = cap_activation(tower, held, spec)
    out['variants'], out['variant_interventions'] = {}, {}
    for name, sets in wanted.get('variants', {}).items():
        episodes = heldout_sets(seed + 1, list(sets), sets)
        r = {f: measure(episodes[f]) for f in episodes}
        out['variants'][name] = {'kinds': r12.pooled(r), 'rates': r12.rates(r),
                                 'by_family': {f: r12.by_kind(x) for f, x in r.items()}}
        for intervention in wanted.get('variant_interventions', {}).get(name, ()):
            ablated = {f: measure(episodes[f], ablate=split(intervention)) for f in episodes}
            out['variant_interventions'].setdefault(name, {})[intervention] = r12.pooled(ablated)
    if wanted.get('key_collisions'):
        out['key_collisions'] = key_collisions(tower)
    out['uses_evolution'] = uses_evolution(tower, spec)
    out['seconds'] = round(time.perf_counter() - started, 1)
    return out


def synthetic_temporal_code(tower) -> None:
    """The R13H geometry fixture: random towers have a zero temporal code, so a temporal signal changes their
    geometry only through the addressed column itself. A deterministic nonzero code (each head's row of norm equal
    to the conditioning bound) is written into the frozen parameter before training. Synthetic, not a pretrained
    asset; it is frozen like every faculty parameter."""
    import torch
    generator = torch.Generator().manual_seed(1713)
    code = torch.randn(tower.geometry.code.shape, generator=generator, dtype=torch.float32)
    with torch.no_grad():
        tower.geometry.code.copy_(tower.geometry.bound * code / code.norm(dim=-1, keepdim=True))
    tower.authority.capture()


def key_collisions(tower) -> dict:
    """Structural collisions of the frozen page encoder: the share of one pool's identities whose page key equals
    another identity's (to 1e-4; the untrained encoder is order-blind inside an 8-byte group, so anagrams meet)."""
    import torch

    from elpis_unified.relational import faculties as ops, fixtures13
    namespace = tower.relational.config.namespace.encode()
    out = {}
    for name, unseen in (('familiar', False), ('unseen', True)):
        identities = [s for length in (1, 2, 3) for s in fixtures13.pool(length, unseen)]
        with torch.no_grad():
            keys = ops.page_keys(tower, torch.stack([fixtures13.page(namespace, s, b'a') for s in identities]))
        _, inverse, counts = torch.unique((keys * 1e4).round(), dim=0, return_inverse=True, return_counts=True)
        out[name] = {'identities': len(identities),
                     'colliding_share': float((counts[inverse] > 1).float().mean())}
    return out


def state_probe(tower, seed: int, spec) -> dict:
    """Recurrent state under stimulation on long retention rows: norms, protected columns and the gradient
    of the final loss with respect to the stimulation parameters as the delay grows."""
    import torch

    from elpis_unified.relational import evolution, fixtures13, forward
    out: dict = {'horizons': {}}
    initial = tower.new_state(1).cells[0][..., :3]
    stimulation = [(n, p) for n, p in tower.relational.named_parameters() if 'stimulate' in n]
    for horizon in (4, 16, 64, 128):
        ep = fixtures13.retain(seed * 1_000_000 + fixtures13.fx.HELD_OFFSET + 90_000 + horizon, horizon, rows=4)
        with torch.no_grad():
            trace = evolution.run(tower, ep, decisions='hard', stimulate_timing=spec.stimulate_timing)
        record = {'orientation_rms_last': float(trace.h[:, -1].pow(2).mean().sqrt()),
                  'orientation_rms_max': float(trace.h.pow(2).mean(-1).sqrt().max())}
        if stimulation:
            for _, p in stimulation:
                p.requires_grad_(True)
            tower.relational.zero_grad(set_to_none=True)
            trace = evolution.run(tower, ep, decisions='soft', stimulate_timing=spec.stimulate_timing)
            logits = evolution.plan_logits(tower, trace)
            expected = (trace.plan_probabilities()[..., None] * logits).sum(0)
            loss = torch.nn.functional.cross_entropy(expected[ep.mask], ep.y[ep.mask])
            grads = torch.autograd.grad(loss, [p for _, p in stimulation], allow_unused=True)
            record['stimulation_gradient_norm'] = float(sum(g.pow(2).sum() for g in grads if g is not None) ** 0.5)
            for _, p in stimulation:
                p.requires_grad_(False)
        out['horizons'][str(horizon)] = record
    state = tower.new_state(1)
    x = torch.randint(48, 58, (1, 257), generator=torch.Generator().manual_seed(seed))
    payload = torch.randn(1, 128, generator=torch.Generator().manual_seed(seed + 1))
    norms = []
    with torch.no_grad():
        for t in range(256):
            evolution.step_serial(tower, x[:, t:t + 1], state, payload)
            if t % 3 == 0:
                evolution.latent_step(tower, state, evolution.latent_payload(tower, payload, None, None),
                                      torch.ones(1))
            norms.append(float(state.cells[0].norm()))
    out['forced_stimulation_256'] = {'state_norm_first': norms[0], 'state_norm_max': max(norms),
                                     'state_norm_last': norms[-1],
                                     'protected_columns_unchanged': bool(torch.equal(state.cells[0][..., :3],
                                                                                    initial))}
    return out


def cap_activation(tower, held: dict, spec) -> dict:
    """How often the integration correction is cut to the cap at scored positions, per family."""
    import torch

    from elpis_unified.relational import evolution
    sub = tower.relational
    out = {}
    for family, episodes in held.items():
        ratios = []
        for ep in episodes[:2]:
            with torch.no_grad():
                trace = evolution.run(tower, ep, decisions='hard', stimulate_timing=spec.stimulate_timing)
                correction = sub.integrate(trace.z, trace.messages)
                ratio = correction.pow(2).mean(-1).sqrt() / (sub.config.integrate_cap * trace.z.pow(2).mean(-1).sqrt())
            plan = trace.plan()
            selected = torch.gather(ratio, 0, plan[None].expand(1, *plan.shape))[0]
            ratios += selected[ep.mask].tolist()
        out[family] = {'capped_fraction': sum(r > 1 for r in ratios) / max(1, len(ratios)),
                       'median_ratio': sorted(ratios)[len(ratios) // 2] if ratios else None}
    return out


def query_rank(tower, sets: dict) -> dict:
    """Rank of the gold page under the learned first query, on scored positions that need it."""
    import torch

    from elpis_unified.relational import evolution, faculties as ops
    sub = tower.relational
    out = {}
    for family, episodes in sets.items():
        ranks, candidates, margins = [], [], []
        for ep in episodes:
            with torch.no_grad():
                trace = evolution.run(tower, ep, decisions='hard')
                u = trace.h + sub.emit('orient.query', h=trace.h)
                q = tower.harp.project_query(u.reshape(-1, 128)).reshape(*u.shape[:2], -1)
                keys, mask = ops.page_keys(tower, ep.pages), ops.cue_mask(ep.pages, sub.config.namespace.encode())
                scores = torch.einsum('btk,bpk->btp', q, keys).masked_fill(~mask[:, None, :], float('-inf'))
            for r, t in (ep.mask & (ep.gold[..., 0] >= 0)).nonzero().tolist():
                s, gold = scores[r, t], int(ep.gold[r, t, 0])
                ranks.append(int((s > s[gold]).sum()) + 1)
                candidates.append(int(mask[r].sum()))
                others = s.clone()
                others[gold] = float('-inf')
                if candidates[-1] > 1:
                    margins.append(float(s[gold] - others.max()))
        if ranks:
            ordered = sorted(ranks)
            out[family] = {'query': 'the learned first query (orient.query)', 'queries': len(ranks),
                           'top1': sum(k == 1 for k in ranks) / len(ranks),
                           'median_rank': ordered[len(ordered) // 2], 'mean_rank': sum(ranks) / len(ranks),
                           'mean_candidates': sum(candidates) / len(candidates),
                           'median_margin': sorted(margins)[len(margins) // 2] if margins else None}
    return out


# ------------------------------------------------------------------ studies
def _rc(extension=None, extra=()) -> dict:
    """A compact relational configuration: R12 relationships plus ``extra``, and an extension."""
    from elpis_unified.relational.config import RelationalConfig
    config = {**COMPACT, 'relationships': list(RelationalConfig().relationships) + list(extra)}
    if extension:
        config['extension'] = extension
    return config


def stimulation_studies(cost: float) -> dict:
    """R13C (and the learned arm of R13F): every arm on the same mix, seeds, steps and hop cost."""
    train = {'steps': STEPS, 'cost': cost, 'families': list(MIX_STIM)}
    wanted = {'families': EVAL_STIM, 'retention': list(RETENTION),
              'interventions': ['ersa_recurrence', 'ersa', 'register', 'apra+register', 'harp']}
    learned = {**wanted, 'interventions': wanted['interventions'] + ['relation:observe.stimulate',
                                                                     'relation:orient.stimulate'],
               'timing': ['always', 'oracle'], 'state_probe': True}
    observe, feedback = ('observe.stimulate',), {'relationships': ['orient.stimulate']}
    internal = {'relationships': ['orient.stimulate', 'orient.evolve']}
    arms = {'stim_none': (_rc(), {}, wanted, SEEDS), 'stim_evidence': (_rc(extra=observe), {}, learned, SEEDS),
            'stim_feedback': (_rc(feedback), {}, learned, SEEDS),
            'stim_both': (_rc(feedback, observe), {}, learned, SEEDS),
            'stim_no_recurrence': (_rc(feedback, observe), {'ablate': ['ersa_recurrence']},
                                   {**wanted, 'ablate_always': ['ersa_recurrence']}, SEEDS),
            'stim_internal': (_rc(internal, observe), {}, {**learned, 'interventions': learned['interventions']
                                                           + ['relation:orient.evolve']}, SEEDS),
            # diagnostics on one seed
            'stim_fixed': (_rc({'stimulus_control': 'fixed'}), {}, wanted, SEEDS[:1]),
            'stim_random': (_rc({'stimulus_control': 'random'}), {}, wanted, SEEDS[:1]),
            'stim_oracle_timing': (_rc(feedback, observe), {'stimulate_timing': 'oracle'}, wanted, SEEDS[:1])}
    return {'stimulation': [relational(label, s, relational_config=rc, train={**train, **extra_train},
                                       evaluation=evaluation, save=True)
                            for label, (rc, extra_train, evaluation, seeds) in arms.items() for s in seeds]}


def credit_studies(cost: float, baseline_cache: str | None = None) -> dict:
    """R13D: temporal credit on the R12 mix. The baseline is the B runs' compact arm (saved weights)."""
    train = {'steps': STEPS, 'cost': cost}
    wanted = {'retention': list(RETENTION), 'interventions': ['register', 'ersa_recurrence']}
    retention = {'relationships': ['orient.retain', 'observe.retain', 'state.operand', 'state.copy']}
    oracle = {'mode': 'learned', 'writes': 'oracle'}
    arms = {'credit_oracle_writes': (_rc(), {'routes': oracle}), 'credit_fixed_writes': (_rc(), {'routes': {
        'mode': 'learned', 'writes': 'fixed'}}), 'credit_random_writes': (_rc(), {'routes': {
            'mode': 'learned', 'writes': 'random', 'probabilities': [0.25, 0.5, 0.05]}}),
            'credit_counterfactual': (_rc(), {'credit': 'counterfactual'}),
            'credit_retention': (_rc(retention), {})}
    out = {'credit': [relational(label, s, relational_config=rc, train={**train, **extra},
                                 evaluation={**wanted, 'interventions': wanted['interventions'] + (
                                     ['relation:state.copy', 'relation:state.operand'] if 'retention' in label
                                     else [])}, save=True)
                      for label, (rc, extra) in arms.items() for s in SEEDS]}
    out['credit_baseline'] = []
    for s in SEEDS:                                  # evaluate the saved B weights, no training
        cfg = relational(f'credit_baseline', s, relational_config=_rc(), train=dict(train), evaluation=wanted)
        cfg['load'] = f'compact_cost_{cost}-{s}.pt'
        out['credit_baseline'].append(cfg)
    return out


def retrieval_studies(cost: float) -> dict:
    """R13E: identity retrieval on the operand schema; training on familiar identities only."""
    train = {'steps': STEPS, 'cost': cost, 'families': ['operand_lookup', 'local'], 'curriculum': []}
    unseen = {'unseen': True}
    variants = {'unseen': {'operand_lookup': unseen},
                'unseen_distractors': {'operand_lookup': {**unseen, 'distractors': 32, 'prefix_distractors': 8}},
                'unseen_80_pages': {'operand_lookup': {**unseen, 'distractors': 80}},
                'unseen_256_pages': {'operand_lookup': {**unseen, 'distractors': 256}},
                'unseen_length4': {'operand_lookup': {**unseen, 'lengths': [4]}},
                'unseen_two_hop_only': {'operand_lookup': {**unseen, 'chain_share': 1.0}}}
    wanted = {'families': ['operand_lookup', 'local'], 'variants': variants, 'interventions': ['harp', 'apra'],
              'variant_interventions': {'unseen': ['harp', 'apra']}, 'rank': ['operand_lookup'],
              'key_collisions': True}
    operand = {'relationships': ['orient.lookup', 'decide.lookup'], 'candidate_limit': 1024}
    lookups = ['harp', 'apra', 'relation:orient.lookup', 'relation:decide.lookup']
    out = []
    for label, rc, extra, seeds, evaluation in (
            ('retrieval_learned_query', _rc(), {}, SEEDS, wanted),
            ('retrieval_operand', _rc(operand), {}, SEEDS,
             {**wanted, 'interventions': lookups, 'variant_interventions': {'unseen': lookups}}),
            ('retrieval_gold_pages', _rc(), {'oracle_pages': True}, SEEDS[:1], wanted)):
        out += [relational(label, s, relational_config=rc, train={**train, **extra}, evaluation=evaluation, save=True)
                for s in seeds]
    return {'retrieval': out}


def composition_studies(cost: float, stimulation: bool) -> dict:
    """R13G: compositions of relationships; recall_chain is never trained."""
    train = {'steps': STEPS, 'cost': cost, 'families': list(MIX_COMPOSE), 'curriculum': []}
    relationships = ['orient.lookup', 'decide.lookup', 'orient.retain', 'observe.retain', 'state.operand',
                     'state.copy'] + (['orient.stimulate'] if stimulation else [])
    extra = ()                                  # evidence stimulation is not combined with operand lookups
    learned = {'relationships': relationships, 'candidate_limit': 1024}
    unseen = {'recall_lookup': {'unseen': True}, 'update': {'unseen': True},
              'operand_lookup': {'unseen': True}, 'recall_chain': {'unseen': True}}
    wanted = {'families': EVAL_COMPOSE, 'variants': {'unseen': unseen}, 'interventions': [
        'harp', 'apra', 'ersa_recurrence', 'register', 'temporal', 'geometry', 'relation:orient.lookup',
        'relation:decide.lookup', 'relation:orient.retain', 'relation:observe.retain', 'relation:state.operand',
        'relation:state.copy'] + (['relation:orient.stimulate'] if stimulation else []),
        'route_controls': {'oracle': {'mode': 'oracle', 'oracle_pages': True}}}
    fixed = {**learned, 'fixed_sources': ['span0.1', 'value']}
    arms = {'compose_learned': (_rc(learned, extra), {}, wanted),
            'compose_predefined_plans': (_rc(), {}, {**wanted, 'interventions': ['harp', 'apra', 'register']}),
            'compose_fixed_sequence': (_rc(fixed, extra), {}, {**wanted, 'interventions': ['harp', 'apra']}),
            'compose_random_selection': (_rc({**learned, 'random_selection': True}, extra), {},
                                         {**wanted, 'interventions': ['harp', 'apra']}),
            'compose_no_faculty_access': (_rc(learned, extra), {'ablate': ['harp', 'apra', 'ersa_recurrence']},
                                          {**wanted, 'ablate_always': ['harp', 'apra', 'ersa_recurrence'],
                                           'interventions': []})}
    return {'composition': [relational(label, s, relational_config=rc, train={**train, **extra_train},
                                       evaluation=evaluation, save=True)
                            for label, (rc, extra_train, evaluation) in arms.items() for s in SEEDS]}


def compatibility_studies(cost: float) -> dict:
    """R13H: the narrowly targeted interface correction (input calibration) against the plain interfaces on
    synthetically pretrained frozen faculties, and as a no-harm check on random ones."""
    train = {'steps': STEPS, 'cost': cost}
    wanted = {'interventions': list(r12.LIGHT_EVAL['interventions']), 'cap_activation': True}
    out = []
    for label, condition, extra, seeds in (('compat_plain', 'pretrained', {}, SEEDS),
                                          ('compat_calibrated', 'pretrained', {'calibration': ['h', 'z']}, SEEDS),
                                          ('compat_calibrated_random', 'random', {'calibration': ['h', 'z']},
                                           SEEDS[:1])):
        out += [relational(label, s, condition=condition, relational_config=_rc(), train={**train, **extra},
                           evaluation=wanted, save=True) for s in seeds]
    # the geometry fixture against the same mix with the zero code; 'geometry_code' marks the synthetic tower
    geometry = {**train, 'families': ['temporal', 'geometric'], 'curriculum': []}
    measured = {'families': ['temporal', 'geometric', 'local'], 'interventions': ['geometry', 'temporal']}
    for label, code in (('geometry_zero_code', False), ('geometry_synthetic_code', True)):
        for s in SEEDS:
            cfg = relational(label, s, relational_config=_rc(), train=dict(geometry), evaluation=measured)
            out.append({**cfg, 'geometry_code': True} if code else cfg)
    return {'compatibility': out}


def followup_studies(cost: float) -> dict:
    """Post hoc, not a gate arm. Added after R13C runs showed that ``observe.stimulate`` reads through the soft
    route weight once a hop cost holds the route probability down (soft accuracy 1.00, serving accuracy about
    0.2 on local prediction), which confounds ``stim_internal``. This measures learned byte-free evolution with
    the orientation feedback alone."""
    train = {'steps': STEPS, 'cost': cost, 'families': list(MIX_STIM)}
    wanted = {'families': EVAL_STIM, 'retention': list(RETENTION),
              'interventions': ['ersa_recurrence', 'ersa', 'register', 'apra+register', 'harp',
                                'relation:orient.stimulate', 'relation:orient.evolve'],
              'timing': ['always', 'oracle'], 'state_probe': True}
    internal = _rc({'relationships': ['orient.stimulate', 'orient.evolve']})
    return {'stimulation_followup': [relational('stim_internal_feedback', s, relational_config=internal,
                                                train=dict(train), evaluation=wanted, save=True) for s in SEEDS]}


def studies(cost: float = 0.03, compose_stimulation: bool = True) -> dict:
    out: dict = {**stimulation_studies(cost), **followup_studies(cost), **credit_studies(cost),
                 **retrieval_studies(cost), **composition_studies(cost, compose_stimulation),
                 **compatibility_studies(cost)}
    # R13B: the compact cost study, the configurations of wave 1 (run with the R12 code at fe77088; these
    # configurations use the R12 forward pass, so this tool reproduces them bit for bit).
    compact = lambda label, seed, train, save=False: relational(  # noqa: E731
        label, seed, relational_config=dict(COMPACT), train={'steps': STEPS, **train},
        evaluation={'interventions': list(r12.LIGHT_EVAL['interventions'])}, save=save)
    out['economy_calibration'] = [compact(f'compact_cost_{c}', CALIBRATION_SEED, {'cost': c}, True)
                                  for c in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)]
    out['economy'] = [compact('compact_cost_0.03', s, {'cost': 0.03}, True) for s in SEEDS]
    for label, routes in (('compact_fixed_direct', {'mode': 'fixed', 'hops': 0}),
                          ('compact_fixed_one', {'mode': 'fixed', 'hops': 1}),
                          ('compact_fixed_two', {'mode': 'fixed', 'hops': 2}),
                          ('compact_random_routes', {'mode': 'random', 'probabilities': [0.25, 0.5, 0.05]}),
                          ('compact_oracle_routes', {'mode': 'oracle'})):
        out['economy'] += [compact(label, s, {'routes': routes}) for s in SEEDS]
    if cost not in (0.0, 0.03):                      # the principal seeds of the selected cost
        out['economy_selected'] = [compact(f'compact_cost_{cost}', s, {'cost': cost}, True) for s in SEEDS]
    return out


def launch(cfg: dict, cache: Path) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--run', json.dumps(cfg), '--cache', str(cache)],
                          capture_output=True, text=True, env=r12.child_env(), timeout=14400)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-4000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', default=None, help='comma-separated study names')
    parser.add_argument('--cost', type=float, default=0.03, help='the hop cost selected by the B calibration')
    parser.add_argument('--no-compose-stimulation', action='store_true',
                        help='R13G without stimulation relationships (when R13C does not qualify them)')
    parser.add_argument('--run', default=None, help='one run configuration (JSON)')
    parser.add_argument('--cache', default=str(Path(tempfile.gettempdir()) / 'elpis-r13-cache'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--only', default=None, help='comma-separated prefixes of run names to execute')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R13' / 'runs'))
    args = parser.parse_args(argv)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    if args.run is not None:
        print(json.dumps(run(json.loads(args.run), cache)))
        return 0
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    from harness import environment, git_head
    table = studies(args.cost, not args.no_compose_stimulation)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    head = git_head()
    reports, queue, started = {}, [], time.perf_counter()
    unknown = [n for n in args.study.split(',') if n not in table]
    if unknown:
        raise SystemExit(f'unknown study {unknown}; known: {sorted(table)}')
    for name in args.study.split(','):
        configs = table[name]
        if args.only:
            configs = [c for c in configs if any(c['name'].startswith(p) for p in args.only.split(','))]
        target = out / f'{name}.json'
        report = {'schema': 'elpis-relational-study/1', 'study': name, 'environment': environment(), 'git': head,
                  'steps': STEPS, 'seeds': list(SEEDS), 'runs': []}
        if target.is_file():
            previous = json.loads(target.read_text())
            if r12.same_sources(previous['git']['commit']):
                report['runs'] = [r for r in previous['runs'] if 'error' not in r]
        done = {r['config']['name'] for r in report['runs']}
        reports[name] = (target, report)
        queue += [(name, c) for c in configs if c['name'] not in done]

    def save(name):
        target, report = reports[name]
        report['runs'].sort(key=lambda r: r['config']['name'])
        report['seconds'] = round(time.perf_counter() - started, 1)
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=1) + '\n')
        tmp.replace(target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(launch, cfg, cache): name for name, cfg in queue}
        for done_, future in enumerate(concurrent.futures.as_completed(futures), 1):
            name, result = futures[future], future.result()
            reports[name][1]['runs'].append(result)
            save(name)
            pooled_ = result.get('held_out_pooled', {})
            print(json.dumps({'done': f'{done_}/{len(queue)}', 'study': name, 'name': result['config']['name'],
                              'seconds': result.get('seconds'),
                              'accuracy': {k: v['accuracy'] for k, v in pooled_.items()},
                              'error': result.get('error', '')[-500:]}), flush=True)
    for name in reports:
        save(name)
        print(f'{name}: {len(reports[name][1]["runs"])} runs -> {reports[name][0]}', flush=True)
    return 0


if __name__ == '__main__':
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    sys.exit(main())
