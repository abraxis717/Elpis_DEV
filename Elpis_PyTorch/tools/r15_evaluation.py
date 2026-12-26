"""Evaluation entries, baseline scoring and interventions of the R15 experiments (see r15_experiments.py)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from elpis_unified.recurrent import data, evaluate, metrics
from elpis_unified.relational import fixtures, fixtures14

R13_FAMILIES = ('local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric',
                'register_chain')
R14_ENTRIES = ('lookup', 'chain', 'register', 'retain128', 'retain512', 'register_lookup', 'delayed', 'erase',
               'overwrite', 'assoc1', 'assoc4', 'assoc16', 'local', 'temporal', 'geometric', 'register_chain',
               'lookup_64', 'chain_64')
DEPTHS = (1, 2, 3, 4, 8, 12, 16)
UNSEEN_NODES = tuple(data.NODES[:22]) + data.HELD_NODES


def native(family: str, index: int, rows: int, **options):
    """One entry of fresh graphs; ``index`` keeps entries on different seeds."""
    return lambda seed, split: [data.make(family, data.episode_seed(seed, split, 1000 * index + i), rows, **options)
                                for i in range(1)]


def one(family: str, index: int, rows: int = 256, **options):
    return native(family, index, rows, questions=1, **options)


def full_entries() -> dict:
    out = {f'r13_{f}': (lambda f: lambda seed, split: [data.adapt(e) for e in fixtures.heldout(f, seed, 4)])(f)
           for f in R13_FAMILIES}
    for n in R14_ENTRIES:
        out[f'r14_{n}'] = (lambda n: lambda seed, split: [data.adapt(e) for e in fixtures14.heldout(
            n, seed, fixtures14.INTEGRATED_EVALUATION)])(n)
    i = 10
    for d in DEPTHS:
        out[f'chase_d{d}'] = one('chase', i, depths=(d,), symbols=False)
        out[f'walk_c{d}'] = one('walk', i + 1, counts=(d,), cycle=8, symbols=False)
        i += 2
    out['long17'] = one('unresolved', i, variant='long')
    for k, q in enumerate(('works', 'lives', 'owner', 'owned')):
        out[q] = one('relation', 40 + k, questions_=(q,), symbols=False)
    for k, q in enumerate(('works', 'lives')):
        out[f'{q}_relevant'] = one('relation', 40 + k, questions_=(q,), edit='relevant', symbols=False)
        out[f'{q}_irrelevant'] = one('relation', 40 + k, questions_=(q,), edit='irrelevant', symbols=False)
    out['works_missing'] = one('relation', 46, questions_=('works',), missing=True, symbols=False)
    out['join'] = one('join', 50)
    out['pair'] = one('pair', 51)
    out['redirect'] = one('redirect', 52)
    out['unresolved_missing'] = one('unresolved', 53, variant='missing')
    out['unresolved_loop'] = one('unresolved', 54, variant='loop')
    out['live'] = native('held', 55, 256, role='live')
    out['snapshot'] = native('held', 56, 256, role='snapshot')
    out['register_chase'] = native('register_chase', 60, 256)
    out['relation_reversed'] = one('relation', 61, reversed_form=True, symbols=False)
    out['chase_unseen'] = one('chase', 62, depths=(2, 4), nodes=UNSEEN_NODES, symbols=False)
    out['walk_cycle5'] = one('walk', 63, counts=(2, 4, 8), cycle=5, symbols=False)
    out['walk_cycle24'] = one('walk', 64, counts=(2, 4, 8), cycle=24, symbols=False)
    return out


def calibration_entries() -> dict:
    names = ('lookup', 'chain', 'local', 'register', 'register_lookup', 'delayed', 'overwrite', 'erase', 'retain',
             'temporal', 'geometric', 'assoc')
    out = {n: (lambda n, i: native(n, 100 + i, 64, **({'load': 4} if n == 'assoc' else
                                                    {'horizon': 64} if n == 'retain' else {})))(n, i)
           for i, n in enumerate(names)}
    for d in (1, 2, 4, 8, 16):
        out[f'chase_d{d}'] = one('chase', 120 + d, rows=64, depths=(d,), symbols=False)
    for d in (2, 4, 8, 16):
        out[f'walk_c{d}'] = one('walk', 140 + d, rows=64, counts=(d,), cycle=8, symbols=False)
    for k, q in enumerate(('works', 'lives', 'owner', 'owned')):
        out[q] = one('relation', 160 + k, rows=64, questions_=(q,), symbols=False)
    out['join'] = one('join', 170, rows=64)
    out['pair'] = one('pair', 171, rows=64)
    out['redirect'] = one('redirect', 172, rows=64)
    out['unresolved_missing'] = one('unresolved', 173, rows=64, variant='missing')
    out['unresolved_loop'] = one('unresolved', 174, rows=64, variant='loop')
    out['long17'] = one('unresolved', 175, rows=64, variant='long')
    out['live'] = native('held', 176, 64, role='live')
    out['snapshot'] = native('held', 177, 64, role='snapshot')
    return out


# ------------------------------------------------------------------ execution and scoring
def predict_baseline(tower, ep) -> dict:
    """R13/R14 hard execution through their own library paths, in the R15 output form."""
    from elpis_unified.relational import forward, memory_training as mt
    with torch.no_grad():
        trace, _ = mt._execute(tower, ep, 'hard', (), None, forward.Routes(), None, False)
        logits = mt._logits(tower, trace)
    plan = trace.plan()
    selected = torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0]
    B, T = ep.x.shape
    path = torch.full((B, T, data.MAX_PATH), -1)
    path[..., 0] = torch.where(plan >= 1, trace.index[..., 0], -1)
    path[..., 1] = torch.where(plan >= 2, trace.index[..., 1], -1)
    source = torch.where(plan > 0, 1, 0)
    zeros = torch.zeros(B, T, dtype=torch.long)
    return {'byte': selected.argmax(-1), 'logits': selected, 'status': zeros, 'reads': plan.long(), 'path': path,
            'source': source, 'storage_reads': zeros, 'events': plan.long()}


def predictor(cache: Path, arm: str, seed: int):
    import r15_experiments as exp
    if arm in ('r13', 'r14'):
        import relational_experiments as r12
        if arm == 'r13':
            from elpis_unified.relational import RelationalConfig
            config = {'arm': 'relational', 'seed': seed, 'condition': 'random',
                      'relational': {'dense_hidden': 64}}
            tower = r12.build_tower(config, cache)
            path = cache / f'compact_cost_0.05-{seed}.pt'
        else:
            config = {'arm': 'relational', 'seed': seed, 'condition': 'random',
                      'relational': {'dense_hidden': 64, 'memory': {}, 'relationships': exp.R14_RELATIONSHIPS}}
            tower = r12.build_tower(config, cache)
            path = cache / f'integ_integrated-random-{seed}.pt'
        tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        tower.set_mode(False)
        import hashlib
        return (lambda ep: predict_baseline(tower, ep)), {'checkpoint': path.name,
                                                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if arm == 'r14_balanced':
        from elpis_unified import TowerConfig, UnifiedTower
        from elpis_unified.relational import RelationalConfig
        tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(
            dense_hidden=64, memory={}, relationships=exp.R14_RELATIONSHIPS)))
        path = exp.checkpoint(cache, 'r14_balanced', seed)
        tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        tower.set_mode(False)
        return (lambda ep: predict_baseline(tower, ep)), {'checkpoint': path.name}
    tower, payload = exp.load_tower(cache, arm, seed)
    return (lambda ep, opt=evaluate.Options(): evaluate.run(tower, ep, opt)), {
        'checkpoint': exp.checkpoint(cache, arm, seed).name, 'spec': payload['spec'], 'control': payload['control']}


def score_entry(predict, episodes: list) -> tuple:
    """``(records, by-entry summary)``: non-local questions (and local arithmetic separately)."""
    parts, extra, graph = [], [], 0
    for ep in episodes:
        out = predict(ep)
        rec = metrics.score(ep, out, graph)
        rec['pred'] = out['byte'][ep.mask].numpy().astype(np.int64)
        rec['y'] = ep.y[ep.mask].numpy().astype(np.int64)
        parts.append(rec)
        graph += ep.rows()
    rec = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    local = rec['kind'] == data.KIND['local']
    main = rec if local.all() else {k: v[~local] for k, v in rec.items()}
    summary = metrics.summarize(main)
    summary['by_kind'] = metrics.by_kind(rec, ci=False)
    if local.any() and not local.all():
        summary['local_accuracy'] = round(float(rec['correct'][local].mean()), 4)
    if (main['depth'] > 2).any():
        summary['survival'] = metrics.survival(main)
    return rec, summary


def run(cache: Path, arm: str, seed: int, *, split: str = 'test', suite: str = 'full') -> dict:
    torch.set_num_threads(1)
    predict, info = predictor(cache, arm, seed)
    entries = calibration_entries() if suite == 'calibration' else full_entries()
    report = {'arm': arm, 'seed': seed, 'split': split, 'suite': suite, **info, 'entries': {}}
    records = {}
    started = time.perf_counter()
    for name, build in entries.items():
        rec, summary = score_entry(predict, build(seed, split))
        report['entries'][name] = summary
        records.update({f'{name}/{k}': v for k, v in rec.items()})
    report['seconds'] = round(time.perf_counter() - started, 1)
    stem = f'{arm}-{seed}-{split}-{suite}'
    np.savez_compressed(cache / f'{stem}.npz', **records)
    (cache / f'{stem}.json').write_text(json.dumps(report, sort_keys=True))
    print(stem, report['seconds'], 's')
    return report


# ------------------------------------------------------------------ interventions
def intervention_plan() -> dict:
    """name -> (Options, entries)."""
    o = evaluate.options
    walk = ('chase_d2', 'chase_d4', 'chase_d16', 'walk_c4', 'works')
    deep = ('chase_d4', 'chase_d16', 'walk_c4', 'walk_c16')
    return {
        'two_reads': (o(max_reads=2), ('chase_d4', 'chase_d16', 'walk_c4', 'works', 'r14_lookup', 'r14_chain')),
        'one_read': (o(max_reads=1), ('chase_d1', 'chase_d2', 'chase_d4', 'r14_lookup', 'r14_chain')),
        'identity_bridge': (o(bridge='identity'), walk),
        'permuted_bridge': (o(bridge='permuted'), walk),
        'hypothesis_address': (o(address='hypothesis'), walk),
        'final_recall': (o(final_recall=True), ('r14_register_lookup', 'r14_delayed', 'register_chase', 'live',
                                                'join', 'pair')),
        'no_memory': (o(no_memory=True), ('r14_register_lookup', 'r14_register', 'r14_assoc4', 'live', 'snapshot',
                                          'register_chase', 'r14_local', 'chase_d2')),
        'no_feedback': (o(no_feedback=True), ('redirect', 'chase_d2', 'r14_lookup')),
        'no_early_stop': (o(early_stop=False), ('chase_d2', 'chase_d4', 'walk_c2', 'r14_lookup')),
        'local_only': (o(local_only=True), ('r14_lookup', 'works', 'r14_local', 'r14_register')),
        'no_apra': (o(no_apra=True), ('r14_lookup', 'chase_d2', 'chase_d4', 'r14_register', 'r14_local')),
        'no_resident': (o(no_resident=True), ('r14_lookup', 'chase_d2', 'r14_local', 'r14_register')),
        'direct_copy': (o(direct_copy=True), ('chase_d2', 'chase_d4', 'chase_d16', 'walk_c4')),
        'fixed_depth_2': (o(fixed_depth=2), ('chase_d1', 'chase_d2', 'chase_d4')),
        'fixed_depth_4': (o(fixed_depth=4), ('chase_d2', 'chase_d4', 'chase_d8')),
        'supplied_start': (o(supplied_start=True), deep),
        'supplied_count': (o(supplied_count=True), deep),
        'supplied_start_count': (o(supplied_start=True, supplied_count=True), deep),
        'oracle_source': (o(oracle=('source',)), ('chase_d4', 'works', 'redirect', 'live', 'join')),
        'oracle_start': (o(oracle=('source', 'start')), ('chase_d4', 'works', 'redirect', 'live', 'join')),
        'oracle_pages': (o(oracle=('source', 'pages')), ('chase_d4', 'works', 'redirect', 'live', 'join')),
        'oracle_stop': (o(oracle=('source', 'pages', 'stop')), ('chase_d4', 'works', 'redirect', 'live', 'join')),
        'oracle_memory': (o(oracle=('source', 'pages', 'stop', 'memory')), ('chase_d4', 'works', 'redirect', 'live',
                                                                            'join', 'r14_register_lookup')),
        # each oracle alone (PROTOCOL_ADDENDUM_2026-12-26); source alone and start alone are listed above
        'oracle_only_pages': (o(oracle=('pages',)), ('chase_d4', 'works', 'redirect', 'live', 'join')),
        'oracle_only_stop': (o(oracle=('stop',)), ('chase_d4', 'works', 'redirect', 'live', 'join')),
        'oracle_only_memory': (o(oracle=('memory',)), ('chase_d4', 'works', 'redirect', 'live', 'join',
                                                       'r14_register_lookup'))}


def interventions(cache: Path, seed: int, *, arm: str = 'r15') -> dict:
    torch.set_num_threads(1)
    predict, info = predictor(cache, arm, seed)
    entries = full_entries()
    built = {}
    report = {'arm': arm, 'seed': seed, **info, 'interventions': {}}
    records = {}
    started = time.perf_counter()
    plan = intervention_plan()
    rates_entries = ('chase_d4', 'redirect')
    for name in rates_entries:                                   # rate-matched random operations
        built.setdefault(name, entries[name](seed, 'test'))
        outs = [predict(ep) for ep in built[name]]
        ops = torch.cat([o['ops'].reshape(-1) for o in outs])
        counts = torch.bincount(ops[ops >= 0], minlength=5).float()
        plan[f'random_{name}'] = (evaluate.options(random_ops=tuple((counts / counts.sum()).tolist())), (name,))
    for label, (opt, names) in plan.items():
        report['interventions'][label] = {}
        for name in names:
            built.setdefault(name, entries[name](seed, 'test'))
            rec, summary = score_entry(lambda ep: predict(ep, opt), built[name])
            report['interventions'][label][name] = summary
            records.update({f'{label}/{name}/{k}': v for k, v in rec.items()})
    report['seconds'] = round(time.perf_counter() - started, 1)
    np.savez_compressed(cache / f'{arm}-{seed}-interventions.npz', **records)
    (cache / f'{arm}-{seed}-interventions.json').write_text(json.dumps(report, sort_keys=True))
    print(arm, seed, 'interventions', report['seconds'], 's')
    return report
