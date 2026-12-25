#!/usr/bin/env python3
"""R14: evidence files and the qualification matrix from the run files, against the predeclared gates.

    python -B tools/r14_report.py [--evidence evidence/R14]

Deterministic over its inputs: the gate evaluation was written before the principal results. A gate whose inputs
do not exist is NOT RUN; nothing is filled in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (40001, 7, 123)
MEMORY_ARMS = ('mem_reference', 'mem_indirect', 'mem_internal', 'mem_fixed', 'mem_oracle', 'mem_exact', 'mem_dense',
               'mem_random', 'mem_noaccess', 'mem_augment', 'mem_override')


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def study(evidence: Path, name: str) -> dict:
    """``{(label, seed): run}`` of a study file (runs without errors)."""
    report = load(evidence / 'runs' / f'{name}.json')
    if report is None:
        return {}
    return {(r['config']['label'], r['config']['seed']): r for r in report['runs'] if not r.get('error')}


def values(runs: dict, label: str, pick) -> list | None:
    out = []
    for seed in SEEDS:
        run = runs.get((label, seed))
        if run is None:
            return None
        out.append(pick(run))
    return out


def mean(xs) -> float | None:
    return None if xs is None else sum(xs) / len(xs)


def held(entry: str, field: str = 'accuracy'):
    return lambda run: run['evaluation']['held_out'][entry][field]


def ablated(intervention: str, entry: str):
    return lambda run: run['evaluation']['ablations'][intervention][entry]['accuracy']


def table(runs: dict, label: str, entries) -> dict | None:
    out = {}
    for entry in entries:
        xs = values(runs, label, held(entry))
        if xs is None:
            return None
        out[entry] = {'mean': round(mean(xs), 4), 'per_seed': [round(x, 4) for x in xs]}
    return out


def status(ok: bool | None) -> str:
    return 'NOT RUN' if ok is None else 'PASS' if ok else 'FAIL'


def every(xs, threshold) -> bool | None:
    return None if xs is None else all(x >= threshold for x in xs)


def gate(name: str, ok, **numbers) -> dict:
    return {'gate': name, 'status': status(ok), **{k: v for k, v in numbers.items() if v is not None}}


def rounded(xs):
    return None if xs is None else [round(x, 4) for x in xs]


# ------------------------------------------------------------------ gates
def mechanical_gates(evidence: Path, runs: dict) -> list:
    contracts = load(evidence / 'q14_memory_contracts.json')
    events = load(evidence / 'q14_events.json')
    out = []
    for label, receipt in (('memory operator contracts (q14_memory_contracts)', contracts),
                           ('event semantics (q14_events)', events)):
        ok = None if receipt is None else receipt['checks_failed'] == 0
        out.append(gate(label, ok, checks=None if receipt is None else
                        f"{receipt['checks_passed']}/{receipt['checks_total']}"))
    frozen = [r['frozen']['unchanged'] for r in runs.values() if 'frozen' in r]
    out.append(gate('frozen hash changes across every training run: 0', None if not frozen else all(frozen),
                    runs=len(frozen)))
    return out


def learned_memory_gates(runs: dict, arm: str) -> list:
    out = []
    register = values(runs, arm, held('register'))
    out.append(gate(f'{arm}: isolated register recall >= 0.90 every seed', every(register, 0.90),
                    per_seed=rounded(register)))
    retain = values(runs, arm, held('retain128'))
    out.append(gate(f'{arm}: retention at H128 >= 0.85 every seed', every(retain, 0.85), per_seed=rounded(retain)))
    for entry in ('register_lookup', 'delayed'):
        xs = values(runs, arm, held(entry))
        ok = None if xs is None else mean(xs) >= 0.70 and min(xs) >= 0.531
        out.append(gate(f'{arm}: {entry} >= 0.70 mean and >= 0.531 every seed', ok, mean=None if xs is None else
                        round(mean(xs), 4), per_seed=rounded(xs)))
    load4 = values(runs, arm, held('assoc4'))
    out.append(gate(f'{arm}: associations at load 4 >= 0.80 every seed', every(load4, 0.80), per_seed=rounded(load4)))
    for entry in ('register', 'register_lookup', 'delayed', 'assoc4'):
        intact, removed = values(runs, arm, held(entry)), values(runs, arm, ablated('memory', entry))
        drop = None if intact is None or removed is None else [a - b for a, b in zip(intact, removed)]
        out.append(gate(f'{arm}: associative-state neutralization drop >= 0.25 on {entry}', None if drop is None else
                        mean(drop) >= 0.25, mean_drop=None if drop is None else round(mean(drop), 4),
                        per_seed=rounded(drop)))
    mixed = values(runs, arm, held('memory_mixed'))
    for control in ('mem_fixed', 'mem_random'):
        other = values(runs, control, held('memory_mixed'))
        margin = None if mixed is None or other is None else mean(mixed) - mean(other)
        out.append(gate(f'{arm}: beats {control} by >= 0.10 on memory_mixed', None if margin is None else
                        margin >= 0.10, margin=None if margin is None else round(margin, 4)))
    local = values(runs, arm, held('local'))
    reference = values(runs, 'mem_noaccess', held('local'))
    floor = None if reference is None else max(mean(reference), 0.982) - 0.02
    out.append(gate(f'{arm}: local >= max(no-access, 0.982) - 0.02', None if local is None or floor is None else
                    mean(local) >= floor, mean=None if local is None else round(mean(local), 4),
                    floor=None if floor is None else round(floor, 4)))
    return out


def economy(runs: dict, arm: str, entries=('assoc4', 'register', 'memory_mixed', 'register_lookup', 'delayed')) -> list:
    out = []
    for operation in ('write', 'erase', 'read'):
        recall, unnecessary = [], []
        for entry in entries:
            for seed in SEEDS:
                run = runs.get((arm, seed))
                if run is None:
                    return [gate(f'{arm}: economy', None)]
                ops = run['evaluation']['held_out'][entry].get('operations', {}).get(operation)
                if ops and ops['oracle_positions']:
                    recall.append(ops['necessary_recall'])
                    unnecessary.append(ops['unnecessary_rate'])
        if recall:
            out.append(gate(f'{arm}: necessary {operation} recall >= 0.95', mean(recall) >= 0.95,
                            mean=round(mean(recall), 4)))
            out.append(gate(f'{arm}: unnecessary {operation} rate <= 0.15', mean(unnecessary) <= 0.15,
                            mean=round(mean(unnecessary), 4)))
    return out


# ------------------------------------------------------------------ evidence builders
def learned_memory_control(evidence: Path, runs: dict) -> dict | None:
    if not runs:
        return None
    entries = ['assoc1', 'assoc2', 'assoc4', 'assoc8', 'assoc16', 'overwrite', 'erase', 'register', 'retain1',
               'retain4', 'retain16', 'retain64', 'retain128', 'retain256', 'retain512', 'register_lookup', 'delayed',
               'local', 'lookup', 'memory_mixed', 'assoc_unseen']
    arms = {a: table(runs, a, entries) for a in MEMORY_ARMS}
    ablations = {}
    for arm in MEMORY_ARMS:
        for intervention in ('memory', 'resident', 'ersa'):
            try:
                rows = {e: rounded(values(runs, arm, ablated(intervention, e))) for e in
                        ('assoc4', 'register', 'retain16', 'register_lookup', 'delayed', 'memory_mixed', 'local',
                         'lookup')}
            except KeyError:
                continue
            if all(v is not None for v in rows.values()):
                ablations.setdefault(arm, {})[intervention] = rows
    soft = {}
    for arm in ('mem_exact', 'mem_dense'):
        for entry in ('assoc4', 'register_lookup', 'delayed', 'memory_mixed'):
            xs = values(runs, arm, held(entry, 'soft_accuracy')) if values(runs, arm, held(entry)) else None
            if xs is not None:
                hard = values(runs, arm, held(entry))
                soft.setdefault(arm, {})[entry] = {'soft': rounded(xs), 'hard': rounded(hard),
                                                   'gap': round(mean(xs) - mean(hard), 4)}
    exact = {a: {e: rounded(values(runs, a, held(e, 'exact_read_rate')))
                 for e in ('assoc4', 'assoc16', 'memory_mixed')}
             for a in ('mem_exact', 'mem_dense', 'mem_augment', 'mem_override') if values(runs, a, held('assoc4'))}
    return {'schema': 'elpis-r14-learned-memory-control/1', 'arms': arms, 'ablations': ablations,
            'soft_beside_hard': soft, 'exact_read_rate': exact,
            'gates': learned_memory_gates(runs, 'mem_exact') + economy(runs, 'mem_exact'),
            'dense_gates_reported': learned_memory_gates(runs, 'mem_dense')}


def temporal_credit(runs_credit: dict, runs_memory: dict) -> dict | None:
    if not runs_credit:
        return None
    entries = ['assoc4', 'overwrite', 'erase', 'register', 'register_lookup', 'delayed', 'memory_mixed', 'local']
    arms = {a: table(runs_credit, a, entries) for a in ('credit_immediate', 'credit_delayed', 'credit_cfwrite',
                                                        'credit_cfread')}
    arms['combined'] = table(runs_memory, 'mem_exact', entries)
    return {'schema': 'elpis-r14-memory-temporal-credit/1', 'arms': arms,
            'note': 'supervision is training-only; credit sources per arm as predeclared'}


def parameter_ownership(runs: dict, capacity: dict | None) -> dict | None:
    if not runs:
        return None
    out = {}
    for arm in MEMORY_ARMS:
        run = runs.get((arm, SEEDS[0]))
        if run is None:
            continue
        p = run['parameters']
        out[arm] = {'total': p['total'], 'trainable': p['trainable'], 'relational': p['relational'],
                    'frozen': run['frozen']['frozen_parameters'],
                    'by_part': {k: v.get('total') for k, v in p['by_part'].items()},
                    'within_budget': p['trainable'] <= 275203}
    return {'schema': 'elpis-r14-parameter-ownership/1', 'budget': {'r13_trainable': 250185, 'maximum': 275203},
            'arms': out, 'private_state': None if capacity is None else capacity.get('private_state')}


def internal_events(evidence: Path, runs: dict) -> tuple:
    events = load(evidence / 'q14_events.json')
    if events is None:
        return None, None
    measured = events['metrics']['internal_event_semantics']
    semantics = {'schema': 'elpis-r14-internal-event-semantics/1',
                 'quantities': {'external_position': 'advances only when a byte is admitted or committed',
                                'internal_sequence': 'identity of every executed or proposed operation; never reused',
                                'memory_revision': 'committed explicit transitions (and revisions) of the drone',
                                'conv_history': 'changed only by the frozen byte or latent block',
                                'orientation_revision': 'a published orientation changed',
                                'context_revision': 'resident context published or changed'},
                 'measured': measured}
    evolution = {'schema': 'elpis-r14-independent-memory-evolution/1',
                 'arms': {'A_latent_transition': measured.get('A_latent_transition'),
                          'B_direct_operations': {k: v for k, v in measured.items() if k.startswith('B_')},
                          'C_read_then_revision': measured.get('C_read_then_revision'),
                          'D_internal_event_history': 'not introduced: no need was measured'}}
    return semantics, evolution


def learned_internal(runs: dict) -> dict | None:
    arms = ('mem_internal', 'mem_exact', 'mem_indirect', 'mem_reference')
    entries = ['register', 'retain16', 'retain128', 'register_lookup', 'delayed', 'assoc4', 'memory_mixed', 'local']
    tables = {a: table(runs, a, entries) for a in arms}
    if tables['mem_internal'] is None or tables['mem_exact'] is None:
        return None
    return {'schema': 'elpis-r14-learned-internal-evolution/1', 'arms': tables,
            'block_executions': 'mem_internal runs the frozen block once more per internal transition; explicit '
                                'operations run no frozen block (q14_events)'}


def frozen_compatibility(evidence: Path, runs_frozen: dict, runs_memory: dict) -> dict | None:
    if not runs_frozen:
        return None
    entries = ['assoc4', 'register', 'retain16', 'register_lookup', 'delayed', 'memory_mixed', 'local', 'lookup']
    arms = {'random': table(runs_memory, 'mem_exact', entries),
            'pretrained': table(runs_frozen, 'frozen_pretrained', entries),
            'pretrained_calibrated': table(runs_frozen, 'frozen_calibrated', entries)}
    verdict = None
    if all(arms.values()):
        gain = arms['pretrained_calibrated']['memory_mixed']['mean'] - arms['pretrained']['memory_mixed']['mean']
        verdict = {'calibration_gain_memory_mixed': round(gain, 4),
                   'supported': gain >= 0.05 and arms['random']['memory_mixed']['mean']
                   - arms['pretrained_calibrated']['memory_mixed']['mean'] <= 0.02}
    return {'schema': 'elpis-r14-frozen-compatibility/1', 'arms': arms, 'verdict': verdict,
            'probes': 'readout_expressibility.json', 'historical_weights': 'BLOCKED'}


def temporal(runs: dict) -> tuple:
    if not runs:
        return None, None
    arms = {f'temporal_{a}': table(runs, f'temporal_{a}',
                                   ['contextual', 'contextual_reversed', 'contextual_shared', 'assoc4', 'retain16',
                                    'local'])
            for a in ('present', 'displaced', 'multiscale', 'subspaces', 'history_control')}
    justified = None
    if all(arms.values()):
        best = max(('temporal_displaced', 'temporal_multiscale', 'temporal_subspaces'),
                   key=lambda a: arms[a]['contextual']['mean'])
        margins = [min(b - p, b - h) for b, p, h in zip(arms[best]['contextual']['per_seed'],
                                                        arms['temporal_present']['contextual']['per_seed'],
                                                        arms['temporal_history_control']['contextual']['per_seed'])]
        justified = {'best': best, 'min_margin_per_seed': [round(m, 4) for m in margins],
                     'justified': all(m >= 0.10 for m in margins)}
    addressing = {'schema': 'elpis-r14-temporal-addressing/1', 'arms': arms, 'justification': justified}
    budget = {}
    for label in arms:
        run = runs.get((label, SEEDS[0]))
        if run is not None:
            budget[label] = {'trainable': run['parameters']['trainable'],
                             'memory_parameters': run['parameters']['by_part'].get('memory'),
                             'history_bytes_per_drone': {'temporal_present': 0, 'temporal_displaced': 0,
                                                         'temporal_multiscale': 4 * 512, 'temporal_subspaces': 0,
                                                         'temporal_history_control': 0}[label]}
    return addressing, {'schema': 'elpis-r14-temporal-state-budget/1', 'arms': budget,
                        'note': 'recent bytes (64) are kept by every session; displaced and control arms reuse them'}


def second_hop(evidence: Path) -> dict | None:
    calibration_runs = load(evidence / 'runs' / 'hop2_calibration.json')
    final = study(evidence, 'hop2')
    if calibration_runs is None:
        return None
    two_hop = lambda run: run['evaluation']['families']['chain']['kinds']['lookup2']['accuracy']    # noqa: E731
    chosen = calibration_runs.get('selected')
    out = {'schema': 'elpis-r14-hypothesis-integration/1', 'localization': 'second_hop_localization.json',
           'seed1': {r['config']['label']: round(two_hop(r), 4) for r in calibration_runs['runs']
                     if not r.get('error')}, 'selected': chosen}
    if final:
        xs = values(final, chosen, two_hop)
        ablations = {}
        for intervention in ('harp', 'apra'):
            ablations[intervention] = rounded(values(final, chosen, lambda run: run['evaluation']['ablations']
                                                     [intervention]['chain']['lookup2']))
        out['successor'] = {'two_hop_per_seed': rounded(xs), 'ablations': ablations,
                            'gate_two_hop_0.70_every_seed': status(every(xs, 0.70))}
    return out


def control_contracts(evidence: Path) -> dict:
    """The operation contract as implemented (constants read from the code), with the authority policies."""
    sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')]
    import dataclasses

    from elpis_unified.relational import memory, memory_session
    fields = {f.name: str(f.type) for f in dataclasses.fields(memory.MemoryOp)}
    authority = load(evidence / 'memory_authority_comparison.json')
    after = None
    if authority:
        after = {p: {d: round(sum(authority['seeds'][str(s)]['explicit_after_delay'][p][d]['recall_accuracy']
                                  for s in SEEDS) / len(SEEDS), 4)
                     for d in authority['seeds'][str(SEEDS[0])]['explicit_after_delay'][p]}
                 for p in authority['seeds'][str(SEEDS[0])]['explicit_after_delay']}
    return {'schema': 'elpis-r14-ersa-control-contracts/1',
            'operator': "S' = retain*S - retain*erase*(S k)k^T + write*v k^T; read o = S' q (ERSA delta_step)",
            'kinds': list(memory.KINDS), 'fields': fields,
            'revisions': [f.name for f in dataclasses.fields(memory.MemoryRevisions)],
            'validation': {'key_norm_tolerance': memory.NORM_TOLERANCE, 'value_norm_maximum': memory.VALUE_NORM_MAX,
                           'coefficient_range': [0, 1], 'exact_keys': 'one-hot per participating head',
                           'budget_per_position': memory_session.OPERATION_BUDGET},
            'orientation_revision': {'proposers': list(memory_session.PROPOSERS),
                                     'cap_of_orientation_rms': memory_session.ORIENTATION_CAP},
            'atomicity': 'a refused or failed operation leaves the state bit-identical; reads return the input tensor',
            'policies': {p: d for p, d in (('augment', 'byte step unchanged'), ('override', 'learned protect gate'),
                                           ('partition', 'byte columns 3..13, explicit 14..31'))},
            'recall_after_byte_steps': after}


def operator_qualification(evidence: Path) -> dict | None:
    receipt = load(evidence / 'q14_memory_contracts.json')
    if receipt is None:
        return None
    return {'schema': 'elpis-r14-memory-operator-qualification/1', 'result': receipt['result'],
            'checks': f"{receipt['checks_passed']}/{receipt['checks_total']}",
            'environment': receipt['environment'], 'git': receipt['git'],
            'cases': [{'ok': c['ok'], 'check': c['check']} for c in receipt['checks']],
            'metrics': receipt['metrics']}


def interference(evidence: Path, runs: dict) -> dict | None:
    capacity = load(evidence / 'memory_capacity.json')
    if capacity is None:
        return None
    out = {'schema': 'elpis-r14-memory-interference/1',
           'stored_associations': {s: {k: {load: v['recall_accuracy'] for load, v in r.items()}
                                       for k, r in capacity['seeds'][s]['capacity'].items()}
                                   for s in capacity['seeds']},
           'byte_updates': 'memory_authority_comparison.json (recall after t frozen byte steps per policy)',
           'harp_retrieval_and_apra': {s: capacity['seeds'][s]['interference'] for s in capacity['seeds']}}
    if runs:
        out['learned_unnecessary_operations'] = {
            arm: {e: values(runs, arm, lambda run, e=e: run['evaluation']['held_out'][e]['operations'])
                  for e in ('local', 'lookup', 'memory_mixed')} for arm in ('mem_exact', 'mem_dense')
            if values(runs, arm, held('local')) is not None}
    return out


def refined_feedback(evidence: Path) -> dict | None:
    events = load(evidence / 'q14_events.json')
    if events is None:
        return None
    cases = [c for c in events['checks'] if any(w in c['check'] for w in
                                                 ('revision', 'proposal', 'APRA', 'contradict', 'propos'))]
    return {'schema': 'elpis-r14-refined-feedback-qualification/1', 'result': events['result'],
            'cases': [{'ok': c['ok'], 'check': c['check']} for c in cases], 'metrics': events['metrics'].get('feedback'),
            'learned': 'no learned revision relationship was trained; the typed, validated path is qualified '
                       'mechanically'}


def retrieval(evidence: Path) -> tuple:
    runs = study(evidence, 'selection')
    if not runs:
        return None, None, None
    arms = ('selection_autonomous', 'selection_supervised', 'selection_curriculum')
    selection, generalization, ordered = {}, {}, {}
    for arm in arms:
        if any((arm, s) not in runs for s in SEEDS):
            continue
        ops = [runs[(arm, s)]['evaluation']['operands'] for s in SEEDS]
        selection[arm] = {v: [o[v].get('source_profile') for o in ops] for v in
                          ('unseen', 'anagrams', 'two_hop', 'never_trained_bytes')}
        generalization[arm] = {v: {reader: {'accuracy': rounded([o[v][reader]['accuracy'] for o in ops]),
                                            'kinds': [o[v][reader]['kinds'] for o in ops],
                                            'first_page_top1': rounded([o[v][reader]['first_page_top1'] for o in ops])}
                                   for reader in ('ranked', 'verified')} for v in ops[0]}
        ordered[arm] = {v: {reader: {'accuracy': rounded([o[v][reader]['accuracy'] for o in ops]),
                                     'first_page_top1': rounded([o[v][reader]['first_page_top1'] for o in ops])}
                            for reader in ('ranked', 'verified')} for v in ('anagrams',)}
    return ({'schema': 'elpis-r14-operand-selection/1', 'profiles': selection},
            {'schema': 'elpis-r14-retrieval-generalization/1', 'arms': generalization},
            {'schema': 'elpis-r14-ordered-identity-qualification/1', 'arms': ordered,
             'mechanism': 'exact key bytes among the top eight ranked pages (opt-in), ties in candidate order',
             'conservation': 'HARP page encoding unchanged'})


def reference_reproduction(evidence: Path) -> dict | None:
    """Fresh R13 reference runs (unchanged R13 code) against R13's recorded values."""
    fresh = evidence / 'runs'
    out = {'schema': 'elpis-r14-reference-reproduction/1', 'code': 'e7d439d (R13 as delivered), fresh execution',
           'studies': {}}
    found = False
    for name in ('economy_selected', 'stimulation', 'credit', 'retrieval', 'composition'):
        new = load(fresh / f'reference_{name}.json')
        old = load(ROOT / 'evidence' / 'R13' / 'runs' / f'{name}.json')
        if new is None or old is None:
            continue
        found = True
        recorded = {r['config']['name']: r for r in old['runs']}
        rows = {}
        for run in new['runs']:
            key = run['config']['name']
            if run.get('error') or key not in recorded:
                rows[key] = {'error': run.get('error', 'no recorded run')[-300:]}
                continue
            a = run.get('held_out_pooled') or {}
            b = recorded[key].get('held_out_pooled') or {}
            diffs = {k: round(a[k]['accuracy'] - b[k]['accuracy'], 4) for k in a if k in b}
            rows[key] = {'fresh': {k: round(v['accuracy'], 4) for k, v in a.items()},
                         'max_abs_difference': max((abs(d) for d in diffs.values()), default=None)}
        out['studies'][name] = rows
    return out if found else None


def qualification(evidence: Path, sections: list) -> dict:
    counts: dict = {}
    for section in sections:
        for g in section['gates']:
            counts[g['status']] = counts.get(g['status'], 0) + 1
    return {'schema': 'elpis-r14-qualification-matrix/1', 'sections': sections, 'counts': counts}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--evidence', default=str(ROOT / 'evidence' / 'R14'))
    args = parser.parse_args(argv)
    evidence = Path(args.evidence)
    memory, credit = study(evidence, 'memory'), study(evidence, 'credit')
    frozen, temporal_runs = study(evidence, 'frozen'), study(evidence, 'temporal')
    every_run = {**memory, **credit, **frozen, **temporal_runs, **study(evidence, 'calibration'),
                 **study(evidence, 'integrated'), **study(evidence, 'hop2'), **study(evidence, 'stimulation'),
                 **study(evidence, 'selection')}
    capacity = load(evidence / 'memory_capacity.json')
    semantics, evolution = internal_events(evidence, memory)
    addressing, budget = temporal(temporal_runs)
    selection, generalization, ordered = retrieval(evidence)
    files = {'learned_memory_control.json': learned_memory_control(evidence, memory),
             'memory_temporal_credit.json': temporal_credit(credit, memory),
             'PARAMETER_OWNERSHIP.json': parameter_ownership(memory, capacity),
             'INTERNAL_EVENT_SEMANTICS.json': semantics, 'independent_memory_evolution.json': evolution,
             'learned_internal_evolution.json': learned_internal(memory),
             'frozen_compatibility.json': frozen_compatibility(evidence, frozen, memory),
             'temporal_addressing.json': addressing, 'temporal_state_budget.json': budget,
             'hypothesis_integration.json': second_hop(evidence),
             'reference_reproduction.json': reference_reproduction(evidence),
             'ERSA_CONTROL_CONTRACTS.json': control_contracts(evidence),
             'memory_operator_qualification.json': operator_qualification(evidence),
             'memory_interference.json': interference(evidence, memory),
             'refined_feedback_qualification.json': refined_feedback(evidence),
             'operand_selection.json': selection, 'retrieval_generalization.json': generalization,
             'ordered_identity_qualification.json': ordered}
    sections = [{'name': 'mechanical', 'gates': mechanical_gates(evidence, every_run)}]
    if memory:
        sections.append({'name': 'learned memory', 'gates': files['learned_memory_control.json']['gates']})
    files['qualification_matrix.json'] = qualification(evidence, sections)
    for name, content in files.items():
        if content is not None:
            (evidence / name).write_text(json.dumps(content, indent=1) + '\n')
            print('wrote', name)
    print(json.dumps(files['qualification_matrix.json']['counts']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
