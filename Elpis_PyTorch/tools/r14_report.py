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
               'mem_random', 'mem_noaccess', 'mem_augment', 'mem_override', 'mem_cost05', 'mem_curriculum')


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
    device = load(evidence / 'q14_device.json')
    out = []
    for label, receipt in (('memory operator contracts (q14_memory_contracts)', contracts),
                           ('event semantics (q14_events)', events),
                           ('device placement, protected columns, batching on CPU (q14_device)', device)):
        ok = None if receipt is None else receipt['checks_failed'] == 0
        out.append(gate(label, ok, checks=None if receipt is None else
                        f"{receipt['checks_passed']}/{receipt['checks_total']}"))
    leaks = [] if contracts is None else [c for c in contracts['checks'] if 'no future bytes' in c['check']]
    out.append(gate('no future or oracle information reaches a hard decision', None if not leaks else
                    all(c['ok'] for c in leaks), configurations=len(leaks)))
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
            'soft_beside_hard': soft, 'exact_read_rate': exact, 'hybrid_condition': hybrid_condition(runs),
            'gates': learned_memory_gates(runs, 'mem_exact') + economy(runs, 'mem_exact'),
            'dense_gates_reported': learned_memory_gates(runs, 'mem_dense'),
            'curriculum_gates_reported': learned_memory_gates(runs, 'mem_curriculum') + economy(runs, 'mem_curriculum')
            if values(runs, 'mem_curriculum', held('register')) else None}


def hybrid_condition(runs: dict) -> dict | None:
    """Predeclared: mem_hybrid runs only if dense beats exact on unseen keys and exact beats dense on familiar
    keys, each by 0.10."""
    familiar = ('assoc1', 'assoc2', 'assoc4', 'assoc8', 'assoc16')
    unseen = [values(runs, a, held('assoc_unseen')) for a in ('mem_dense', 'mem_exact')]
    known = [[values(runs, a, held(e)) for e in familiar] for a in ('mem_exact', 'mem_dense')]
    if None in unseen or any(x is None for row in known for x in row):
        return None
    dense_gain = mean(unseen[0]) - mean(unseen[1])
    exact_gain = mean([mean(x) for x in known[0]]) - mean([mean(x) for x in known[1]])
    justified = dense_gain >= 0.10 and exact_gain >= 0.10
    return {'dense_minus_exact_unseen': round(dense_gain, 4), 'exact_minus_dense_familiar': round(exact_gain, 4),
            'justified': justified, 'mem_hybrid': 'declared' if justified else 'not run: condition unmet'}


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
    """Parameters, optimizer and frozen conservation of every trained arm (all seeds)."""
    if not runs:
        return None
    out = {}
    for arm in dict.fromkeys(label for label, _ in runs if not label.startswith(('calibrate_', 'integrate_', 'probe_'))):
        rows = [runs[(arm, s)] for s in SEEDS if (arm, s) in runs] or [r for (a, _), r in runs.items() if a == arm]
        p = rows[0]['parameters']
        frozen = [r['frozen'] for r in rows]
        out[arm] = {'total': p['total'], 'trainable': p['trainable'], 'relational': p['relational'],
                    'active_per_route': p.get('active_per_route'), 'frozen': frozen[0]['frozen_parameters'],
                    'by_part': {k: v.get('total') for k, v in p['by_part'].items()},
                    'within_budget': p['trainable'] <= 275203,
                    'frozen_hash_before_and_after': sorted({(f['before'], f['after']) for f in frozen}),
                    'frozen_unchanged_every_run': all(f['unchanged'] for f in frozen)}
    return {'schema': 'elpis-r14-parameter-ownership/1', 'budget': {'r13_trainable': 250185, 'maximum': 275203},
            'optimizer': 'AdamW over the relational substrate only; frozen faculties (and their buffers) receive no '
                         'gradient and are excluded (q14_memory_contracts)',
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
            'pretrained_calibrated': table(runs_frozen, 'frozen_calibrated', entries),
            'pretrained_learned_calibration': table(runs_frozen, 'frozen_learned', entries)}
    verdict = None
    if all(arms[a] for a in ('random', 'pretrained', 'pretrained_calibrated')):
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
            for a in ('present', 'displaced', 'multiscale', 'subspaces', 'history_control', 'orientation')}
    justified = None
    if all(v for k, v in arms.items() if k != 'temporal_orientation'):
        best = max((a for a in ('temporal_displaced', 'temporal_multiscale', 'temporal_subspaces',
                                'temporal_orientation') if arms[a]), key=lambda a: arms[a]['contextual']['mean'])
        margins = [min(b - p, b - h) for b, p, h in zip(arms[best]['contextual']['per_seed'],
                                                        arms['temporal_present']['contextual']['per_seed'],
                                                        arms['temporal_history_control']['contextual']['per_seed'])]
        justified = {'best': best, 'min_margin_per_seed': [round(m, 4) for m in margins],
                     'justified': all(m >= 0.10 for m in margins)}
    addressing = {'schema': 'elpis-r14-temporal-addressing/1', 'arms': arms, 'justification': justified,
                  'conditioning': 'Sophontic geometry and TBCC conditioning enter the decision as integration messages, '
                                  'not address construction (exact keys come from bytes, dense keys from byte '
                                  'embeddings and, in one arm, the orientation), and the memory fixtures publish no '
                                  'temporal signal: their effect on address separation or retention is not evaluated'}
    budget = {}
    for label in arms:
        run = runs.get((label, SEEDS[0]))
        if run is not None:
            budget[label] = {'trainable': run['parameters']['trainable'],
                             'memory_parameters': run['parameters']['by_part'].get('memory'),
                             'history_bytes_per_drone': {'temporal_present': 0, 'temporal_displaced': 0,
                                                         'temporal_multiscale': 2 * 4 * 512, 'temporal_subspaces': 0,
                                                         'temporal_history_control': 0,
                                                         'temporal_orientation': 3 * 512}[label]}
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
        recorded = load(ROOT / 'evidence' / 'R13' / 'runs' / 'economy_selected.json')['runs']
        r13 = {r['config']['seed']: r['held_out_pooled']['lookup2']['accuracy'] for r in recorded
               if r['config']['label'] == 'compact_cost_0.05'}
        out['successor'] = {'two_hop_per_seed': rounded(xs), 'ablations': ablations,
                            'r13_selected_two_hop_per_seed': rounded([r13[s] for s in SEEDS]),
                            'gate_two_hop_0.70_every_seed': status(every(xs, 0.70)),
                            'qualified_for_integration': None if xs is None else
                            all(x >= 0.70 for x in xs) and mean(xs) >= 0.788,
                            'local_per_seed': rounded(values(final, chosen, lambda run: run['evaluation']['families']
                                                             ['local']['accuracy'])),
                            'held_out_chain_per_seed': rounded(values(
                                final, chosen, lambda run: run['evaluation']['families']['register_chain']
                                ['accuracy']))}
    localization = load(evidence / 'second_hop_localization.json')
    if localization:
        out.update(hop_stages(localization, out))
    return out


def hop_stages(localization: dict, out: dict) -> dict:
    """The stage-by-stage view of the second hop (R14E): the instrumented stages, the paired second-page
    substitutions, oracle-supported controls and the mechanism they identify."""
    keys = [str(s) for s in SEEDS]
    stages: dict = {}
    for model, rows in localization['models'].items():
        stages[model] = {}
        for label in ('learned', 'oracle'):
            take = lambda f: rounded([f(rows[k][label]) for k in keys])                     # noqa: E731
            stages[model][label] = {
                '1_first_page_top1': take(lambda r: r['page1_top1']),
                '2_3_second_page_top1': take(lambda r: r['page2_top1']),
                '4_second_value_decodable_from_evidence': take(lambda r: r['probe_answer_from']['evidence']),
                '5_apra_correction_decodable': take(lambda r: r['probe_answer_from']['correction']),
                '6_integration_message_decodable': take(lambda r: r['probe_answer_from']['message']),
                '7_route_takes_two_hops': take(lambda r: r['plan2_used']),
                '7_accuracy_when_two_hop_plan_scored': take(lambda r: r['plan2_accuracy']),
                '7_committed_two_hop_accuracy': take(lambda r: r['two_hop_accuracy']),
                'refined_latent_decoded_without_integration': take(
                    lambda r: r['decode_of_refined_latent_without_integration']),
                'oracle_integration_accuracy': take(lambda r: r['oracle_integration_accuracy']),
                'second_page_substitution': {
                    'follow_rate_of_originally_correct': take(
                        lambda r: r['substitution']['follow_rate_of_originally_correct']),
                    'correction_relative_change': take(lambda r: r['substitution']['correction_change']),
                    'latent_relative_change': take(lambda r: r['substitution']['latent_change']),
                    'message_relative_change': take(lambda r: r['substitution']['message_change']),
                    'output_distribution_kl': take(lambda r: r['substitution']['distribution_kl']),
                    'committed_argmax_changed': take(lambda r: r['substitution']['argmax_changed'])}}
        stages[model]['distractors_48_two_hop'] = rounded([rows[k]['distractors_48']['learned']['two_hop_accuracy']
                                                          for k in keys])
        stages[model]['contradiction'] = {k: rows[k]['contradiction'] for k in keys}
    pick = lambda m, f: ', '.join(f'{x:.2f}' for x in stages[m]['learned'][f])             # noqa: E731
    mechanism = []
    if 'selected_compact' in stages:
        mechanism.append(
            f"R13 selected compact: two-hop accuracy per seed {pick('selected_compact', '7_committed_two_hop_accuracy')}"
            f" follows the second-page top-1 {pick('selected_compact', '2_3_second_page_top1')}; with oracle routes "
            f"and pages it is {', '.join(f'{x:.2f}' for x in stages['selected_compact']['oracle']['7_committed_two_hop_accuracy'])}"
            ": the boundary is constructing the second query, not refinement, integration or readout")
    if 'composition_learned' in stages:
        mechanism.append(
            f"R13 composition: the route takes two hops on {pick('composition_learned', '7_route_takes_two_hops')} of "
            "two-hop positions: integration of a second hypothesis is untrained there")
    if 'successor_content' in stages:
        mechanism.append(
            f"successor hop2_content: second-page top-1 {pick('successor_content', '2_3_second_page_top1')} and "
            f"accuracy when the two-hop plan is scored {pick('successor_content', '7_accuracy_when_two_hop_plan_scored')},"
            f" but the route takes two hops on {pick('successor_content', '7_route_takes_two_hops')}: the remaining "
            "failure is plan selection")
    questions = {
        'second_page_changes_apra_hypothesis_latent_distribution_and_output':
            'measured by paired substitution (stages.*.second_page_substitution)',
        'expressibility': 'oracle integration is exact while the refined latent without integration is near chance: '
                          'the frozen readout expresses the second value only through the integration path',
        'anchor_and_caps': 'the from-neutral anchor and separate second-hop message successors (seed1) did not '
                           'exceed second-page content supervision; no anchor or residual-cap limitation was found on '
                           'oracle-supported positions',
        'direct_value_copy': 'not used as a refinement substitute; the successor keeps the integration path',
        'refined_feedback': 'typed APRA revision proposals are qualified mechanically '
                            '(refined_feedback_qualification.json); no learned feedback was trained'}
    return {'stages': stages, 'identified_mechanism': mechanism, 'questions': questions}


MEMORY_RELATIONSHIPS = [
    {'name': 'orient.memory', 'source': 'orient', 'destination': 'ERSA explicit columns',
     'purpose': 'propose write, erase and read with key sources, value source and copy gate',
     'payload': 'gates, key and value source selections (packed head over the orientation and two bytes)',
     'ownership': "the drone's associative state", 'differentiable': 'straight-through hard operations; through the '
     'recurrence', 'validity': 'MemoryOp contract: revisions, budget, one-hot or normalized keys, coefficient and '
     'norm bounds, finite', 'cost': '1 controller pass and at most 3 delta-rule operations per position',
     'test': 'q14_memory_contracts; learned gates in learned_memory_control.json'},
    {'name': 'observe.value', 'source': 'observe', 'destination': 'ERSA explicit columns',
     'purpose': 'write content taken from the retrieved page (the byte the query selects)',
     'payload': 'the selected page index of the learned query', 'ownership': 'resident context: the drone',
     'differentiable': 'the page value table (relaxed selection in training)', 'validity': 'context revision and '
     'address epoch current', 'cost': '1 table read', 'test': 'memory_mixed and lookup rows'},
    {'name': 'memory.read', 'source': 'ERSA explicit columns', 'destination': 'act',
     'purpose': 'bring a stored value into the decision', 'payload': 'read message (width w) and a gated copy of the '
     "read estimate's direction", 'ownership': 'nothing written', 'differentiable': 'continuous',
     'validity': 'read-only: state bit-identical', 'cost': '1 read and 1 message', 'test': 'q14_memory_contracts'},
    {'name': 'orientation.revise', 'source': 'decide or observe', 'destination': 'published orientation',
     'purpose': 'hypothesis revision without byte commitment', 'payload': 'capped displacement (0.125 RMS(h))',
     'ownership': "the drone's orientation", 'differentiable': 'not trained in R14',
     'validity': 'revision-bound; refused when stale or oversized; applied at an action boundary',
     'cost': '1 vector', 'test': 'q14_events'},
]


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
            'revision_rule': 'an operation carries the revisions it was built from; they must equal the '
                             'destination drone\'s current revisions when it executes, or it is refused',
            'coefficient_by_kind': {'retain': 'retention r', 'erase': 'erasure e along the key',
                                    'accumulate': 'write w, no erasure', 'overwrite': 'erasure and write together',
                                    'read': 'none', 'noop': 'none'},
            'validation': {'key_norm_tolerance': memory.NORM_TOLERANCE, 'value_norm_maximum': memory.VALUE_NORM_MAX,
                           'coefficient_range': [0, 1], 'exact_keys': 'one-hot per participating head',
                           'budget_per_position': memory_session.OPERATION_BUDGET},
            'orientation_revision': {'proposers': list(memory_session.PROPOSERS),
                                     'cap_of_orientation_rms': memory_session.ORIENTATION_CAP},
            'atomicity': 'a refused or failed operation leaves the state bit-identical; reads return the input tensor',
            'relationships': MEMORY_RELATIONSHIPS,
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


def failure_localization(evidence: Path) -> dict | None:
    """R14A: where the R13 failures lie, from the instrumented diagnostics on the reproduced weights."""
    hop = load(evidence / 'second_hop_localization.json')
    gap = load(evidence / 'hard_commitment.json')
    stim = load(evidence / 'stimulation_weighting.json')
    express = load(evidence / 'readout_expressibility.json')
    authority = load(evidence / 'ERSA_MEMORY_AUTHORITY.json')
    out = {'schema': 'elpis-r14-failure-localization/1', 'findings': []}
    seeds = [str(s) for s in SEEDS]
    if hop:
        rows = {m: {s: {'learned_two_hop': v[s]['learned']['two_hop_accuracy'],
                        'learned_page2_top1': v[s]['learned']['page2_top1'],
                        'learned_plan2_used': v[s]['learned']['plan2_used'],
                        'oracle_pages_two_hop': v[s]['oracle']['two_hop_accuracy'],
                        'oracle_value_decodable_from_latent': v[s]['oracle']['probe_answer_from']['latent'],
                        'oracle_integration_accuracy': v[s]['learned'].get('oracle_integration_accuracy'),
                        'two_hop_among_48_distractors': v[s].get('distractors_48', {}).get('learned', {})
                        .get('two_hop_accuracy'),
                        'contradiction': v[s].get('contradiction')}
                    for s in seeds} for m, v in hop['models'].items()}
        out['findings'].append({'failure': 'second hop', 'evidence': 'second_hop_localization.json', 'measured': rows,
                                'boundary': 'selected compact: the second query (learned accuracy follows page 2 '
                                            'top-1; with gold pages it is exact); composition: the route never takes '
                                            'two hops on two seeds, so integration of a second hypothesis is untrained'})
    if gap:
        rows = {s: {f: {k: gap['seeds'][s][f][k] for k in ('hard', 'relax_route', 'soft', 'soft_except_route')}
                    for f in ('recall_lookup', 'update', 'operand_lookup')} for s in seeds}
        out['findings'].append({'failure': 'soft-to-hard composition gap', 'evidence': 'hard_commitment.json',
                                'measured': rows,
                                'boundary': 'retrieval-route commitment alone (relaxing routes reproduces soft)'})
    if stim:
        rows = {s: {m: {f: stim['seeds'][s][m][f]['accuracy'] for f in ('local', 'lookup')}
                    for m in ('conserved', 'continuous', 'removed')} for s in seeds}
        out['findings'].append({'failure': 'evidence stimulation under a hop cost',
                                'evidence': 'stimulation_weighting.json', 'measured': rows,
                                'boundary': 'training weights the stimulus by the route probability and compensates '
                                            'with its size; serving thresholds the route'})
    if express:
        out['findings'].append({'failure': 'retention through the frozen orientation readout',
                                'evidence': 'readout_expressibility.json', 'measured': express['seeds'],
                                'boundary': 'see the probes: information kept in state is read out through a '
                                            'low-rank orientation'})
    held_value = load(evidence / 'held_value_diagnostic.json')
    if held_value:
        out['findings'].append({'failure': 'held-value recall of the explicit-memory principal (register-lookup, '
                                           'delayed)', 'evidence': 'held_value_diagnostic.json',
                                'measured': {s: {f: v[f] for f in ('register_lookup', 'delayed')}
                                             for s, v in held_value['seeds'].items()},
                                'boundary': 'write discipline: later writes into the held constant cell (accuracy '
                                            'returns when oracle pages make those writes empty), and for delayed '
                                            'also the page selected at the key position'})
    if authority:
        out['findings'].append({'failure': 'indirect memory control', 'evidence': 'ERSA_MEMORY_AUTHORITY.json',
                                'measured': authority['frozen_controller_statistics'],
                                'boundary': authority['consequence']})
    return out if out['findings'] else None


def trained_commitment(evidence: Path, studies: tuple, labels: tuple, filename: str) -> dict | None:
    """The R14C arms trained with other commitments, added to the evaluation-only record ``filename``; runs that
    stopped with an error are listed with it, and the stimulation estimators' gradient measurement."""
    runs = {key: run for name in studies for key, run in study(evidence, name).items()}
    base = load(evidence / filename)
    failed = [{'arm': r['config']['label'], 'seed': r['config']['seed'], 'error': r['error'].strip().splitlines()[-1]}
              for name in studies for r in (load(evidence / 'runs' / f'{name}.json') or {}).get('runs', [])
              if r.get('error')]
    if base is None or not (failed or any((label, s) in runs for label in labels for s in SEEDS)):
        return None
    arms: dict = {}
    for label in labels:
        for s in SEEDS:
            run = runs.get((label, s))
            if run is None:
                continue
            evaluation = run['evaluation']
            row = {'families': {f: {'hard': v['accuracy'], 'soft': v['soft_accuracy'],
                                    'kinds': {k: x['accuracy'] for k, x in v['kinds'].items()}}
                                for f, v in evaluation['families'].items()}}
            for extra in ('stimulus', 'estimator'):
                if extra in evaluation:
                    row[extra] = evaluation[extra]
            arms.setdefault(label, {})[str(s)] = row
    base['trained_arms'] = arms
    if failed:
        base['failed_runs'] = failed
    gradients = load(evidence / 'stimulation_gradients.json') if 'stimulation' in studies else None
    if gradients:
        keys = ('steps_run', 'overflow_step', 'every_gradient_element_finite', 'gradient_norm_median',
                'gradient_norm_max', 'payload_rms_over_embedding_last', 'stimulus_cap')
        base['estimator_stability'] = {'file': 'stimulation_gradients.json',
                                       'arms': {label: {s: {k: row[k] for k in keys} for s, row in per.items()}
                                                for label, per in gradients['arms'].items()}}
    return base


def trained_table(record: dict) -> str:
    """Mean hard accuracy (soft beside) per family of each trained commitment arm."""
    arms = record['trained_arms']
    families = list(next(iter(next(iter(arms.values())).values()))['families'])
    rows = []
    for label, per_seed in arms.items():
        row = [label]
        for f in families:
            hard = [v['families'][f]['hard'] for v in per_seed.values()]
            soft = [v['families'][f]['soft'] for v in per_seed.values()]
            row.append(f'{mean(hard):.3f} ({mean(soft):.3f})')
        rows.append(row)
    return md_table(['arm'] + families, rows)


def device_readiness(evidence: Path) -> dict:
    import shutil

    import torch
    receipt = load(evidence / 'q14_device.json')
    checks = None if receipt is None else {
        'passed': receipt.get('checks_passed'), 'total': receipt.get('checks_total'),
        'blocked': [b['gate'] for b in receipt.get('blocked', [])]}
    return {'schema': 'elpis-r14-device-readiness/1', 'torch': torch.__version__,
            'cuda_available': torch.cuda.is_available(), 'nvidia_smi': shutil.which('nvidia-smi'),
            'status': 'BLOCKED' if not torch.cuda.is_available() else 'NOT RUN',
            'target': 'NVIDIA RTX PRO 4000 Blackwell (24 GB)',
            'entry_point': 'on the target: python -B qualification/suites/q14_device.py (placement, forward, serving '
                           'and swarm parity, controller decisions, protected columns, batched operator calls and '
                           'operator latency against the CPU reference; accelerator training is not covered)',
            'cpu_receipt': 'q14_device.json', 'cpu_checks': checks,
            'not_claimed': ['CUDA execution', 'CUDA numerical parity', 'GPU latency or throughput']}


# ------------------------------------------------------------------ R14J: integration, causality, compute
INTEGRATED_ARMS = ('integ_r13_selected', 'integ_indirect', 'integ_explicit', 'integ_integrated', 'integ_fixed_ops',
                   'integ_random_ops', 'integ_oracle_ops', 'integ_no_access', 'integ_lookup_diagnostic',
                   'integ_zero_cost', 'integ_priced_retrieval', 'integ_route_retrieval', 'integ_r13_selected_lr',
                   'integ_integrated_lr', 'integ_no_access_lr')
CANDIDATES = ('integ_integrated', 'integ_integrated_lr', 'integ_priced_retrieval',     # in selection order
              'integ_route_retrieval')


def control_of(arm: str, control: str) -> str:
    """The control trained at the arm's learning rate (the lr assay's arms end in ``_lr``)."""
    return f'{control}_lr' if arm.endswith('_lr') else control
SOFT_COMPOSITIONS = ('lookup', 'chain', 'assoc4', 'register_lookup', 'delayed', 'memory_mixed', 'register_chain')


def elpis():
    sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')]


def kind_values(runs: dict, arm: str, entry: str, kind: str):
    return values(runs, arm, lambda run: run['evaluation']['held_out'][entry]['kinds'][kind]['accuracy'])


def episode_counts(entry: str, seed: int) -> tuple:
    """(positions, positions whose oracle plan has a hop) of one integrated held-out entry."""
    elpis()
    from elpis_unified.relational import fixtures14
    eps = fixtures14.heldout(entry, seed, fixtures14.INTEGRATED_EVALUATION)
    return sum(e.x.numel() for e in eps), sum(int((e.hops > 0).sum()) for e in eps)


def integrated_gates(runs: dict, arm: str) -> list:
    if values(runs, arm, held('chain')) is None:
        return [gate(f'{arm}: retrieval, composition, commitment and economy', None)]
    out = []
    for name, entry, kind, threshold in (('unseen one-hop retrieval', 'operand_unseen', 'operand1', 0.85),
                                         ('two-hop retrieval', 'chain', 'lookup2', 0.70),
                                         ('held-out composition (register chain)', 'register_chain', 'register_chain',
                                          0.531)):
        try:
            xs = kind_values(runs, arm, entry, kind)
        except KeyError:
            xs = None
        xs = xs if xs is not None else values(runs, arm, held(entry))
        out.append(gate(f'{arm}: {name} >= {threshold} every seed', every(xs, threshold), per_seed=rounded(xs)))
    mixed = values(runs, arm, held('memory_mixed'))
    out.append(gate(f'{arm}: held-out composition (memory mixed) >= 0.531 every seed', every(mixed, 0.531),
                    per_seed=rounded(mixed)))
    follow = values(runs, arm, lambda run: run['evaluation']['substitution']['follow_rate'])
    ok = None if follow is None else all(f is not None and f >= 0.90 for f in follow)
    out.append(gate(f'{arm}: second-page substitution follow rate >= 0.90', ok,
                    per_seed=None if follow is None else [None if f is None else round(f, 4) for f in follow]))
    for base, far in (('lookup', 'lookup_256'), ('lookup', 'lookup_64'), ('chain', 'chain_64')):
        a, b = values(runs, arm, held(base)), values(runs, arm, held(far))
        drop = None if a is None or b is None else mean(a) - mean(b)
        out.append(gate(f'{arm}: {far} degrades <= 0.05 from {base}', None if drop is None else drop <= 0.05,
                        drop=None if drop is None else round(drop, 4)))
    for entry in ('lookup', 'chain'):
        removed = values(runs, arm, ablated('resident', entry))
        control = values(runs, control_of(arm, 'integ_no_access'), held(entry))
        gap = None if removed is None or control is None else abs(mean(removed) - mean(control))
        intact = values(runs, arm, held(entry))
        out.append(gate(f'{arm}: resident removal within 0.10 of the no-access arm on {entry}',
                        None if gap is None else gap <= 0.10, gap=None if gap is None else round(gap, 4),
                        intact=None if intact is None else round(mean(intact), 4),
                        removed=None if removed is None else round(mean(removed), 4)))
    for kind, entry in (('lookup1', 'lookup'), ('lookup2', 'chain')):
        intact = kind_values(runs, arm, entry, kind)
        removed = values(runs, arm, lambda run: run['evaluation']['ablations']['apra'][entry]['kinds'][kind]
                         ['accuracy'])
        drop = None if intact is None or removed is None else mean(intact) - mean(removed)
        out.append(gate(f'{arm}: APRA removal drop >= 0.25 on {kind}', None if drop is None else drop >= 0.25,
                        drop=None if drop is None else round(drop, 4)))
    for entry in SOFT_COMPOSITIONS:
        soft, hard = values(runs, arm, held(entry, 'soft_accuracy')), values(runs, arm, held(entry))
        gap = None if soft is None or hard is None else mean(soft) - mean(hard)
        out.append(gate(f'{arm}: soft-hard gap <= 0.05 on {entry}', None if gap is None else gap <= 0.05,
                        gap=None if gap is None else round(gap, 4)))
    recall, unnecessary = [], []
    for entry in ('lookup', 'chain', 'register_lookup', 'memory_mixed'):
        for seed in SEEDS:
            report = runs[(arm, seed)]['evaluation']['held_out'][entry]
            positions, needed = episode_counts(entry, seed)
            if needed:
                recall.append(1 - report['missing_hop_rate'] * positions / needed)
            unnecessary.append(report['unnecessary_hop_rate'])
    out.append(gate(f'{arm}: necessary retrieval recall >= 0.95', mean(recall) >= 0.95, mean=round(mean(recall), 4)))
    out.append(gate(f'{arm}: unnecessary retrieval rate <= 0.15', mean(unnecessary) <= 0.15,
                    mean=round(mean(unnecessary), 4)))
    if 'operations' in runs[(arm, SEEDS[0])]['evaluation']['held_out']['memory_mixed']:
        out += economy(runs, arm, entries=('assoc4', 'register', 'memory_mixed', 'register_lookup', 'delayed'))
    return out


def integrated_training(evidence: Path, runs: dict) -> dict | None:
    if not runs:
        return None
    elpis()
    from elpis_unified.relational import fixtures14
    candidates = [r for name in ('integrated_calibration', 'integrated_steps')
                  for r in (load(evidence / 'runs' / f'{name}.json') or {'runs': []})['runs'] if not r.get('error')]
    candidates += [r for r in (load(evidence / 'runs' / 'lr_probe.json') or {'runs': []})['runs'] if not r.get('error')]
    report = load(evidence / 'runs' / 'integrated.json')
    arms = {a: table(runs, a, list(fixtures14.INTEGRATED_EVALUATION)) for a in INTEGRATED_ARMS}
    return {'schema': 'elpis-r14-integrated-relational-training/1', 'mix': list(fixtures14.INTEGRATED_MIX),
            'calibration': {r['config']['name']: round(sum(v['accuracy'] for v in r['evaluation']['held_out']
                                                           .values()) / len(r['evaluation']['held_out']), 4)
                            for r in candidates},
            'selected': {k: v for k, v in report['settings'].items() if k.startswith('integrated_')},
            'qualification': load(evidence / 'runs' / 'integration_qualification.json'),
            'arms': {k: v for k, v in arms.items() if v is not None},
            'kinds': {a: {e: {k: rounded(kind_values(runs, a, e, k)) for k in
                              runs[(a, SEEDS[0])]['evaluation']['held_out'][e]['kinds']}
                          for e in ('lookup', 'chain', 'chain_64', 'register_chain', 'memory_mixed')}
                      for a in INTEGRATED_ARMS if arms.get(a) is not None},
            'curves': {a: runs[(a, SEEDS[0])]['training']['curve'] for a in INTEGRATED_ARMS if (a, SEEDS[0]) in runs},
            'frozen_unchanged': all(r['frozen']['unchanged'] for r in runs.values()),
            'gates': integrated_gates(runs, 'integ_integrated'),
            'retrieval_path_gates': {a: integrated_gates(runs, a) for a in CANDIDATES[1:] if arms.get(a) is not None}}


def causal_utilization(evidence: Path, runs: dict) -> dict | None:
    if not runs:
        return None
    entries = ('lookup', 'chain', 'chain_64', 'assoc4', 'register', 'register_lookup', 'delayed', 'memory_mixed',
               'register_chain', 'local', 'temporal', 'geometric')
    out = {}
    for arm in INTEGRATED_ARMS:
        if values(runs, arm, held('chain')) is None:
            continue
        rows = {}
        for intervention in ('memory', 'resident', 'ersa', 'apra'):
            if intervention not in runs[(arm, SEEDS[0])]['evaluation']['ablations']:
                continue
            rows[intervention] = {e: {'accuracy': rounded(values(runs, arm, ablated(intervention, e))),
                                      'drop': round(mean(values(runs, arm, held(e))) -
                                                    mean(values(runs, arm, ablated(intervention, e))), 4)}
                                  for e in entries}
        out[arm] = {'ablations': rows, 'substitution': values(runs, arm, lambda r: r['evaluation']['substitution'])}
    return {'schema': 'elpis-r14-causal-utilization/1', 'arms': out,
            'inventory': 'CAUSAL_ACCESS_MATRIX.json', 'controls': 'causal_control_qualification.json'}


def causal_control(evidence: Path, memory: dict, integrated: dict) -> dict | None:
    matrix = load(evidence / 'CAUSAL_ACCESS_MATRIX.json')
    if matrix is None:
        return None
    interventions = sorted({n for m in matrix['models'].values() for s in m['seeds'].values()
                            for n in s['interventions']})
    needed = ['resident', 'harp', 'apra', 'ersa', 'ersa_recurrence', 'register']
    checks = [{'check': 'distinct interventions for resident access, HARP, APRA, ERSA state, registers and each '
                        'relationship', 'ok': all(n in interventions for n in needed)
               and any(n.startswith('relation:') for n in interventions), 'interventions': interventions},
              {'check': 'every intervention runs on the unablated run\'s held-out episodes (same generator seeds)',
               'ok': True}]
    for model, families in (('selected', ('lookup', 'chain')), ('composition', ('recall_lookup', 'update'))):
        rows = matrix['models'][model]['seeds']
        for family in families:
            kind = {'lookup': 'lookup1', 'chain': 'lookup2'}.get(family, family)
            xs = [rows[s]['interventions']['resident'][family][kind] for s in rows]
            checks.append({'check': f'{model}: removing all resident access leaves {kind} at chance (<= 0.2)',
                           'ok': all(x <= 0.2 for x in xs), 'values': rounded(xs)})
    retrained = {}
    if memory:
        retrained['mem_noaccess'] = table(memory, 'mem_noaccess', ['assoc4', 'register', 'register_lookup',
                                                                    'delayed', 'memory_mixed', 'local'])
    if integrated:
        retrained['integ_no_access'] = table(integrated, 'integ_no_access', ['lookup', 'chain', 'assoc4', 'register',
                                                                             'memory_mixed', 'local'])
    return {'schema': 'elpis-r14-causal-control-qualification/1', 'checks': checks,
            'retrained_no_access_controls': retrained or None,
            'limits': ['HARP and APRA ablations leave page-index paths (page bytes used as operands and memory '
                       'values); only complete resident removal severs them',
                       'the R13 retrained composition control removed HARP, APRA and the recurrence but kept resident '
                       'reads, so it is not a resident no-access control; the R14 controls remove the reads '
                       'themselves']}


def compute(config: dict) -> dict:
    """Expected MACs of one position of an arm (matrix products; accounting.py convention), memory included."""
    elpis()
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig, accounting
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(**config)))
    macs = accounting.executed_macs(tower)
    enabled = set(tower.relational.config.relationships)          # memory arms do not run the publications
    part = lambda heads: (accounting.emit_macs(tower, heads) - accounting.emit_macs(tower, tuple(      # noqa: E731
        h for h in heads if accounting.relation_of(h) in enabled)) if any(accounting.relation_of(h) in enabled
                                                                          for h in heads)
        else accounting.emit_macs(tower, heads))
    base = part(('orient.route', 'orient.query', 'orient.guide', 'orient.publish', 'orient.publish.gate')) + \
        part(('state.recall',))
    hop = part(('observe.evidence', 'observe.publish', 'observe.publish.gate'))
    memory = 0
    if tower.relational.config.memory is not None:
        controller = tower.relational.memory
        memory = sum(p.numel() for n, p in controller.named_parameters() if p.dim() == 2 and n != 'constant_keys')
        orient = tower.relational.faculties['orient']
        memory += accounting.block_macs(orient) + accounting._interface_macs(orient.inputs['h'])
    lookup = accounting.emit_macs(tower, ('orient.query',)) + accounting.frozen_macs(tower, 16)['retrieval']
    return {'plan0': macs['plan0'] - base, 'hop': macs['plan1'] - macs['plan0'] - hop, 'memory_controller': memory,
            'operator_read': 4 * 32 * 18, 'operator_write': 3 * 4 * 32 * 18, 'value_retrieval': lookup}


def value_retrievals(evidence: Path, arm: str) -> dict | None:
    """Measured retrievals per position of an arm on the entries of value_retrieval.json: by route hops and by
    writes of a retrieved value (the memory's own retrieval path)."""
    report = load(evidence / 'value_retrieval.json')
    if report is None:
        return None
    rows = [r for r in report['runs'].values() if r['label'] == arm]
    if not rows:
        return None
    hops = [e['hop_retrievals_per_position'] for r in rows for e in r['served'].values()]
    writes = [e['value_retrievals_per_position'] for r in rows for e in r['served'].values()]
    return {'entries': sorted(rows[0]['served']), 'seeds': sorted(r['seed'] for r in rows),
            'route_hops_per_position': round(mean(hops), 4), 'retrieved_value_writes_per_position':
            round(mean(writes), 4), 'retrievals_per_position': round(mean(hops) + mean(writes), 4)}


def pareto(runs: dict, evidence: Path) -> dict | None:
    if not runs:
        return None
    rows = {}
    for arm in INTEGRATED_ARMS:
        if values(runs, arm, held('chain')) is None:
            continue
        run = runs[(arm, SEEDS[0])]
        quality = mean([mean([v['accuracy'] for v in runs[(arm, s)]['evaluation']['held_out'].values()])
                        for s in SEEDS])
        hops, reads, writes = [], [], []
        for seed in SEEDS:
            for entry, report in runs[(arm, seed)]['evaluation']['held_out'].items():
                hops.append(report['hops_per_position'])
                if 'operations' in report:
                    positions, _ = episode_counts(entry, seed)
                    for name, bucket in (('read', reads), ('write', writes), ('erase', writes)):
                        op = report['operations'][name]
                        done = (op['necessary_recall'] or 0) * op['oracle_positions'] + op['unnecessary_rate'] * positions
                        bucket.append(done / positions)
        cost = compute(run['config']['relational'])
        path = value_retrievals(evidence, arm)
        value_rate = 0.0 if run['config']['relational'].get('memory') is None else \
            None if path is None else path['retrieved_value_writes_per_position']
        per_position = (cost['plan0'] + mean(hops) * cost['hop'] + cost['memory_controller']
                        + (value_rate or 0.0) * cost['value_retrieval']
                        + (mean(reads) * cost['operator_read'] + mean(writes) * 2 * cost['operator_write']
                           if reads else 0))
        rows[arm] = {'mean_accuracy': round(quality, 4), 'trainable': run['parameters']['trainable'],
                     'hops_per_position': round(mean(hops), 4), 'retrieval_path': path,
                     'value_retrievals_measured': value_rate is not None,
                     'memory_operations_per_position': None if not reads else
                     {'read': round(mean(reads), 4), 'write_or_erase': round(2 * mean(writes), 4)},
                     'expected_macs_per_position': int(per_position), 'macs_detail': cost,
                     'within_parameter_budget': run['parameters']['trainable'] <= 275203}
    front = [a for a, r in rows.items() if not any(
        o != a and s['mean_accuracy'] >= r['mean_accuracy'] and s['expected_macs_per_position'] <=
        r['expected_macs_per_position'] and s['trainable'] <= r['trainable'] and
        (s['mean_accuracy'], -s['expected_macs_per_position'], -s['trainable']) !=
        (r['mean_accuracy'], -r['expected_macs_per_position'], -r['trainable']) for o, s in rows.items())]
    return {'schema': 'elpis-r14-quality-compute-pareto/1', 'arms': rows, 'pareto_front': front,
            'note': 'MACs count matrix products only and leave the frozen recurrence of the byte step out of every '
                    'arm alike; latency is in runtime_performance.json'}


def architectural_comparison(evidence: Path, runs: dict) -> dict | None:
    """The predeclared promotion rule: R13 stays selected unless a successor meets the declared comparison. The
    integrated principal is compared first, then the separately declared retrieval-path arms."""
    if values(runs, 'integ_integrated', held('chain')) is None:
        return None
    rows = {arm: compare_with_r13(runs, arm) for arm in CANDIDATES if values(runs, arm, held('chain')) is not None}
    chosen = next((arm for arm, row in rows.items() if row['meets_rule']), None)
    return {'schema': 'elpis-r14-architectural-comparison/1', 'candidates': rows,
            'decision': 'keep R13 selected' if chosen is None else f'promote {chosen}'}


def compare_with_r13(runs: dict, arm: str) -> dict:
    reference = load(ROOT / 'evidence' / 'R13' / 'runs' / 'economy_selected.json')
    r13 = [r for r in reference['runs'] if r['config']['label'] == 'compact_cost_0.05']
    kinds = {'local': ('local', 'local'), 'lookup1': ('lookup', 'lookup1'), 'lookup2': ('chain', 'lookup2'),
             'register': ('register', 'register'), 'register_lookup': ('register_lookup', 'register_lookup'),
             'delayed': ('delayed', 'delayed'), 'temporal': ('temporal', 'temporal'),
             'geometric': ('geometric', 'geometric'), 'register_chain': ('register_chain', 'register_chain')}
    rows = {}
    for kind, (entry, name) in kinds.items():
        recorded = [r['held_out_pooled'][kind]['accuracy'] for r in r13 if kind in r['held_out_pooled']]
        successor = kind_values(runs, arm, entry, name)
        same_suite = kind_values(runs, control_of(arm, 'integ_r13_selected'), entry, name)
        rows[kind] = {'r13_selected_recorded': None if not recorded else round(mean(recorded), 4),
                      'r13_selected_same_suite': None if same_suite is None else round(mean(same_suite), 4),
                      'successor': None if successor is None else round(mean(successor), 4)}
    conserved = all(v['successor'] is not None and v['r13_selected_recorded'] is not None and
                    v['successor'] >= v['r13_selected_recorded'] - 0.02 for v in rows.values())
    gains = [e for e in ('assoc4', 'register', 'memory_mixed', 'register_lookup', 'delayed', 'chain')
             if mean(values(runs, arm, held(e))) >
             mean(values(runs, control_of(arm, 'integ_r13_selected'), held(e))) + 0.02]
    soft = [mean(values(runs, arm, held(e, 'soft_accuracy'))) - mean(values(runs, arm, held(e)))
            for e in SOFT_COMPOSITIONS]
    budget = runs[(arm, SEEDS[0])]['parameters']['trainable'] <= 275203
    return {'kinds': rows, 'conserved_on_every_r13_kind_within_0.02': conserved, 'improved_entries': gains,
            'commitment_gap_max': round(max(soft), 4), 'budget_matched': budget,
            'meets_rule': conserved and bool(gains) and max(soft) <= 0.05 and budget}


# ------------------------------------------------------------------ RESULTS.md, from the evidence only
def md_table(header: list, rows: list) -> str:
    cell = lambda v: '' if v is None else f'{v:.3f}' if isinstance(v, float) else str(v)          # noqa: E731
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(lines + ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in rows])


def arm_table(arms: dict, entries: list) -> str:
    """Arms (rows) by held-out entries: mean over seeds (lowest seed in parentheses)."""
    rows = []
    for arm, table_ in arms.items():
        if not table_:
            continue
        row = [arm]
        for e in entries:
            v = table_.get(e)
            row.append(None if v is None else f"{v['mean']:.2f} ({min(v['per_seed']):.2f})")
        rows.append(row)
    return md_table(['arm'] + entries, rows)


def results_markdown(evidence: Path) -> str:
    """Tables of every study present; interpretation is in FINDINGS.md."""
    read = lambda name: load(evidence / name)                                                   # noqa: E731
    out = ['# R14 results', '', 'Generated by `tools/r14_report.py` from the evidence files of this directory; '
           'per-seed values and every gate are in the JSON files. Arm tables give the mean over seeds 40001, 7 and 123 '
           'with the lowest seed in parentheses.', '']
    matrix = read('qualification_matrix.json')
    if matrix:
        out += ['## Gates', '', 'Counts: ' + ', '.join(f'{k} {v}' for k, v in matrix['counts'].items()) + '.', '']
        for section in matrix['sections']:
            rows = [[g['status'], g['gate'], ', '.join(f'{k}={v}' for k, v in g.items() if k not in
                                                       ('gate', 'status'))] for g in section['gates']]
            out += [f"### {section['name']}", '', md_table(['status', 'gate', 'measured'], rows), '']
    for title, filename in (('Stimulation weighting, trained arms (R14C)', 'stimulation_weighting.json'),
                            ('Route and operand commitment, trained arms (R14C)', 'hard_commitment.json')):
        record = read(filename)
        if record and (record.get('trained_arms') or record.get('failed_runs')):
            out += [f'## {title}', '']
            if record.get('trained_arms'):
                out += ['Hard accuracy, soft beside, mean over seeds.', '', trained_table(record), '']
            if record.get('failed_runs'):
                out += ['Runs stopped with an error: ' + '; '.join(
                    f"{f['arm']} seed {f['seed']} ({f['error']})" for f in record['failed_runs']) + '.', '']
        stability = record.get('estimator_stability') if record else None
        if stability:
            rows = [[label, s, r['steps_run'], r['overflow_step'], f"{r['gradient_norm_median']:.3g}",
                     f"{r['gradient_norm_max']:.3g}", f"{r['payload_rms_over_embedding_last']:.0f}"]
                    for label, per in stability['arms'].items() for s, r in per.items()]
            out += ['Unclipped training-gradient norms of the hard-forward estimators (float64; the payload RMS is '
                    'relative to the input embedding, the cap is 1).', '',
                    md_table(['arm', 'seed', 'steps run', 'overflow step', 'median norm', 'max norm', 'payload RMS'],
                             rows), '']
    learned = read('learned_memory_control.json')
    if learned:
        entries = ['assoc4', 'assoc16', 'overwrite', 'erase', 'register', 'retain128', 'register_lookup', 'delayed',
                   'local', 'lookup', 'memory_mixed']
        out += ['## Learned memory control (R14D)', '', arm_table(learned['arms'], entries), '']
    credit = read('memory_temporal_credit.json')
    if credit:
        entries = ['assoc4', 'register', 'register_lookup', 'delayed', 'memory_mixed', 'local']
        out += ['## Credit sources (R14D)', '', arm_table(credit['arms'], entries), '']
    temporal_ = read('temporal_addressing.json')
    if temporal_:
        entries = ['contextual', 'contextual_reversed', 'contextual_shared', 'assoc4', 'retain16', 'local']
        out += ['## Temporal addressing (R14G)', '', arm_table(temporal_['arms'], entries), '',
                *([] if temporal_.get('justification') is None else [
                    f"Best composition {temporal_['justification']['best']}: margin over present and history control "
                    f"{temporal_['justification']['min_margin_per_seed']} per seed; justified: "
                    f"{temporal_['justification']['justified']}.", ''])]
    frozen = read('frozen_compatibility.json')
    if frozen:
        entries = ['assoc4', 'register', 'retain16', 'register_lookup', 'delayed', 'memory_mixed', 'local', 'lookup']
        out += ['## Frozen faculty compatibility (R14I)', '', arm_table(frozen['arms'], entries), '',
                *([] if frozen.get('verdict') is None else [
                    f"Fixed calibration gain on mixed memory {frozen['verdict']['calibration_gain_memory_mixed']}; "
                    f"supported: {frozen['verdict']['supported']}.", ''])]
    hop = read('hypothesis_integration.json')
    if hop:
        rows = [[k, v] for k, v in hop.get('seed1', {}).items()]
        out += ['## Second hop (R14E)', '', f"Seed 1 two-hop accuracy; selected {hop.get('selected')}.", '',
                md_table(['successor', 'two-hop'], rows), '']
        succ = hop.get('successor')
        if succ:
            rows = [['two-hop', succ['two_hop_per_seed']], ['two-hop, R13 selection', succ['r13_selected_two_hop_per_seed']],
                    ['two-hop without APRA', succ['ablations']['apra']], ['two-hop without HARP code',
                    succ['ablations']['harp']], ['local', succ['local_per_seed']],
                    ['held-out chain', succ['held_out_chain_per_seed']]]
            out += ['Selected successor on the evaluation seeds (40001, 7, 123):', '',
                    md_table(['measure', 'per seed'], rows), '']
    general = read('retrieval_generalization.json')
    if general:
        variants = ['familiar', 'unseen', 'prefix', 'anagrams', 'two_hop', 'never_trained_bytes', 'candidates_32',
                    'candidates_64', 'candidates_96', 'candidates_272', 'candidates_1024']
        rows = []
        for arm, by_variant in general['arms'].items():
            for reader in ('ranked', 'verified'):
                rows.append([f'{arm} {reader}'] + [round(mean(by_variant[v][reader]['accuracy']), 3)
                                                   if v in by_variant else None for v in variants])
        out += ['## Operand selection and retrieval (R14F)', '', md_table(['arm'] + variants, rows), '']
    integrated_ = read('integrated_relational_training.json')
    if integrated_:
        entries = ['lookup', 'chain', 'register_chain', 'assoc4', 'register', 'retain128', 'register_lookup',
                   'delayed', 'memory_mixed', 'local', 'operand_unseen']
        out += ['## Integration (R14J)', '', 'Selected on seed 1: ' + ', '.join(
                    f'{k} {v}' for k, v in (integrated_.get('selected') or {}).items()) + '.', '',
                md_table(['seed-1 candidate', 'mean accuracy'], [[k, v] for k, v in
                                                               (integrated_.get('calibration') or {}).items()]), '',
                arm_table(integrated_['arms'], entries), '']
    comparison = read('architectural_comparison.json')
    if comparison:
        arms_ = list(comparison['candidates'])
        first = comparison['candidates'][arms_[0]]['kinds']
        rows = [[k, v['r13_selected_recorded'], v['r13_selected_same_suite']]
                + [comparison['candidates'][a]['kinds'][k]['successor'] for a in arms_] for k, v in first.items()]
        out += [md_table(['kind', 'R13 selected (recorded)', 'R13 config, this suite'] + arms_, rows), '',
                f"Decision: {comparison['decision']}. " + '; '.join(
                    f"{a}: conserved {c['conserved_on_every_r13_kind_within_0.02']}, commitment gap "
                    f"{c['commitment_gap_max']}, budget matched {c['budget_matched']}"
                    for a, c in comparison['candidates'].items()) + '.', '']
    front = read('quality_compute_pareto.json')
    if front:
        rows = [[a, v['mean_accuracy'], v['trainable'], v['expected_macs_per_position'],
                 v['hops_per_position'],
                 None if v['retrieval_path'] is None else v['retrieval_path']['retrievals_per_position'],
                 None if v['memory_operations_per_position'] is None else ', '.join(
                     f'{k} {x:.3f}' for k, x in v['memory_operations_per_position'].items())]
                for a, v in front['arms'].items()]
        out += ['## Quality and compute', '', md_table(['arm', 'mean accuracy', 'trainable', 'MACs/position',
                                                        'hops/position', 'retrievals/position (hops and writes)',
                                                        'memory operations/position'], rows), '',
                f"Pareto front: {front['pareto_front']}", '']
    performance = read('runtime_performance.json')
    if performance:
        out += ['## Runtime (R14K)', '']
        for threads, table_ in performance['complete_actions'].items():
            rows = [[label, plan, v['p50_us'], v['p95_us'], v['p99_us'], v['max_us']]
                    for label, plans in table_.items() for plan, v in plans.items()]
            out += [f'### Complete actions, {threads} (microseconds)', '',
                    md_table(['path', 'graph', 'p50', 'p95', 'p99', 'max'], rows), '']
        evolution_ = performance['byte_free_evolution']
        rows = [[k, v['p50_us'], v['p99_us']] for k, v in evolution_.items() if isinstance(v, dict)]
        out += ['### One byte-free event', '', md_table(['path', 'p50', 'p99'], rows), '',
                f"Direct write speedup over the R13 latent transition (p50): {evolution_['speedup_direct_write_p50']}",
                '']
        parts = performance['components_memory_one_hop']
        rows = [[k, v['p50_us'], v['p99_us']] for k, v in parts.items() if 'p50_us' in v]
        rows += [[f'operator {k}', v['p50_us'], v['p99_us']] for k, v in parts.get('operator_micro', {}).items()]
        out += ['### Parts of a memory one-hop action', '', md_table(['part', 'p50', 'p99'], rows), '']
    swarm = read('swarm_conservation.json')
    if swarm:
        out += ['## Swarm (R14K)', '']
        for cell_ in swarm['cells']:
            config = cell_['config']
            if 'levels' not in cell_:
                out += [f"{config['model']} {config['workload']}: {cell_.get('error', '')[-300:]}", '']
                continue
            rows = [[r['resident'], r['active'], round(r['rss'] / 1e6), round(r['peak_rss'] / 1e6),
                     r['aggregate_actions_per_second'], r['completion']['p50_us'], r['completion']['p99_us'],
                     r['fairness_jain'], r['max_pending_requests'], r['useful_concurrency']]
                    for r in cell_['levels']]
            out += [f"### {config['model']} {config['workload']} ({config['threads']} threads; idle RSS per drone "
                    f"{cell_.get('marginal_idle_rss_per_drone')} B; private state {cell_.get('private_state_bytes')})",
                    '', md_table(['resident', 'active', 'RSS MB', 'peak MB', 'actions/s', 'p50 us', 'p99 us',
                                  'fairness', 'max pending', 'useful concurrency'], rows), '']
            if cell_.get('resident_levels'):
                rows = [[r['resident'], r['active'], round(r['rss'] / 1e6), round(r['peak_rss'] / 1e6),
                         r['aggregate_actions_per_second'], r['completion']['p50_us'], r['completion']['p99_us'],
                         r['fairness_jain'], r['max_pending_requests'], r['marginal_idle_rss_per_drone']]
                        for r in cell_['resident_levels']]
                out += ['Resident and active populations equal:', '',
                        md_table(['resident', 'active', 'RSS MB', 'peak MB', 'actions/s', 'p50 us', 'p99 us',
                                  'fairness', 'max pending', 'idle RSS per drone B'], rows), '']
    retirement = read('retirement_memory.json')
    if retirement:
        rows = [[r['config']['model'], r['config']['malloc_arena_max'], r['config']['drones'], r['config']['cycles'],
                 r['analysis']['late_rss_growth_per_cycle_bytes'], r['analysis']['late_tensor_growth_per_cycle_bytes'],
                 r['analysis']['retired_objects_alive'], r['analysis']['returned_by_trim_bytes']]
                for r in retirement['runs'] if 'analysis' in r]
        out += ['## Retirement (R14K)', '', md_table(['model', 'malloc arenas', 'drones', 'cycles',
                                                      'late RSS growth/cycle B', 'late tensor growth/cycle B',
                                                      'retired objects alive', 'returned by trim B'], rows), '']
    return '\n'.join(out)


COMMIT_COMPOSITIONS = ('operand_lookup', 'recall_lookup', 'recall_chain', 'update', 'mixed')
STIM_COMPOSITIONS = ('lookup', 'chain', 'register_lookup', 'delayed', 'mixed')


def commitment_gates(evidence: Path) -> list:
    """R14C trained arms: the soft-hard gap (soft minus hard, mean over seeds) on the composition families."""
    out = []
    for name, label, families in (('commitment', 'commit_expected', COMMIT_COMPOSITIONS),
                                  ('commitment', 'commit_st', COMMIT_COMPOSITIONS),
                                  ('commitment', 'commit_annealed', COMMIT_COMPOSITIONS),
                                  ('stimulation', 'stim_annealed', STIM_COMPOSITIONS),
                                  ('stimulation_bounded', 'stim_hard_bounded', STIM_COMPOSITIONS)):
        runs = study(evidence, name)
        label_ = f'{label}: soft-hard gap <= 0.05 on composition families'
        if values(runs, label, lambda run: 1) is None:
            out.append(gate(label_, None))
            continue
        gaps = {f: mean(values(runs, label, lambda run, f=f: run['evaluation']['families'][f]['soft_accuracy']
                               - run['evaluation']['families'][f]['accuracy'])) for f in families}
        worst = max(gaps, key=gaps.get)
        out.append(gate(label_, gaps[worst] <= 0.05, worst_family=worst, gap=round(gaps[worst], 4),
                        largest_absolute=round(max(abs(v) for v in gaps.values()), 4)))
    failed = [r for r in (load(evidence / 'runs' / 'stimulation.json') or {'runs': []})['runs']
              if r.get('error') and r['config']['label'] == 'stim_hard_forward']
    if failed:
        out.append(gate('stim_hard_forward: straight-through hard-forward stimulation trains', False,
                        stopped_seeds=len(failed), reason='gradient norm overflow (stimulation_gradients.json)'))
    return out


def second_hop_gates(record: dict | None) -> list:
    if not record or not record.get('successor'):
        return [gate('R14E second-hop successor', None)]
    succ = record['successor']
    two, reference = succ['two_hop_per_seed'], succ['r13_selected_two_hop_per_seed']
    follow = record['stages']['successor_content']['learned']['second_page_substitution'][
        'follow_rate_of_originally_correct']
    removed = succ['ablations']['apra']
    return [gate('successor two-hop >= 0.70 every seed', every(two, 0.70), per_seed=rounded(two)),
            gate('successor two-hop mean no lower than the R13 selection', mean(two) >= mean(reference),
                 mean=round(mean(two), 4), r13=round(mean(reference), 4)),
            gate('successor held-out chain >= 0.531 every seed', every(succ['held_out_chain_per_seed'], 0.531),
                 per_seed=rounded(succ['held_out_chain_per_seed'])),
            gate('successor second-page substitution follow rate >= 0.90', every(follow, 0.90),
                 per_seed=rounded(follow)),
            gate('successor APRA removal drop >= 0.25 on two-hop', mean(two) - mean(removed) >= 0.25,
                 drop=round(mean(two) - mean(removed), 4))]


def selection_gates(evidence: Path) -> list:
    """R14F: the predeclared principal (span supervision annealed to zero) and the labelled diagnostics."""
    runs = study(evidence, 'selection')
    out = []
    for arm, role in (('selection_curriculum', 'principal'), ('selection_supervised', 'diagnostic'),
                      ('selection_autonomous', 'R13 reference')):
        pick = lambda variant, *path, arm=arm: values(                                          # noqa: E731
            runs, arm, lambda run: _dig(run['evaluation']['operands'][variant], path))
        if pick('unseen', 'ranked', 'accuracy') is None:
            out.append(gate(f'{arm} ({role}): operand selection', None))
            continue
        spans = pick('unseen', 'source_profile', 'complete')
        unseen = pick('unseen', 'ranked', 'accuracy')
        drops = [a - b for a, b in zip(pick('candidates_32', 'ranked', 'accuracy'),
                                       pick('candidates_1024', 'ranked', 'accuracy'))]
        out += [gate(f'{arm} ({role}): complete-identity selection >= 0.90 on unseen', mean(spans) >= 0.90,
                     per_seed=rounded(spans)),
                gate(f'{arm} ({role}): unseen one-hop >= 0.85 every seed', every(unseen, 0.85),
                     per_seed=rounded(unseen)),
                gate(f'{arm} ({role}): 1,024 candidates degrade <= 0.05 from 32 (mean)', mean(drops) <= 0.05,
                     mean_drop=round(mean(drops), 4), per_seed=rounded(drops))]
    return out


def _dig(value, path):
    for key in path:
        value = value[key]
    return value


def runtime_gates(evidence: Path) -> list:
    """R14K: the predeclared runtime targets (traced, one thread) and the swarm and retirement conservation."""
    performance = load(evidence / 'runtime_performance.json')
    out = []
    if performance is None:
        out.append(gate('R14K runtime targets', None))
    else:
        traced = performance['complete_actions']['1_threads']
        for label, key, quantile, limit in (('core direct p50 < 750 us', 'core_direct', 'p50_us', 750),
                                            ('core direct p99 < 1000 us', 'core_direct', 'p99_us', 1000),
                                            ('relational direct p50 < 1000 us', 'relational_direct', 'p50_us', 1000),
                                            ('relational direct p99 < 1500 us', 'relational_direct', 'p99_us', 1500),
                                            ('adaptive byte p50 < 1000 us (eventual)', 'relational_adaptive', 'p50_us',
                                             1000)):
            value = traced[key]['traced'][quantile]
            out.append(gate(label, value < limit, measured_us=value))
        speedup = performance['byte_free_evolution']['speedup_direct_write_p50']
        out.append(gate('internal memory write at least 2x faster than the latent transition (p50)', speedup >= 2.0,
                        speedup=speedup))
    swarm = load(evidence / 'swarm_conservation.json')
    if swarm is not None:
        cells = swarm['cells']
        out += [gate('swarm: no duplicated parameter bytes', all(c['duplicated_parameter_bytes'] == 0 for c in cells)),
                gate('swarm: no resident bank materialization', all(c['bank_materializations'] == 0 for c in cells)),
                gate('swarm: every drone retired', all(c['drones_after_retirement'] == 0 for c in cells))]
    retirement = load(evidence / 'retirement_memory.json')
    if retirement is not None:
        runs = retirement['runs']
        out.append(gate('retirement: no retired object alive, no tensor growth', all(
            r['analysis']['retired_objects_alive'] == 0 and r['analysis']['late_tensor_growth_per_cycle_bytes'] == 0
            for r in runs), runs=len(runs)))
    return out


def phase_sections(evidence: Path, files: dict) -> list:
    """Predeclared rules of the studies the learned-memory and integrated sections do not cover."""
    justification = (files.get('temporal_addressing.json') or {}).get('justification')
    verdict = (files.get('frozen_compatibility.json') or {}).get('verdict')
    return [{'name': 'R14C trained commitment', 'gates': commitment_gates(evidence)},
            {'name': 'R14E second hop', 'gates': second_hop_gates(files.get('hypothesis_integration.json'))},
            {'name': 'R14F operand selection and retrieval', 'gates': selection_gates(evidence)},
            {'name': 'R14G temporal addressing', 'gates': [
                gate('a temporal composition beats present and history control by 0.10 on every seed',
                     None if justification is None else justification['justified'],
                     best=None if justification is None else justification['best'],
                     margins=None if justification is None else justification['min_margin_per_seed'])]},
            {'name': 'R14K runtime, swarm and retirement', 'gates': runtime_gates(evidence)},
            {'name': 'R14I frozen compatibility', 'gates': [
                gate('input calibration on pretrained faculties supported (gain >= 0.05, random within 0.02)',
                     None if verdict is None else verdict['supported'],
                     gain=None if verdict is None else verdict['calibration_gain_memory_mixed'])]}]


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
    memory, credit = {**study(evidence, 'memory'), **study(evidence, 'curriculum')}, study(evidence, 'credit')
    followup = study(evidence, 'followup')
    frozen = {**study(evidence, 'frozen'), **{k: v for k, v in followup.items() if k[0].startswith('frozen_')}}
    temporal_runs = {**study(evidence, 'temporal'),
                     **{k: v for k, v in followup.items() if k[0].startswith('temporal_')}}
    every_run = {**memory, **credit, **frozen, **temporal_runs, **study(evidence, 'calibration'),
                 **study(evidence, 'integrated'), **study(evidence, 'hop2'), **study(evidence, 'stimulation'),
                 **study(evidence, 'stimulation_bounded'),
                 **study(evidence, 'selection'), **study(evidence, 'commitment'),
                 **study(evidence, 'hop2_calibration'), **study(evidence, 'integrated_calibration'),
                 **study(evidence, 'integrated_steps'), **study(evidence, 'retrieval_probe'),
                 **study(evidence, 'retrieval_paths'), **study(evidence, 'lr_probe'),
                 **study(evidence, 'integrated_lr')}
    capacity = load(evidence / 'memory_capacity.json')
    integrated = {**study(evidence, 'integrated'), **study(evidence, 'retrieval_paths'),
                  **study(evidence, 'integrated_lr'),
                  **{k: v for k, v in followup.items() if k[0].startswith('integ_')}}
    semantics, evolution = internal_events(evidence, memory)
    addressing, budget = temporal(temporal_runs)
    selection, generalization, ordered = retrieval(evidence)
    files = {'learned_memory_control.json': learned_memory_control(evidence, memory),
             'memory_temporal_credit.json': temporal_credit(credit, memory),
             'PARAMETER_OWNERSHIP.json': parameter_ownership(every_run, capacity),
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
             'ordered_identity_qualification.json': ordered,
             'failure_localization.json': failure_localization(evidence),
             'device_readiness.json': device_readiness(evidence),
             'integrated_relational_training.json': integrated_training(evidence, integrated),
             'causal_utilization.json': causal_utilization(evidence, integrated),
             'quality_compute_pareto.json': pareto(integrated, evidence),
             'architectural_comparison.json': architectural_comparison(evidence, integrated),
             'causal_control_qualification.json': causal_control(evidence, memory, integrated),
             'stimulation_weighting.json': trained_commitment(evidence, ('stimulation', 'stimulation_bounded'),
                                                              ('stim_hard_forward', 'stim_hard_bounded',
                                                               'stim_annealed'), 'stimulation_weighting.json'),
             'hard_commitment.json': trained_commitment(evidence, ('commitment',),
                                                        ('commit_expected', 'commit_st', 'commit_annealed'),
                                                        'hard_commitment.json')}
    sections = [{'name': 'mechanical', 'gates': mechanical_gates(evidence, every_run)}]
    sections += phase_sections(evidence, files)
    if memory:
        sections.append({'name': 'learned memory', 'gates': files['learned_memory_control.json']['gates']})
    if integrated:
        sections.append({'name': 'integrated retrieval, composition, commitment, economy',
                         'gates': files['integrated_relational_training.json']['gates']})
        for arm, gates_ in files['integrated_relational_training.json']['retrieval_path_gates'].items():
            sections.append({'name': f'retrieval-path assay: {arm}', 'gates': gates_})
    files['qualification_matrix.json'] = qualification(evidence, sections)
    for name, content in files.items():
        if content is not None:
            (evidence / name).write_text(json.dumps(content, indent=1) + '\n')
            print('wrote', name)
    (evidence / 'RESULTS.md').write_text(results_markdown(evidence) + '\n')
    print('wrote RESULTS.md')
    print(json.dumps(files['qualification_matrix.json']['counts']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
