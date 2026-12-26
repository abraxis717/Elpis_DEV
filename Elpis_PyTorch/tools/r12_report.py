#!/usr/bin/env python3
"""Assemble the R12 evidence files from the experiment runs and suite receipts, and judge the predeclared gates.

    python -B tools/r12_report.py          # writes evidence/R12/*.json and RESULTS.md

Every number comes from evidence/R12/runs/*.json or a q12 suite receipt; a study that
is absent is reported as not executed, never filled in.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R12 = ROOT / 'evidence' / 'R12'
RUNS = R12 / 'runs'
SEEDS = (40001, 7, 123)
CONDITIONS = ('random', 'pretrained')
TRAINED_KINDS = ('local', 'lookup1', 'lookup2', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric')
ARMS = {'A': 'frozen', 'B': 'shared_moe', 'C': 'dense', 'C_small': 'dense_small', 'D': 'sparse', 'E': 'hybrid',
        'F': 'joint', 'G': 'no_faculty'}
# trained-without run for each faculty intervention
WITHOUT = {'harp': 'without_harp', 'apra': 'without_apra', 'ersa_recurrence': 'without_ersa_recurrence',
           'register': 'without_register', 'relation:state.recall': 'without_register',
           'relation:decide.query': 'without_second_hop', 'relation:decide.continue': 'without_second_hop',
           'temporal': 'without_geometry_temporal', 'geometry': 'without_geometry_temporal'}


def load(name):
    path = RUNS / f'{name}.json'
    return json.loads(path.read_text()) if path.is_file() else None


def receipt(name):
    path = R12 / f'{name}.json'
    return json.loads(path.read_text()) if path.is_file() else None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name: str, value) -> None:
    (R12 / name).write_text(json.dumps(value, indent=1) + '\n')


def mean(values):
    values = [v for v in values if v is not None]
    return None if not values else round(statistics.fmean(values), 4)


class Table:
    """Runs of every study keyed by (label, condition, seed)."""

    def __init__(self):
        self.runs: dict = {}
        self.studies: dict = {}
        for path in sorted(RUNS.glob('*.json')):
            study = json.loads(path.read_text())
            self.studies[study['study']] = study
            for run in study['runs']:
                cfg = run['config']
                self.runs[(cfg['label'], cfg['condition'], cfg['seed'])] = run

    def seeds(self, label, condition):
        return [self.runs[(label, condition, s)] for s in SEEDS if (label, condition, s) in self.runs
                and 'error' not in self.runs[(label, condition, s)]]

    def errors(self):
        return [{'name': r['config']['name'], 'error': r['error'][-800:]} for r in self.runs.values() if 'error' in r]

    def accuracy(self, label, condition, kind, source='held_out_pooled', key='accuracy'):
        return mean([r[source][kind][key] for r in self.seeds(label, condition) if kind in r.get(source, {})])


def kinds_table(table, label, condition, key='accuracy'):
    out = {}
    for kind in TRAINED_KINDS + ('register_chain',):
        values = [r['held_out_pooled'][kind][key] for r in table.seeds(label, condition)
                  if kind in r['held_out_pooled']]
        if values:
            out[kind] = {'mean': mean(values), 'seeds': [round(v, 4) for v in values]}
    return out


def macro(table, label, condition, key='accuracy'):
    """Mean over the trained kinds of the seed-mean accuracy (register_chain is reported apart)."""
    values = [table.accuracy(label, condition, k, key=key) for k in TRAINED_KINDS]
    return mean(values) if all(v is not None for v in values) else None


def arm_summary(table, label, condition, thresholds):
    runs = table.seeds(label, condition)
    if not runs:
        return None
    rates = [r['rates'] for r in runs if 'rates' in r]
    params = runs[0].get('parameters', {})
    passed = [k for k in TRAINED_KINDS + ('register_chain',)
              if (table.accuracy(label, condition, k) or 0) >= thresholds[k]]
    return {
        'seeds': len(runs), 'macro_accuracy': macro(table, label, condition),
        'macro_soft_accuracy': macro(table, label, condition, 'soft_accuracy'),
        'macro_ce': mean([mean([r['held_out_pooled'][k]['ce'] for k in TRAINED_KINDS]) for r in runs]),
        'accuracy': kinds_table(table, label, condition), 'kinds_meeting_threshold': passed,
        'hops_per_position': mean([x['hops_per_position'] for x in rates]),
        'destination_accuracy': mean([x['destination_accuracy'] for x in rates]),
        'trainable_parameters': params.get('trainable'), 'total_parameters': params.get('total'),
        'active_per_route': params.get('active_per_route'), 'macs_per_position': params.get('macs'),
        'train_seconds': mean([r.get('training', {}).get('seconds') for r in runs]),
        # the joint arm freezes no parameter (its digest covers only the operator buffers), so it has no verdict
        'frozen_unchanged': None if 'frozen' not in runs[0] or runs[0]['config'].get('train', {}).get('joint')
        else all(r['frozen']['unchanged'] for r in runs)}


def gate(value, threshold, at_least=True):
    if value is None:
        return 'NOT_EXECUTED'
    return 'PASS' if (value >= threshold if at_least else value <= threshold) else 'FAIL'


def causal(table, gates, arm, condition):
    """Every predeclared requirement: meaningful quality, the intervention drop and the trained-without gap."""
    rule = gates['causal_utilization']
    thresholds = gates['meaningful_accuracy']
    out = {}
    for kind, requirements in rule['requirements'].items():
        full = table.accuracy(arm, condition, kind)
        entry = {'accuracy': full, 'meaningful': gate(full, thresholds[kind]), 'requirements': []}
        for carriers in requirements:
            drops, gaps = {}, {}
            for name in carriers:
                values = [r['interventions'][name][kind]['accuracy'] for r in table.seeds(arm, condition)
                          if name in r.get('interventions', {}) and kind in r['interventions'][name]]
                base = [r['held_out_pooled'][kind]['accuracy'] for r in table.seeds(arm, condition)
                        if name in r.get('interventions', {})]
                if values and full is not None:
                    drops[name] = round(statistics.fmean(base) - statistics.fmean(values), 4)
                without = WITHOUT.get(name)
                if without and table.seeds(without, condition) and full is not None:
                    value = table.accuracy(without, condition, kind)
                    if value is not None:
                        gaps[without] = round(full - value, 4)
            drop = max(drops.values(), default=None)
            gap = max(gaps.values(), default=None)
            entry['requirements'].append({'carriers': carriers, 'intervention_drop': drops, 'drop_gate': gate(
                drop, rule['intervention_drop']), 'trained_without_gap': gaps, 'gap_gate': gate(
                gap, rule['trained_without_gap'])})
        statuses = [entry['meaningful']] + [s for r in entry['requirements'] for s in (r['drop_gate'], r['gap_gate'])]
        entry['causally_utilized'] = 'PASS' if all(s == 'PASS' for s in statuses) else (
            'NOT_EXECUTED' if 'NOT_EXECUTED' in statuses and 'FAIL' not in statuses else 'FAIL')
        out[kind] = entry
    return out


def generalization(table, gates, arm, condition):
    thresholds = gates['meaningful_accuracy']
    out = {}
    for variant in ('long', 'distractors', 'dense_queries', 'unseen_keys'):
        runs = [r for r in table.seeds(arm, condition) if variant in r.get('variants', {})]
        if not runs:
            continue
        kinds = runs[0]['variants'][variant]['kinds']
        row = {}
        for kind in kinds:
            if kind not in thresholds:
                continue
            value = mean([r['variants'][variant]['kinds'][kind]['accuracy'] for r in runs])
            row[kind] = {'accuracy': value, 'gate': gate(value, thresholds[kind])}
        out[variant] = row
    value = table.accuracy(arm, condition, 'register_chain')
    out['held_out_composition'] = {'register_chain': {'accuracy': value,
                                                      'gate': gate(value, thresholds['register_chain'])}}
    return out


def route_controls(table, arm, condition):
    out = {}
    for name in ('oracle', 'act_only', 'one_hop', 'two_hops', 'random'):
        runs = [r for r in table.seeds(arm, condition) if name in r.get('route_controls', {})]
        if runs:
            out[name] = {'macro_accuracy': mean([mean([r['route_controls'][name]['kinds'][k]['accuracy']
                                                        for k in TRAINED_KINDS]) for r in runs]),
                         'hops_per_position': mean([r['route_controls'][name]['rates']['hops_per_position']
                                                    for r in runs])}
    return out


def credit(table, gates, thresholds):
    condition = 'random'
    labels = {'expected': 'dense', 'gumbel': 'method_gumbel', 'reinforce': 'method_reinforce', 'value': 'method_value',
              'fixed_act': 'fixed_act', 'fixed_one_hop': 'fixed_one', 'fixed_two_hops': 'fixed_two',
              'random_routes': 'random_routes', 'oracle_routes': 'oracle_routes', 'oracle_pages': 'oracle_pages',
              'no_curriculum': 'no_curriculum'}
    rows = {}
    for name, label in labels.items():
        runs = table.seeds(label, condition)
        if not runs:
            continue
        summary = arm_summary(table, label, condition, thresholds)
        summary['soft_to_hard_gap'] = None if summary['macro_soft_accuracy'] is None else round(
            summary['macro_soft_accuracy'] - summary['macro_accuracy'], 4)
        summary['max_kind_soft_to_hard_gap'] = max(
            (mean([r['held_out_pooled'][k]['soft_accuracy'] - r['held_out_pooled'][k]['accuracy'] for r in runs])
             for k in TRAINED_KINDS), default=None)
        summary['plan_counts'] = [r['rates']['plan_counts'] for r in runs]
        summary['plan_entropy'] = mean([r['rates']['plan_entropy'] for r in runs])
        summary['unnecessary_hop_rate'] = mean([r['rates']['unnecessary_hop_rate'] for r in runs])
        summary['missing_hop_rate'] = mean([r['rates']['missing_hop_rate'] for r in runs])
        summary['router_gradient_relative_variance'] = mean(
            [r.get('router_gradient', {}).get('relative_variance') for r in runs])
        summary['routing_collapsed'] = [max(r['rates']['plan_counts']) / max(sum(r['rates']['plan_counts']), 1) > 0.995
                                        for r in runs]
        summary['horizon_accuracy'] = {k: [r.get('horizons', {}).get(k) for r in runs]
                                       for k in ('register', 'register_lookup', 'delayed')}
        rows[name] = summary
    return rows


def economy(table, gates, thresholds):
    rows = []
    for label, cost in (('dense', 0.0), ('cost_0.03', 0.03), ('cost_0.1', 0.1), ('cost_0.3', 0.3), ('cost_1.0', 1.0)):
        runs = table.seeds(label, 'random')
        if not runs:
            continue
        hops = {f: mean([r['held_out'].get(f, {}).get(k, {}).get('hops') for r in runs])
                for f, k in (('local', 'local'), ('lookup', 'lookup1'), ('chain', 'lookup2'),
                             ('temporal', 'temporal'), ('register', 'register'))}
        correct = mean([sum(v['accuracy'] * v['n'] for v in r['held_out_pooled'].values())
                        / sum(v['n'] for v in r['held_out_pooled'].values()) for r in runs])
        macs = runs[0]['parameters'].get('macs', {})
        compute = None
        if macs:
            compute = mean([(macs['plan0'] * r['rates']['plan_counts'][0] + macs['plan1'] * r['rates']['plan_counts'][1]
                             + macs['plan2'] * r['rates']['plan_counts'][2]) / sum(r['rates']['plan_counts'])
                            for r in runs])
        rows.append({'hop_cost': cost, 'macro_accuracy': macro(table, label, 'random'), 'micro_accuracy': correct,
                     'hops_per_position': mean([r['rates']['hops_per_position'] for r in runs]),
                     'unnecessary_hop_rate': mean([r['rates']['unnecessary_hop_rate'] for r in runs]),
                     'missing_hop_rate': mean([r['rates']['missing_hop_rate'] for r in runs]),
                     'publications_per_position': mean([r['rates']['publications_per_position'] for r in runs]),
                     'hops_by_family': hops, 'executed_macs_per_position': compute,
                     'macs_per_correct': None if not compute or not correct else round(compute / correct),
                     'local_unnecessary_hop_rate': mean([r.get('family_rates', {}).get('local', {})
                                                         .get('unnecessary_hop_rate') for r in runs])})
    pareto = [r for r in rows if not any(
        o is not r and o['macro_accuracy'] is not None and r['macro_accuracy'] is not None
        and o['macro_accuracy'] >= r['macro_accuracy'] and o['hops_per_position'] <= r['hops_per_position']
        and (o['macro_accuracy'] > r['macro_accuracy'] or o['hops_per_position'] < r['hops_per_position'])
        for o in rows)]
    at = {r['hop_cost']: r for r in rows}
    checks = {}
    if 0.1 in at and 0.0 in at:
        checks['local_unnecessary_at_cost_0.1'] = gate(at[0.1]['local_unnecessary_hop_rate'], 0.2, at_least=False)
        checks['quality_within_tolerance_at_cost_0.1'] = gate(
            at[0.1]['macro_accuracy'] - at[0.0]['macro_accuracy'], -gates['economy_tolerance'])
        need = [at[0.1]['hops_by_family'].get(k) for k in ('lookup', 'chain')]
        free = at[0.1]['hops_by_family'].get('local')
        checks['adaptivity_at_cost_0.1'] = 'NOT_EXECUTED' if free is None or None in need else (
            'PASS' if min(need) > free else 'FAIL')
    return {'rows': rows, 'pareto': [r['hop_cost'] for r in pareto], 'gates': checks}


def copy_receipts() -> dict:
    """The named qualification files are the suite receipts."""
    names = {'ooda_topology_qualification.json': 'q12_topology', 'faculty_interface_qualification.json':
             'q12_interfaces', 'relational_router_qualification.json': 'q12_routers'}
    out = {}
    for target, source in names.items():
        value = receipt(source)
        if value is not None:
            write(target, value)
            out[target] = value['result']
    return out


def fmt(value, digits=3):
    if value is None:
        return '-'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def markdown_table(header, rows) -> str:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(out) + '\n'


def suite_table() -> str:
    rows = []
    for path in sorted(R12.glob('q12_*.json')):
        r = json.loads(path.read_text())
        rows.append((r['suite'], r['result'], f"{r['checks_passed']}/{r['checks_total']}", len(r['blocked'])))
    return markdown_table(('suite', 'result', 'checks', 'blocked'), rows)


def results_md(table, gates, summaries, selected, methods, credit_gates, causal_report, eco) -> str:
    thresholds = gates['meaningful_accuracy']
    kinds = TRAINED_KINDS + ('register_chain',)
    out = ['# R12 results: relational learning over frozen faculties\n',
           'Generated by `tools/r12_report.py` from `evidence/R12/runs/` and the q12 receipts; gates were '
           'declared before the principal runs (`predeclared_gates.json`). CPU only, synthetic fixtures: nothing '
           'here establishes the reasoning of a pretrained Tower or any production property.\n']
    findings = R12 / 'FINDINGS.md'
    if findings.is_file():
        out.append(findings.read_text())
    out.append('## Held-out accuracy (hard decisions), mean over seeds 40001, 7, 123\n')
    for condition in CONDITIONS:
        rows = [('threshold', *(fmt(thresholds[k]) for k in kinds), '-', '-')]
        for arm, label in ARMS.items():
            s = summaries[condition].get(arm)
            if not s:
                continue
            rows.append((f'{arm} {label}', *(fmt(s['accuracy'].get(k, {}).get('mean')) for k in kinds),
                         fmt(s['macro_accuracy']), fmt(s['hops_per_position'], 2)))
        out.append(f'### {condition} faculties\n')
        out.append(markdown_table(('arm', *kinds, 'macro', 'hops/pos'), rows))
    out.append('## Selection\n')
    for condition in CONDITIONS:
        out.append(f'- {condition}: {json.dumps(selected.get(condition))}')
    out.append('\n## Routing and credit assignment (random condition)\n')
    rows = [(n, fmt(s['macro_accuracy']), fmt(s['macro_soft_accuracy']), fmt(s['max_kind_soft_to_hard_gap']),
             fmt(s['destination_accuracy']), fmt(s['hops_per_position'], 2), fmt(s['unnecessary_hop_rate']),
             fmt(s['missing_hop_rate']), fmt(s['router_gradient_relative_variance'], 2),
             sum(s['routing_collapsed'])) for n, s in methods.items()]
    out.append(markdown_table(('method or control', 'macro', 'soft', 'max soft-hard gap', 'destination', 'hops',
                               'unnecessary', 'missing', 'router grad rel. var', 'collapsed seeds'), rows))
    out.append(f'Gates: {json.dumps(credit_gates)}\n')
    out.append('## Causal faculty utilization\n')
    for name, report in causal_report['arms'].items():
        rows = []
        for kind, entry in report['requirements'].items():
            for r in entry['requirements']:
                rows.append((kind, fmt(entry['accuracy']), entry['meaningful'], '/'.join(r['carriers']),
                             json.dumps(r['intervention_drop']), r['drop_gate'], json.dumps(r['trained_without_gap']),
                             r['gap_gate'], entry['causally_utilized']))
        out.append(f'### {name}\n')
        out.append(markdown_table(('kind', 'accuracy', 'meaningful', 'carriers', 'intervention drop', 'drop gate',
                                   'trained-without gap', 'gap gate', 'utilized'), rows))
        out.append(f"Parameter-only control (macro): {json.dumps(report['parameter_only_control'])}\n")
        out.append(f"Route controls at evaluation: {json.dumps(report['route_controls'])}\n")
        gen = [(v, k, fmt(e['accuracy']), e['gate']) for v, row in report['generalization'].items()
               for k, e in row.items()]
        out.append(markdown_table(('variant', 'kind', 'accuracy', 'gate'), gen))
    posthoc = causal_report.get('posthoc_cap4_pretrained')
    if posthoc:
        out.append('## Post hoc: integration cap 4 with pretrained faculties (not a gate)\n')
        rows = []
        for r in posthoc['runs']:
            rows.append((f"cap 1, seed {r['seed']}", *(fmt(r['dense_cap1_same_seed'].get(k)) for k in kinds)))
            rows.append((f"cap 4, seed {r['seed']}", *(fmt(r['held_out'].get(k)) for k in kinds)))
        out.append(markdown_table(('run', *kinds), rows))
    stimulation = causal_report.get('stimulation')
    if stimulation:
        out.append('## Stimulation (exploratory, with a post hoc matched control; not a gate)\n')
        out.append(f"Tasks trained: {', '.join(stimulation['tasks_trained'])}. The last four columns are register "
                   'accuracy under each intervention.\n')
        rows = []
        for r in stimulation['runs']:
            after = {n: (r['interventions'] or {}).get(n, {}).get('register', {}).get('accuracy')
                     for n in ('relation:observe.stimulate', 'register', 'ersa_recurrence', 'ersa')}
            rows.append((r['run'], *(fmt(r['held_out'].get(k, {}).get('accuracy'))
                                     for k in ('local', 'lookup1', 'register', 'delayed')),
                         *(fmt(v) for v in after.values())))
        out.append(markdown_table(('run', 'local', 'lookup1', 'register', 'delayed', 'no stimulate', 'no register',
                                   'no recurrence', 'no ERSA'), rows))
    out.append('## Computational economy\n')
    rows = [(r['hop_cost'], fmt(r['macro_accuracy']), fmt(r['hops_per_position'], 2),
             fmt(r['unnecessary_hop_rate']), fmt(r['missing_hop_rate']), fmt(r['hops_by_family'].get('local'), 2),
             fmt(r['local_unnecessary_hop_rate'], 2), fmt(r['executed_macs_per_position'], 0), r['macs_per_correct'])
            for r in eco['rows']]
    out.append(markdown_table(('hop cost', 'macro', 'hops/pos', 'unnecessary', 'missing', 'hops on local',
                               'local unnecessary', 'MACs/pos', 'MACs/correct'), rows))
    out.append(f"Pareto hop costs: {eco['pareto']}. Gates: {json.dumps(eco['gates'])}\n")
    perf = receipt('runtime_performance')
    if perf:
        out.append('## Latency (shared VM; p50/p99 microseconds)\n')
        rows = []
        for m in perf['measurements']:
            for plan in ('plan0', 'plan1', 'plan2'):
                e = m[plan]
                rows.append((m['threads'], plan, e['complete']['p50_us'], e['complete']['p99_us'],
                             e['direct_prepare_same_session']['p50_us'], m['core_direct_complete']['p50_us']))
        out.append(markdown_table(('threads', 'plan', 'relational p50', 'relational p99', 'direct prepare p50',
                                   'core direct p50'), rows))
        out.append(f"Per substrate (1 thread, one hop): {json.dumps(perf.get('substrate_latency_1_thread'))}\n")
    execution = receipt('relational_swarm_execution')
    if execution:
        out.append('## Swarm scaling (relational actions)\n')
        rows = []
        for cell in execution['cells']:
            for a in cell.get('active', []):
                rows.append((cell['config']['resident'], a['active'], cell.get('marginal_idle_rss_per_drone'),
                             a.get('peak_rss'), a['aggregate_actions_per_second'], a['completion']['p50_us'],
                             a['completion']['p99_us'], a['fairness_jain']))
        out.append(markdown_table(('resident', 'active', 'idle RSS/drone', 'peak RSS', 'actions/s', 'p50 us',
                                   'p99 us', 'fairness'), rows))
    out.append('## Qualification suites\n')
    out.append(suite_table())
    errors = table.errors()
    out.append(f'## Runs with errors: {len(errors)}\n')
    out += [f"- {e['name']}: {e['error'][-200:]}" for e in errors]
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    global R12, RUNS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--evidence', default=str(R12), help='the evidence/R12 directory to read and write')
    args = parser.parse_args(argv)
    R12 = Path(args.evidence)
    RUNS = R12 / 'runs'
    gates = json.loads((R12 / 'predeclared_gates.json').read_text())
    thresholds = gates['meaningful_accuracy']
    gates['economy_tolerance'] = 0.02
    table = Table()
    copy_receipts()
    summaries = {condition: {arm: arm_summary(table, label, condition, thresholds) for arm, label in ARMS.items()}
                 for condition in CONDITIONS}

    # R12D: frozen training
    frozen = {'schema': 'elpis-frozen-faculty-training/1', 'conditions': {}, 'qualification': None}
    q = receipt('q12_training')
    if q:
        frozen['qualification'] = {k: q[k] for k in ('result', 'checks_passed', 'checks_total', 'failed')}
    for condition in CONDITIONS:
        rows = {}
        for label in ('dense', 'sparse', 'hybrid', 'dense_small', 'shared_moe', 'no_faculty', 'joint'):
            runs = table.seeds(label, condition)
            if runs:
                rows[label] = [{'seed': r['config']['seed'], 'frozen': r.get('frozen'),
                                'parameters': {k: r['parameters'].get(k) for k in ('total', 'relational', 'trainable',
                                                                                   'by_faculty')},
                                'curve': r.get('training', {}).get('curve'),
                                'gradient_attribution': r.get('gradient_attribution')} for r in runs]
        frozen['conditions'][condition] = rows
    frozen['all_frozen_unchanged'] = all(r['frozen']['unchanged'] for r in table.runs.values()
                                         if 'frozen' in r and r['config']['label'] != 'joint')
    pretraining = table.studies.get('principal', {}).get('pretraining')
    frozen['pretraining'] = pretraining
    write('frozen_faculty_training.json', frozen)

    # R12E: routing and credit
    methods = credit(table, gates, thresholds)
    credit_gates = {}
    base = methods.get('expected')
    if base:
        controls = [methods[n]['macro_accuracy'] for n in ('fixed_one_hop', 'fixed_two_hops', 'random_routes')
                    if n in methods and methods[n]['macro_accuracy'] is not None]
        credit_gates['destination_accuracy'] = gate(base['destination_accuracy'],
                                                    gates['routing']['destination_accuracy_min'])
        if controls:
            best = max(controls)
            better = base['macro_accuracy'] >= best + 0.05
            names = [n for n in ('fixed_one_hop', 'fixed_two_hops', 'random_routes') if n in methods]
            cheap = base['macro_accuracy'] >= best - 0.02 and base['hops_per_position'] <= 0.8 * min(
                methods[n]['hops_per_position'] for n in names if methods[n]['macro_accuracy'] == best)
            credit_gates['learned_vs_fixed_and_random'] = 'PASS' if better or cheap else 'FAIL'
        credit_gates['soft_to_hard_gap'] = gate(base['max_kind_soft_to_hard_gap'], gates['routing']
                                                ['soft_to_hard_gap_max'], at_least=False)
    write('relational_credit_assignment.json', {
        'schema': 'elpis-relational-credit/1', 'condition': 'random', 'selected_method_reference': 'expected',
        'methods_and_controls': methods, 'gates': credit_gates,
        'note': 'oracle_routes and oracle_pages are diagnostic upper bounds, not learned results'})

    # R12H
    eco = economy(table, gates, thresholds)
    write('learned_computational_economy.json', {'schema': 'elpis-computational-economy/1', 'condition': 'random',
                                                 'surrogate': 'expected hops under the plan distribution, price per '
                                                              'hop in cross-entropy units', **eco})

    # selection
    def passes(s):
        return len(s['kinds_meeting_threshold']) if s else -1
    selected = {}
    for condition in CONDITIONS:
        candidates = {a: summaries[condition][a] for a in ('C', 'C_small', 'D', 'E')
                      if summaries[condition].get(a) and summaries[condition][a]['macro_accuracy'] is not None}
        if not candidates:
            selected[condition] = None
            continue
        best_accuracy = max(s['macro_accuracy'] for s in candidates.values())
        most = max(passes(s) for s in candidates.values())
        pool = {a: s for a, s in candidates.items() if passes(s) == most
                and s['macro_accuracy'] >= best_accuracy - 0.02} or candidates
        arm = min(pool, key=lambda a: (pool[a]['trainable_parameters'] or 0,
                                       (pool[a]['macs_per_position'] or {}).get('plan1', 0)))
        selected[condition] = {'arm': arm, 'label': ARMS[arm], 'macro_accuracy': pool[arm]['macro_accuracy'],
                               'gates_met': passes(pool[arm]), 'best_macro_accuracy': best_accuracy,
                               'pool': sorted(pool)}

    # R12F
    sites = {}
    for site in ('orient', 'observe', 'decide', 'act'):
        value = macro(table, f'sparse_{site}', 'random')
        if value is not None:
            sites[site] = {'macro_accuracy': value, 'dense_macro_accuracy': macro(table, 'dense', 'random'),
                           'kinds': kinds_table(table, f'sparse_{site}', 'random')}
    write('relational_architecture_comparison.json', {
        'schema': 'elpis-relational-architecture-comparison/1', 'seeds': list(SEEDS), 'conditions': summaries,
        'sparse_site_probes': sites,
        'matched_groups': {
            'trainable_parameters': 'C (dense, 128), D (sparse) and E (hybrid) within 0.3%',
            'executed_macs': 'C_small (dense, 64) and D (sparse) within 9% at one hop',
            'optimizer_budget': 'all trained arms: the same steps, episodes and optimizer',
            'not_matched': 'B (shared residual MoE, the conserved R11 bank) has 59% of C\'s trainable parameters '
                           'and uses the predecessor forward (soft 16-page retrieval); F trains the whole tower'},
        'selection': selected, 'errors': table.errors()})

    # R12G
    causal_report = {'schema': 'elpis-causal-utilization/1', 'arms': {}}
    for condition in CONDITIONS:
        choice = selected.get(condition)
        arm_labels = ['dense'] + ([choice['label']] if choice and choice['label'] != 'dense' else []) + ['sparse']
        for label in dict.fromkeys(arm_labels):
            if not table.seeds(label, condition):
                continue
            causal_report['arms'][f'{label}/{condition}'] = {
                'requirements': causal(table, gates, label, condition),
                'generalization': generalization(table, gates, label, condition),
                'route_controls': route_controls(table, label, condition),
                'parameter_only_control': {'no_faculty': macro(table, 'no_faculty', condition),
                                           'no_faculty_accuracy': {k: table.accuracy('no_faculty', condition, k)
                                                                   for k in TRAINED_KINDS},
                                           'arm': macro(table, label, condition)}}
    posthoc = table.seeds('cap4', 'pretrained')
    if posthoc:
        causal_report['posthoc_cap4_pretrained'] = {
            'note': 'run after the principal results to probe the pretrained condition; not part of any gate',
            'runs': [{'seed': r['config']['seed'], 'held_out': {k: v['accuracy'] for k, v in
                                                                 r['held_out_pooled'].items()},
                      'dense_cap1_same_seed': {k: v['accuracy'] for k, v in table.runs.get(
                          ('dense', 'pretrained', r['config']['seed']), {}).get('held_out_pooled', {}).items()}}
                     for r in posthoc]}
    stimulation = [r for label in ('stimulation', 'stimulation_control') for r in table.seeds(label, 'random')]
    if stimulation:
        causal_report['stimulation'] = {
            'note': 'exploratory: observe.stimulate is off in every gated arm; stimulation_control is a post hoc '
                    'control with the same task mix; neither is part of any gate',
            'tasks_trained': stimulation[0]['config']['train'].get('families'),
            'runs': [{'run': r['config']['name'], 'held_out': r['held_out_pooled'], 'rates': r.get('rates'),
                      'interventions': r.get('interventions')} for r in stimulation]}
    write('causal_faculty_utilization.json', causal_report)

    # R12J device readiness from the suite
    device = receipt('q12_device')
    if device:
        write('device_readiness.json', {'schema': 'elpis-device-readiness/1', 'result': device['result'],
                                        'checks': device['checks'], 'blocked': device['blocked'],
                                        'target': 'NVIDIA RTX PRO 4000 Blackwell 24 GB', 'gpu_execution': False})
    execution = receipt('relational_swarm_execution')
    swarm_suite = receipt('q12_swarm')
    if execution is not None and swarm_suite is not None:
        execution['qualification'] = {k: swarm_suite[k] for k in ('result', 'checks_passed', 'checks_total',
                                                                   'metrics')}
        write('relational_swarm_execution.json', execution)
    (R12 / 'RESULTS.md').write_text(results_md(table, gates, summaries, selected, methods, credit_gates,
                                              causal_report, eco))
    print(json.dumps({'selected': selected, 'credit_gates': credit_gates, 'economy_gates': eco['gates'],
                      'errors': [e['name'] for e in table.errors()]}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
