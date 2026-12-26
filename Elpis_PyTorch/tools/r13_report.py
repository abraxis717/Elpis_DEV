#!/usr/bin/env python3
"""Assemble the R13 evidence files from the study runs and suite receipts, and judge the predeclared gates.

    python -B tools/r13_report.py          # writes evidence/R13/*.json and RESULTS.md

Every number comes from evidence/R13/runs/*.json, a suite receipt, the committed R12 evidence or git; a
study that is absent is reported as NOT_EXECUTED, never filled in. Gates are read from
evidence/R13/predeclared_gates.json and applied as declared there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
R13 = ROOT / 'evidence' / 'R13'
RUNS = R13 / 'runs'
R12 = ROOT / 'evidence' / 'R12'
SEEDS = (40001, 7, 123)
TRAINED_KINDS = ('local', 'lookup1', 'lookup2', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric')
RECALL = ('register', 'register_lookup', 'delayed')
BASELINE = '742710fe02a3a03040fc244ae40f0ae6f576e4a4'
CI_FIX = '6357967'
CI_FILES = ('ELPIS_SYSTEM.json', 'tests/boundary/test_system_authority.py')


# ------------------------------------------------------------------ input
def load_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def study(name):
    return load_json(RUNS / f'{name}.json')


def receipt(phase, name):
    return load_json(ROOT / 'evidence' / phase / f'{name}.json')


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args) -> str:
    return subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, timeout=60).stdout.strip()


def gates() -> dict:
    return json.loads((R13 / 'predeclared_gates.json').read_text())


def write(name: str, value) -> None:
    (R13 / name).write_text(json.dumps(value, indent=1) + '\n')


class Runs:
    """Runs of every study keyed by (label, condition, seed); later studies replace earlier ones.

    ``reference`` sets what an ablation is compared with: ``same_episodes`` (the unablated run on the two batches
    the ablations used, recorded by the study or recomputed by ``r13_baselines.py``) or ``full_held_out`` (the
    four-batch accuracy, as the report first did; kept only to show what that changes)."""

    def __init__(self, reference: str = 'same_episodes'):
        self.runs: dict = {}
        self.sources: dict = {}
        baselines = (load_json(RUNS / 'intervention_baselines.json') or {}).get('runs', {})
        for path in sorted(RUNS.glob('*.json')):
            data = json.loads(path.read_text())
            if 'runs' not in data or not str(data.get('schema', '')).startswith('elpis-relational-study'):
                continue
            for run in data['runs']:
                cfg = run['config']
                entry = baselines.get(f"{path.stem}:{cfg['name']}")
                if reference == 'full_held_out':
                    run['interventions_baseline'] = run.get('held_out_pooled')
                elif 'interventions_baseline' not in run and entry and entry['reproduced'] and entry['frozen_unchanged']:
                    run['interventions_baseline'] = entry['baseline']
                key = (cfg['label'], cfg['condition'], cfg['seed'])
                self.runs[key] = run
                self.sources[key] = {'study': data['study'], 'commit': data['git']['commit'],
                                     'dirty': data['git']['dirty']}

    def get(self, label, seed, condition='random'):
        run = self.runs.get((label, condition, seed))
        return None if run is None or 'error' in run else run

    def seeds(self, label, condition='random', seeds=SEEDS):
        return {s: r for s in seeds if (r := self.get(label, s, condition)) is not None}

    def errors(self):
        return [{'name': r['config']['name'], 'error': r['error'][-800:]} for r in self.runs.values() if 'error' in r]


# ------------------------------------------------------------------ measures
def mean(values):
    values = [v for v in values if v is not None]
    return None if not values else round(statistics.fmean(values), 4)


def acc(run, kind, source='held_out_pooled'):
    table = run.get(source) or {}
    return table.get(kind, {}).get('accuracy') if isinstance(table, dict) else None


def macro(run, source='held_out_pooled', kinds=TRAINED_KINDS):
    values = [acc(run, k, source) for k in kinds]
    return None if any(v is None for v in values) else round(statistics.fmean(values), 4)


def mean_complete(values):
    """The mean, or None if any value is missing (a gate then reads NOT_EXECUTED)."""
    values = list(values)
    return None if not values or any(v is None for v in values) else round(statistics.fmean(values), 4)


def intervention_acc(run, name, kind):
    table = run.get('interventions', {}).get(name, {})
    return table.get(kind, {}).get('accuracy')


def ablation_drop(run, name, kind):
    """Accuracy lost under ablation ``name`` against the unablated run on the same held-out episodes."""
    base = ((run.get('interventions_baseline') or {}).get(kind) or {}).get('accuracy')
    ablated = intervention_acc(run, name, kind)
    return None if base is None or ablated is None else round(base - ablated, 4)


def seeds_of(runs: dict, fn):
    order = {s: i for i, s in enumerate(SEEDS)}                  # tables list seeds as 40001, 7, 123
    out = {str(s): fn(r) for s, r in sorted(runs.items(), key=lambda kv: order.get(kv[0], len(order)))}
    return {'per_seed': out, 'mean': mean(out.values())}


def local_hops(run):
    return run.get('family_rates', {}).get('local', {}).get('hops_per_position')


def executed_macs(run):
    macs, counts = run.get('parameters', {}).get('macs'), run.get('rates', {}).get('plan_counts')
    if not macs or not counts:
        return None
    return round(sum(macs[f'plan{i}'] * counts[i] for i in range(3)) / max(1, sum(counts)))


def kinds_table(runs: dict, source='held_out_pooled'):
    kinds = sorted({k for r in runs.values() for k in (r.get(source) or {})})
    return {k: seeds_of(runs, lambda r, k=k: acc(r, k, source)) for k in kinds}


def gate(value, threshold, at_least=True):
    if value is None:
        return 'NOT_EXECUTED'
    return 'PASS' if (value >= threshold if at_least else value <= threshold) else 'FAIL'


def all_seeds(runs: dict, fn, threshold, at_least=True):
    """PASS only when every principal seed is present and passes."""
    if len(runs) < len(SEEDS):
        return 'NOT_EXECUTED'
    values = [fn(r) for r in runs.values()]
    if any(v is None for v in values):
        return 'NOT_EXECUTED'
    return 'PASS' if all(v >= threshold if at_least else v <= threshold for v in values) else 'FAIL'


def status(parts: list) -> str:
    """A phase status from its gate verdicts."""
    if not parts or all(p == 'NOT_EXECUTED' for p in parts):
        return 'HOLD'
    if all(p == 'PASS' for p in parts):
        return 'PASS'
    return 'PARTIAL' if any(p == 'PASS' for p in parts) else 'FAIL'


# ------------------------------------------------------------------ R13A
def reference_reproduction(runs: Runs) -> dict:
    """Wave-1 reruns of R12 configurations with the unchanged R12 code against the committed R12 numbers,
    and the fresh mechanical qualification."""
    r12_runs = {}
    for name in ('principal', 'economy', 'stimulation'):
        data = load_json(R12 / 'runs' / f'{name}.json') or {'runs': []}
        for r in data['runs']:
            r12_runs[(r['config']['label'], r['config']['condition'], r['config']['seed'])] = r
    compared, discrepancies = {}, []
    for label, what in (('dense_small', 'compact dense training (R12 C_small)'), ('dense', 'larger dense (R12 C)'),
                        ('cost_0.03', 'computational economy (hop cost 0.03)'), ('stimulation', 'ERSA stimulation')):
        rows = {}
        for seed in SEEDS:
            new, old = runs.get(label, seed), r12_runs.get((label, 'random', seed))
            if new is None or old is None:
                rows[str(seed)] = 'NOT_EXECUTED'
                continue
            deltas = {k: round(acc(new, k) - acc(old, k), 4) for k in old.get('held_out_pooled', {})
                      if acc(new, k) is not None}
            worst = max((abs(v) for v in deltas.values()), default=None)
            rows[str(seed)] = {'accuracy': {k: acc(new, k) for k in deltas}, 'delta_from_r12': deltas,
                               'largest_absolute_delta': worst,
                               'frozen_unchanged': new.get('frozen', {}).get('unchanged'),
                               'frozen_digest_equals_r12': new.get('frozen', {}).get('before')
                               == old.get('frozen', {}).get('before')}
            if worst is not None and worst > 0.02:
                discrepancies.append({'arm': label, 'seed': seed, 'largest_absolute_delta': worst,
                                      'kinds': {k: v for k, v in deltas.items() if abs(v) > 0.02}})
        compared[label] = {'what': what, 'seeds': rows}
    summary = load_json(ROOT / 'evidence' / 'summary.json') or {}
    mechanical = {}
    for phase, name, what in (('R12', 'q12_training', 'frozen parameter integrity and resume'),
                              ('R12', 'q12_routers', 'hard routing execution'),
                              ('R12', 'q12_swarm', 'relational swarm parity'),
                              ('R11', 'q11_context', 'persistent context storage'),
                              ('R11', 'q11_conservation', 'HARP sealing and output conservation'),
                              ('R3', 'q3_execution', 'exactly-once commitment')):
        r = receipt(phase, name)
        mechanical[name] = 'NOT_EXECUTED' if r is None else {
            'what': what, 'result': r['result'], 'checks': f"{r['checks_passed']}/{r['checks_total']}",
            'commit': r['git']['commit'], 'utc': r['utc']}
    return {'schema': 'elpis-r13-reference-reproduction/1',
            'r12_code_commit': (load_json(RUNS / 'reference.json') or {}).get('git', {}).get('commit'),
            'host_note': 'the R13 host is not the R12 host (a container restart moved to a slower Xeon), so '
                         'float32 rounding may differ; historical R12 numbers are not replaced',
            'training': compared, 'discrepancies': discrepancies, 'mechanical': mechanical,
            'full_qualification': None if not summary else {k: summary.get(k) for k in (
                'git', 'checks_passed', 'checks_total', 'blocked_gates', 'failed')}}


def repository_conservation() -> dict:
    r = receipt('R0', 'q0_conservation')
    outside = git('diff', '--name-only', BASELINE, 'HEAD', '--', ':/', ':(exclude,top)Elpis_PyTorch').split('\n')
    return {'schema': 'elpis-r13-repository-conservation/1', 'baseline': BASELINE, 'head': git('rev-parse', 'HEAD'),
            'outside_elpis_pytorch_since_baseline': [p for p in outside if p],
            'approved_maintenance': list(CI_FILES),
            'unapproved_outside_changes': [p for p in outside if p and p not in CI_FILES],
            'remote_heads': {ref: sha for sha, ref in (line.split('\t') for line in git(
                'ls-remote', 'origin', 'refs/heads/main', 'refs/heads/pytorch-dev',
                'refs/heads/pytorch/claude-dev').split('\n') if line)},
            'q0': None if r is None else {'result': r['result'], 'checks': f"{r['checks_passed']}/{r['checks_total']}",
                                          'commit': r['git']['commit']},
            'exception_mechanism': 'qualification/suites/q0_conservation.py pins the SHA-256 of each approved file; '
                                   'any other change outside Elpis_PyTorch/, or a change to the approved content, '
                                   'fails q0'}


def authorized_maintenance() -> dict:
    stat = git('show', '--stat', '--format=%H%n%an%n%aI%n%s', CI_FIX)
    lines = stat.split('\n')
    return {'schema': 'elpis-r13-authorized-maintenance/1', 'commit': lines[0] if lines else CI_FIX,
            'date': lines[2] if len(lines) > 2 else None, 'subject': lines[3] if len(lines) > 3 else None,
            'authorized_by': 'the user (R12 CI maintenance, restated in the R13 assignment)',
            'files': {
                CI_FILES[0]: {'sha256': sha256(REPO / CI_FILES[0]), 'change':
                              'repository_surfaces classifies Elpis_PyTorch/ and directory_name_exemptions lists '
                              'its four directories that reuse reserved names'},
                CI_FILES[1]: {'sha256': sha256(REPO / CI_FILES[1]), 'change':
                              'the boundary test honors the declared exemptions, fails on stale ones, and has a '
                              'test that they stay narrow'}},
            'why': 'two boundary tests of the repository CI failed on the branch because of the Elpis_PyTorch tree',
            'ci_after': 'run 51474805505 on bf74d71 passed 16/16 (recorded in R12)',
            'scope': 'no other file outside Elpis_PyTorch/ changed'}


# ------------------------------------------------------------------ R13B
B_ARMS = (('compact cost 0', 'dense_small'), ('compact cost 0.03', 'compact_cost_0.03'),
          ('dense cost 0', 'dense'), ('dense cost 0.03', 'cost_0.03'),
          ('fixed direct', 'compact_fixed_direct'), ('fixed one hop', 'compact_fixed_one'),
          ('fixed two hops', 'compact_fixed_two'), ('random routing', 'compact_random_routes'),
          ('oracle routing (diagnostic)', 'compact_oracle_routes'))


def calibration_rows(runs: Runs, costs):
    rows = []
    for cost in costs:
        r = runs.get(f'compact_cost_{cost}', 1)
        if r is None:
            rows.append({'cost': cost, 'status': 'NOT_EXECUTED'})
            continue
        rows.append({'cost': cost, 'macro': macro(r), 'one_hop': acc(r, 'lookup1'), 'two_hop': acc(r, 'lookup2'),
                     'local_hops': local_hops(r), 'hops_per_position': r['rates']['hops_per_position'],
                     'executed_macs': executed_macs(r)})
    return rows


def selected_cost(rows):
    done = [x for x in rows if 'status' not in x]
    if len(done) < len(rows):
        return None
    local_ok = [x for x in done if x['local_hops'] is not None and x['local_hops'] <= 0.10]
    qualified = [x for x in local_ok if x['two_hop'] is not None and x['two_hop'] >= 0.70]
    if qualified:
        return sorted(qualified, key=lambda x: (-x['macro'], x['cost']))[0]['cost']
    if local_ok:
        return sorted(local_ok, key=lambda x: (-x['two_hop'], x['cost']))[0]['cost']
    return None


def economy(runs: Runs, declared: dict) -> dict:
    spec = declared['B_compact_economy']
    rows = calibration_rows(runs, spec['calibration']['costs'])
    cost = selected_cost(rows)
    arms = {}
    selected_label = 'compact_cost_0.03' if cost in (None, 0.03) else f'compact_cost_{cost}'
    if cost == 0.0:
        selected_label = 'dense_small'
    for title, label in B_ARMS + (('compact selected cost', selected_label),):
        r = runs.seeds(label)
        if not r:
            arms[title] = {'label': label, 'status': 'NOT_EXECUTED'}
            continue
        arms[title] = {
            'label': label, 'seeds': len(r), 'macro': seeds_of(r, macro),
            'accuracy': kinds_table(r), 'ce_macro': seeds_of(r, lambda x: mean(
                [x['held_out_pooled'][k]['ce'] for k in TRAINED_KINDS if k in x['held_out_pooled']])),
            'local_hops': seeds_of(r, local_hops),
            'hops_per_position': seeds_of(r, lambda x: x['rates']['hops_per_position']),
            'necessary_operation_recall': seeds_of(r, lambda x: round(1 - x['rates']['missing_hop_rate'], 4)),
            'unnecessary_operation_rate': seeds_of(r, lambda x: x['rates']['unnecessary_hop_rate']),
            'destination_accuracy': seeds_of(r, lambda x: x['rates']['destination_accuracy']),
            'executed_macs_per_position': seeds_of(r, executed_macs),
            'trainable_parameters': next(iter(r.values()))['parameters'].get('trainable'),
            'frozen_unchanged': all(x.get('frozen', {}).get('unchanged') for x in r.values())}
    reference, chosen = runs.seeds('dense_small'), runs.seeds(selected_label)
    verdicts = {}
    if cost is None and len([x for x in rows if 'status' not in x]) == len(rows):
        verdicts['selection'] = 'no cost meets local hops <= 0.10'
    ref_one = mean([acc(r, 'lookup1') for r in reference.values()])
    sel_one = mean([acc(r, 'lookup1') for r in chosen.values()]) if len(chosen) == len(SEEDS) else None
    verdicts['one_hop_preserved'] = gate(None if sel_one is None or ref_one is None else round(sel_one - ref_one, 4),
                                         -spec['gates']['one_hop_preserved']['at_least_reference_minus'])
    verdicts['two_hop_every_seed'] = all_seeds(chosen, lambda r: acc(r, 'lookup2'),
                                               spec['gates']['two_hop_every_seed']['min_each_seed'])
    verdicts['local_hops'] = gate(mean([local_hops(r) for r in chosen.values()]) if len(chosen) == len(SEEDS)
                                  else None, spec['gates']['local_hops']['max_hops_per_position_on_local'], False)
    ref_macs = mean([executed_macs(r) for r in reference.values()])
    sel_macs = mean([executed_macs(r) for r in chosen.values()]) if len(chosen) == len(SEEDS) else None
    reduction = None if not ref_macs or sel_macs is None else round(1 - sel_macs / ref_macs, 4)
    verdicts['executed_mac_reduction'] = gate(reduction, spec['gates']['executed_mac_reduction']
                                              ['min_fraction_of_reference'])
    verdicts['no_utilization_regression'] = regression(reference, chosen)
    profile = load_json(RUNS / 'profile.json')
    return {'schema': 'elpis-r13-compact-economy/1', 'calibration_seed_1': rows, 'selected_cost': cost,
            'selected_label': selected_label, 'arms': arms, 'mac_reduction': reduction, 'gates': verdicts,
            'causal_drops': regression_drops(chosen) if chosen else {},
            'cost_components': {'retrieval_hop_cost': cost, 'publication_cost': 0.0, 'refinement_cost':
                                'included in the hop cost (one refinement per retrieval)', 'stimulation_cost': 0.0,
                                'complete_executed_computation': 'executed_macs_per_position'},
            'serving_latency': None if profile is None else profile.get('latency'),
            'status': status(list(verdicts.values()))}


def regression_drops(chosen: dict) -> dict:
    return {f'{name}:{kind}': mean_complete(ablation_drop(r, name, kind) for r in chosen.values())
            for name, kind in (('harp', 'lookup1'), ('apra', 'lookup1'), ('temporal', 'temporal'))}


def regression(reference: dict, chosen: dict):
    if len(chosen) < len(SEEDS) or len(reference) < len(SEEDS):
        return 'NOT_EXECUTED'
    if not all(mean([acc(r, k) for r in chosen.values()]) >= mean([acc(r, k) for r in reference.values()]) - 0.02
               for k in ('local', 'temporal')):
        return 'FAIL'
    drops = regression_drops(chosen).values()
    if any(d is None for d in drops):
        return 'NOT_EXECUTED'
    return 'PASS' if all(d >= 0.25 for d in drops) else 'FAIL'


# ------------------------------------------------------------------ R13C (and the learned arm of R13F)
STIM_ARMS = ('stim_none', 'stim_evidence', 'stim_feedback', 'stim_both', 'stim_fixed', 'stim_random',
             'stim_oracle_timing', 'stim_no_recurrence', 'stim_internal')


def soft_gap(run, kind):
    """Probability-weighted accuracy minus serving (hard decision) accuracy."""
    entry = (run.get('held_out_pooled') or {}).get(kind) or {}
    if 'soft_accuracy' not in entry or 'accuracy' not in entry:
        return None
    return round(entry['soft_accuracy'] - entry['accuracy'], 4)


def soft_gaps(r: dict, kinds) -> dict:
    return {k: seeds_of(r, lambda x, k=k: soft_gap(x, k)) for k in kinds}


def final_route_probability(run):
    curve = run.get('training', {}).get('curve') or []
    return curve[-1].get('p_hop1') if curve else None


def arm_record(r: dict) -> dict:
    out = {'seeds': len(r), 'accuracy': kinds_table(r), 'macro': seeds_of(r, macro),
           'macro_with_mixed': seeds_of(r, lambda x: macro(x, kinds=TRAINED_KINDS))}
    out['soft_minus_hard'] = soft_gaps(r, ('local', 'lookup1', 'register', 'delayed'))
    out['final_route_probability'] = seeds_of(r, final_route_probability)
    names = sorted({n for x in r.values() for n in x.get('interventions', {})})
    out['interventions'] = {n: {k: seeds_of(r, lambda x, n=n, k=k: intervention_acc(x, n, k))
                                for k in ('local', 'lookup1', 'register', 'register_lookup', 'delayed')}
                            for n in names}
    horizons = sorted({h for x in r.values() for h in x.get('retention', {})}, key=int)
    out['retention'] = {h: seeds_of(r, lambda x, h=h: x.get('retention', {}).get(h)) for h in horizons}
    timing = sorted({t for x in r.values() for t in x.get('timing_variants', {})})
    out['timing_variants'] = {t: {k: seeds_of(r, lambda x, t=t, k=k: x['timing_variants'][t].get(k, {}).get('accuracy'))
                                  for k in ('register', 'register_lookup', 'delayed', 'local')} for t in timing}
    out['state_probe'] = {str(s): x.get('state_probe') for s, x in r.items() if x.get('state_probe')}
    out['by_family'] = {str(s): x.get('held_out') for s, x in r.items()}
    out['executed_macs_per_position'] = seeds_of(r, executed_macs)
    out['frozen_unchanged'] = all(x.get('frozen', {}).get('unchanged') for x in r.values())
    return out


def qualified_horizon(r: dict, threshold: float):
    if len(r) < len(SEEDS):
        return None
    best = 0
    for h in ('1', '4', '16', '64', '128'):
        if all(x.get('retention', {}).get(h, 0.0) >= threshold for x in r.values()):
            best = int(h)
        else:
            break
    return best


def stimulation(runs: Runs, declared: dict) -> dict:
    spec = declared['C_ersa_stimulation']
    threshold = declared['meaningful_accuracy']['register']
    arms = {name: arm_record(runs.seeds(name)) if runs.seeds(name) else {'status': 'NOT_EXECUTED'}
            for name in STIM_ARMS}
    both, none = runs.seeds('stim_both'), runs.seeds('stim_none')
    g = spec['gates']
    verdicts = {'recall_every_seed': all_seeds(both, lambda r: acc(r, 'register'), g['recall_every_seed']
                                               ['min_each_seed'])}
    complete = len(both) == len(SEEDS)
    for kind in g['recall_mean']['kinds']:
        verdicts[f'recall_mean_{kind}'] = gate(mean([acc(r, kind) for r in both.values()]) if complete else None,
                                               g['recall_mean']['min_mean'])
    gap = None
    if complete and len(none) == len(SEEDS):
        gap = round(mean([acc(r, 'register') for r in both.values()])
                    - mean([acc(r, 'register') for r in none.values()]), 4)
    verdicts['matched_control_gap'] = gate(gap, g['matched_control_gap']['min_gap_over_no_stimulation'])
    drop = mean_complete(ablation_drop(r, 'ersa_recurrence', 'register') for r in both.values()) if complete else None
    verdicts['recurrence_causal'] = gate(drop, g['recurrence_causal']['min_drop_under_ersa_recurrence'])
    changes = [ablation_drop(r, 'register', 'register') for r in both.values()]
    change = mean_complete(None if c is None else abs(c) for c in changes) if complete else None
    verdicts['register_not_the_carrier'] = gate(change, g['register_not_the_carrier']
                                                ['max_change_under_register_neutralization'], False)
    local = None
    if complete and len(none) == len(SEEDS):
        local = round(mean([acc(r, 'local') for r in both.values()]) - mean([acc(r, 'local') for r in none.values()]),
                      4)
    verdicts['local_regression'] = gate(local, -g['local_regression']['at_least_no_stimulation_minus'])
    protected = [x.get('state_probe', {}).get('forced_stimulation_256', {}).get('protected_columns_unchanged')
                 for name in ('stim_evidence', 'stim_feedback', 'stim_both', 'stim_internal')
                 for x in runs.seeds(name).values()]
    verdicts['protected_columns'] = 'NOT_EXECUTED' if not protected else ('PASS' if all(protected) else 'FAIL')
    horizons = {name: qualified_horizon(runs.seeds(name), threshold) for name in
                ('stim_evidence', 'stim_feedback', 'stim_both', 'stim_internal') if runs.seeds(name)}
    return {'schema': 'elpis-r13-ersa-stimulation/1', 'configuration_under_test': 'stim_both', 'arms': arms,
            'matched_control_gap': gap, 'recurrence_drop': drop, 'register_neutralization_change': change,
            'qualified_retention_horizon': horizons, 'gates': verdicts, 'status': status(list(verdicts.values()))}


def internal_evolution_learned(runs: Runs, declared: dict) -> dict:
    spec = declared['F_independent_evolution']['learned_gates']
    r = runs.seeds('stim_internal')
    complete = len(r) == len(SEEDS)
    verdicts = {'register_every_seed': all_seeds(r, lambda x: acc(x, 'register'),
                                                 spec['register_every_seed']['min_each_seed'])}
    drop = mean_complete(ablation_drop(x, 'relation:orient.evolve', 'register') for x in r.values()) if complete else None
    verdicts['transition_causal'] = gate(drop, spec['transition_causal']['min_drop'])
    out = {'arm': 'stim_internal', **evolution_arm(r), 'transition_drop': drop, 'gates': verdicts,
           'status': status(list(verdicts.values()))}
    followup = runs.seeds('stim_internal_feedback')
    if followup:
        out['post_hoc_feedback_only'] = {'arm': 'stim_internal_feedback',
                                         'note': 'added after the gate arms showed the soft route-weight leak of '
                                                 'observe.stimulate; reported, not a gate arm',
                                         **evolution_arm(followup)}
    return out


def evolution_arm(r: dict) -> dict:
    if not r:
        return {'register': None}
    drop = lambda name: seeds_of(r, lambda x: ablation_drop(x, name, 'register'))  # noqa: E731
    return {'register': seeds_of(r, lambda x: acc(x, 'register')), 'local': seeds_of(r, lambda x: acc(x, 'local')),
            'soft_minus_hard_local': seeds_of(r, lambda x: soft_gap(x, 'local')),
            'register_drop_under_orient_evolve': drop('relation:orient.evolve'),
            'register_drop_under_ersa_recurrence': drop('ersa_recurrence'),
            'retention': {h: seeds_of(r, lambda x, h=h: x.get('retention', {}).get(h))
                          for h in ('1', '4', '16', '64', '128')}}


# ------------------------------------------------------------------ R13D
CREDIT_ARMS = ('credit_baseline', 'credit_oracle_writes', 'credit_fixed_writes', 'credit_random_writes',
               'credit_counterfactual', 'credit_retention')


def recall_mean(run):
    return macro(run, kinds=RECALL)


def temporal_credit(runs: Runs, declared: dict) -> dict:
    spec = declared['D_temporal_credit']['gates']
    arms = {name: arm_record(runs.seeds(name)) | {'recall_mean': seeds_of(runs.seeds(name), recall_mean)}
            if runs.seeds(name) else {'status': 'NOT_EXECUTED'} for name in CREDIT_ARMS}
    candidates = {n: mean([recall_mean(r) for r in runs.seeds(n).values()]) for n in
                  ('credit_counterfactual', 'credit_retention') if len(runs.seeds(n)) == len(SEEDS)}
    selected = max(candidates, key=candidates.get) if len(candidates) == 2 else None
    chosen = runs.seeds(selected) if selected else {}
    verdicts = {}
    for kind in spec['recall_kinds']['kinds']:
        verdicts[f'recall_{kind}'] = gate(mean([acc(r, kind) for r in chosen.values()]) if chosen else None,
                                          spec['recall_kinds']['min_mean'])
    gains = {}
    for other in ('credit_fixed_writes', 'credit_random_writes'):
        o = runs.seeds(other)
        if chosen and len(o) == len(SEEDS):
            gains[other] = round(candidates[selected] - mean([recall_mean(r) for r in o.values()]), 4)
    verdicts['better_than_fixed_and_random'] = gate(min(gains.values()) if len(gains) == 2 else None,
                                                    spec['better_than_fixed_and_random']['min_gain_over_each'])
    for h in ('64', '128'):
        verdicts[f'held_out_retention_{h}'] = gate(mean([r.get('retention', {}).get(h) for r in chosen.values()])
                                                   if chosen else None, spec['held_out_retention']['min_mean'])
    interventions = ['register'] + (['relation:state.copy'] if selected == 'credit_retention' else [])
    drops = {}
    for name in interventions:
        if chosen:
            drops[name] = mean_complete(mean_complete(ablation_drop(r, name, k) for k in RECALL
                                                      if intervention_acc(r, name, k) is not None)
                                        for r in chosen.values())
    known = [d for d in drops.values() if d is not None]
    verdicts['causal_retention'] = gate(max(known) if known and len(known) == len(drops) else None,
                                        spec['causal_retention']['min_drop_recall_mean'])
    baseline = runs.seeds('credit_baseline')
    local = None
    if chosen and len(baseline) == len(SEEDS):
        local = round(mean([acc(r, 'local') for r in chosen.values()])
                      - mean([acc(r, 'local') for r in baseline.values()]), 4)
    verdicts['local_regression'] = gate(local, -spec['local_regression']['at_least_baseline_minus'])
    suite = receipt('R13', 'q13_extension')
    causal = None if suite is None else all(c['ok'] for c in suite['checks'] if 'no future information' in c['check'])
    verdicts['no_future_information'] = 'NOT_EXECUTED' if causal is None else ('PASS' if causal else 'FAIL')
    bounded = [] if suite is None else [c['ok'] for c in suite['checks'] if 'keep a fixed size' in c['check']]
    verdicts['bounded_state'] = 'NOT_EXECUTED' if not bounded else ('PASS' if all(bounded) else 'FAIL')
    return {'schema': 'elpis-r13-temporal-credit/1', 'selected_mechanism': selected, 'selection_scores': candidates,
            'arms': arms, 'gains_over_controls': gains, 'causal_drops': drops, 'gates': verdicts,
            'decomposition': {
                'what': 'arms with oracle write timing learn the published content; retention arms keep byte operands',
                'when': 'oracle timing against learned timing', 'where': 'register (vector) against operand register',
                'recall_when': 'recall is read every position (state.recall), no recall gate',
                'influence': 'register intervention and state.copy ablation'},
            'memory_ownership': {'register_vector': 'compact relational publication register',
                                 'operands': 'retained byte identities (and values) in the register',
                                 'ersa': 'recurrent state, written by stimulation (R13C)',
                                 'harp': 'resident evidence, unchanged', 'apra': 'per position hypothesis only'},
            'status': status(list(verdicts.values()))}


# ------------------------------------------------------------------ R13E
RETRIEVAL_ARMS = ('retrieval_learned_query', 'retrieval_operand', 'retrieval_gold_pages')


def variant_acc(run, variant, kind):
    return run.get('variants', {}).get(variant, {}).get('kinds', {}).get(kind, {}).get('accuracy')


def variant_intervention_acc(run, variant, name, kind):
    return run.get('variant_interventions', {}).get(variant, {}).get(name, {}).get(kind, {}).get('accuracy')


def retrieval(runs: Runs, declared: dict) -> dict:
    spec = declared['E_generalizable_retrieval']['gates']
    arms = {}
    for name in RETRIEVAL_ARMS:
        r = runs.seeds(name)
        if not r:
            arms[name] = {'status': 'NOT_EXECUTED'}
            continue
        variants = sorted({v for x in r.values() for v in x.get('variants', {})})
        arms[name] = {'familiar': kinds_table(r), 'soft_minus_hard': soft_gaps(r, ('local', 'operand1', 'operand2')),
                      'variants': {v: {k: seeds_of(r, lambda x, v=v, k=k: variant_acc(x, v, k))
                                       for k in ('operand1', 'operand2')} for v in variants},
                      'interventions': {n: {k: seeds_of(r, lambda x, n=n, k=k: intervention_acc(x, n, k))
                                            for k in ('operand1', 'operand2')}
                                        for n in sorted({n for x in r.values() for n in x.get('interventions', {})})},
                      'unseen_interventions': {
                          n: {k: seeds_of(r, lambda x, n=n, k=k: variant_intervention_acc(x, 'unseen', n, k))
                              for k in ('operand1', 'operand2')}
                          for n in sorted({n for x in r.values()
                                           for n in x.get('variant_interventions', {}).get('unseen', {})})},
                      'query_rank': {str(s): x.get('rank') for s, x in r.items()},
                      'key_collisions': {str(s): x.get('key_collisions') for s, x in r.items()},
                      'frozen_unchanged': all(x.get('frozen', {}).get('unchanged') for x in r.values())}
    op = runs.seeds('retrieval_operand')
    complete = len(op) == len(SEEDS)
    verdicts = {'unseen_one_hop_every_seed': all_seeds(op, lambda r: variant_acc(r, 'unseen', 'operand1'),
                                                       spec['unseen_one_hop_every_seed']['min_each_seed'])}
    verdicts['unseen_two_hop_mean'] = gate(mean([variant_acc(r, 'unseen', 'operand2') for r in op.values()])
                                           if complete else None, spec['unseen_two_hop_mean']['min_mean'])
    gap = mean([variant_acc(r, 'unseen', 'operand1') - acc(r, 'operand1') for r in op.values()]) if complete else None
    verdicts['familiarity_gap'] = gate(gap, -0.10)
    verdicts['distractor_robustness'] = gate(
        mean([variant_acc(r, 'unseen_distractors', 'operand1') for r in op.values()]) if complete else None,
        spec['distractor_robustness']['min_mean'])
    drop = None
    if complete and all(variant_intervention_acc(r, 'unseen', 'harp', 'operand1') is not None for r in op.values()):
        drop = mean([variant_acc(r, 'unseen', 'operand1')
                     - variant_intervention_acc(r, 'unseen', 'harp', 'operand1') for r in op.values()])
    verdicts['causal_harp'] = gate(drop, spec['causal_harp']['min_drop'])
    beyond = None
    if complete:
        beyond = min(mean([variant_acc(r, v, 'operand1') - variant_acc(r, 'unseen', 'operand1') for r in op.values()])
                     for v in ('unseen_80_pages', 'unseen_256_pages'))
    verdicts['beyond_candidate_cap'] = gate(beyond, -0.05)
    novel = novel_keys(arms)
    return {'schema': 'elpis-r13-generalizable-retrieval/1', 'arms': arms, 'familiarity_gap': gap,
            'harp_drop': drop, 'beyond_cap_change': beyond, 'gates': verdicts,
            'novel_bytes_post_hoc': novel, 'failure_mechanism': retrieval_mechanism(arms, novel),
            'candidate_cap': {'origin': 'CANDIDATE_CAP = 64 in the conserved carrier read: an intentional fail-'
                                        'closed admission bound of the predecessor, not a coverage limit of the '
                                        'keys', 'successor': 'read_bounded ranks every same-cue candidate exactly '
                              'up to a configured limit and fails closed above it (tested at 216 candidates)'},
            'status': status(list(verdicts.values()))}


def novel_keys(arms: dict) -> dict | None:
    """tools/r13_novel_keys.py: identities of byte values never seen in training (post hoc, not a gate)."""
    path = RUNS / 'novel_keys.json'
    if not path.is_file():
        return None
    data = load_json(path)
    by_arm: dict = {}
    for r in data['runs']:
        by_arm.setdefault(r['arm'], {})[r['seed']] = r
    out, reproduced = {}, []
    for name, seeds in by_arm.items():
        out[name] = {v: {k: seeds_of(seeds, lambda r, v=v, k=k: r['variants'][v].get(k))
                         for k in ('operand1', 'operand2')} for v in ('novel', 'novel_length1')}
        out[name]['interventions_novel'] = {
            n: {k: seeds_of(seeds, lambda r, n=n, k=k: r['interventions']['novel'][n].get(k))
                for k in ('operand1', 'operand2')}
            for n in sorted({n for r in seeds.values() for n in r['interventions']['novel']})}
        study = arms.get(name, {}).get('variants', {}).get('unseen', {})
        reproduced += [r['variants']['unseen'][k] == study.get(k, {}).get('per_seed', {}).get(str(s))
                       for s, r in seeds.items() for k in ('operand1', 'operand2')]
    return {'symbols': data['symbols'], 'collisions_length_1_2': data['collisions_length_1_2'],
            'study_unseen_reproduced_exactly': bool(reproduced) and all(reproduced), 'arms': out,
            'selection': data.get('selection', []),
            'source': 'runs/novel_keys.json', 'git': data['git']}


def retrieval_mechanism(arms: dict, novel: dict | None) -> str:
    """R12's unseen-key failure, stated from the measurements."""
    learned = arms.get('retrieval_learned_query', {}).get('variants', {}).get('unseen', {})
    if novel is None or not learned:
        return 'not measured'
    fresh = novel['arms']['retrieval_learned_query']['novel']['operand1']['mean']
    lookup = novel['arms']['retrieval_operand']['novel']
    return (f"R12's learned query is a linear map of h onto frozen page keys. It still works on new strings of "
            f"letters seen in training ({learned['operand1']['mean']:.2f} one hop) and fails on bytes never seen "
            f"({fresh:.2f}; chance 0.06), which is R12's unseen-key failure. The operand lookup builds the query "
            f"from the operand bytes with the frozen page encoder: on never-seen bytes it reaches "
            f"{lookup['operand1']['mean']:.2f} one hop and {lookup['operand2']['mean']:.2f} two hops.")


# ------------------------------------------------------------------ R13G
COMPOSE_ARMS = ('compose_learned', 'compose_predefined_plans', 'compose_fixed_sequence', 'compose_random_selection',
                'compose_no_faculty_access')
COMPOSE_KINDS = ('recall_lookup', 'recall_chain', 'update', 'operand2')


def holdouts() -> dict | None:
    """``tools/r13_holdouts.py``: never-trained register_chain and doubled horizons (not a gate)."""
    data = load_json(RUNS / 'holdouts.json')
    if data is None:
        return None
    arms: dict = {}
    for r in data['runs']:
        arms.setdefault(r['arm'], {})[r['seed']] = r
    out = {arm: {'recall_chain': seeds_of(seeds, lambda r: r['recall_chain']),
                 **{f'{variant}:{kind}': seeds_of(seeds, lambda r, v=variant, k=kind: r['variants'][v].get(k))
                    for variant in ('register_chain', 'horizon_2x')
                    for kind in sorted({k for r in seeds.values() for k in r['variants'][variant]})}}
           for arm, seeds in arms.items()}
    return {'trained_length': data['trained_length'], 'arms': out,
            'reproduced_and_frozen': all(r['reproduced'] and r['frozen_unchanged'] for r in data['runs'])}


def resident_evidence(runs: Runs) -> dict | None:
    """``tools/r13_no_evidence.py``: every resident read returns no page (not a gate). The ``harp`` ablation
    zeroes only the retrieved code, so retention (value bytes read through the page index) survives it."""
    data = load_json(RUNS / 'no_evidence.json')
    if data is None:
        return None
    kinds = COMPOSE_KINDS + ('local', 'register', 'temporal')
    evaluated, control = {}, {}
    for r in data['runs']:
        if 'error' in r:
            continue
        (control if r['kind'] == 'train' else evaluated.setdefault(r['arm'], {}))[r['seed']] = r
    out = {arm: {k: {'intact': seeds_of(seeds, lambda r, k=k: r['intact'].get(k)),
                     'removed': seeds_of(seeds, lambda r, k=k: r['removed'].get(k))} for k in kinds}
           for arm, seeds in evaluated.items()}
    learned = runs.seeds('compose_learned')
    return {'arms': out,
            'control_without_resident_evidence': {k: seeds_of(control, lambda r, k=k: r['held_out'].get(k))
                                                  for k in kinds} if control else None,
            'learned_composition_mean': mean_complete(macro(r, kinds=COMPOSE_KINDS) for r in learned.values()),
            'control_composition_mean': mean_complete(None if any(r['held_out'].get(k) is None for k in COMPOSE_KINDS)
                                                      else statistics.fmean(r['held_out'][k] for k in COMPOSE_KINDS)
                                                      for r in control.values()) if control else None,
            'errors': [r.get('name') for r in data['runs'] if 'error' in r]}


def composition(runs: Runs, declared: dict) -> dict:
    spec = declared['G_compositional']['gates']
    arms = {}
    for name in COMPOSE_ARMS:
        r = runs.seeds(name)
        if not r:
            arms[name] = {'status': 'NOT_EXECUTED'}
            continue
        arms[name] = {'accuracy': kinds_table(r), 'composition_mean': seeds_of(r, lambda x: macro(x, kinds=COMPOSE_KINDS)),
                      'soft_minus_hard': soft_gaps(r, COMPOSE_KINDS + ('local', 'register')),
                      'unseen': {k: seeds_of(r, lambda x, k=k: variant_acc(x, 'unseen', k))
                                 for k in ('recall_lookup', 'recall_chain', 'update', 'operand1')},
                      'interventions': {n: {k: seeds_of(r, lambda x, n=n, k=k: intervention_acc(x, n, k))
                                            for k in COMPOSE_KINDS + ('local', 'register', 'temporal')}
                                        for n in sorted({n for x in r.values() for n in x.get('interventions', {})})},
                      'route_controls': {str(s): x.get('route_controls') for s, x in r.items()},
                      'frozen_unchanged': all(x.get('frozen', {}).get('unchanged') for x in r.values())}
    learned = runs.seeds('compose_learned')
    complete = len(learned) == len(SEEDS)
    verdicts = {'held_out_composition_mean': gate(mean([acc(r, 'recall_chain') for r in learned.values()])
                                                  if complete else None, spec['held_out_composition_mean']['min_mean'])}
    for kind in spec['trained_compositions_mean']['kinds']:
        verdicts[f'trained_{kind}'] = gate(mean([acc(r, kind) for r in learned.values()]) if complete else None,
                                           spec['trained_compositions_mean']['min_mean'])
    for other, key in (('compose_predefined_plans', 'min_gain_over_predefined'),
                       ('compose_random_selection', 'min_gain_over_random')):
        o = runs.seeds(other)
        gain = None
        if complete and len(o) == len(SEEDS):
            gain = round(mean([macro(r, kinds=COMPOSE_KINDS) for r in learned.values()])
                         - mean([macro(r, kinds=COMPOSE_KINDS) for r in o.values()]), 4)
        verdicts[f'better_than_{other}'] = gate(gain, spec['better_than_predefined_and_random'][key])
    causal = {}
    for name in spec['faculty_causality']['interventions']:
        causal[name] = mean_complete(mean_complete(ablation_drop(r, name, k) for k in COMPOSE_KINDS)
                                     for r in learned.values()) if complete else None
        verdicts[f'causal_{name}'] = gate(causal[name], spec['faculty_causality']['min_drop_on_composition_kinds'])
    for kind in spec['unseen_identities']['kinds']:
        verdicts[f'unseen_{kind}'] = gate(mean([variant_acc(r, 'unseen', kind) for r in learned.values()])
                                          if complete else None, spec['unseen_identities']['min_mean'])
    return {'schema': 'elpis-r13-compositional-reasoning/1', 'arms': arms, 'gates': verdicts, 'causal_drops': causal,
            'oracle': 'compose_learned route_controls oracle (oracle routes, writes and gold pages)',
            'holdouts': 'gated: recall_chain (never trained) and unseen identities. Post hoc: register_chain (never '
                        'trained) and horizons twice the trained length. Not measured: chains longer than two hops, '
                        'unseen task mixtures, changed evidence order',
            'holdouts_post_hoc': holdouts(), 'resident_evidence_post_hoc': resident_evidence(runs),
            'ablation_note': 'the harp ablation zeroes the retrieved code only; retention reads value bytes through '
                             'the page index, so the harp gate and the no-faculty control keep that access. See '
                             'resident_evidence_post_hoc',
            'status': status(list(verdicts.values()))}


# ------------------------------------------------------------------ ablation reference
CAUSAL = (('B compact economy', economy, ('no_utilization_regression',), 'causal_drops'),
          ('C ERSA stimulation', stimulation, ('recurrence_causal',), 'recurrence_drop'),
          ('C ERSA stimulation', stimulation, ('register_not_the_carrier',), 'register_neutralization_change'),
          ('D temporal credit', temporal_credit, ('causal_retention',), 'causal_drops'),
          ('F independent evolution', internal_evolution_learned, ('transition_causal',), 'transition_drop'),
          ('G compositional reasoning', composition, ('causal_harp', 'causal_apra'), 'causal_drops'))


def ablation_reference(declared: dict) -> dict:
    """Every causal gate computed against the ablations' own episodes and, for comparison, against the four-batch
    held-out accuracy (as the report first did). The verdict uses the same episodes."""
    both = {reference: Runs(reference) for reference in ('same_episodes', 'full_held_out')}
    computed = {(reference, fn): fn(both[reference], declared) for reference in both for _, fn, _, _ in CAUSAL}
    rows = []
    for phase, fn, names, key in CAUSAL:
        for gate_name in names:
            row = {'phase': phase, 'gate': gate_name}
            for reference in both:
                result = computed[reference, fn]
                value = result.get(key)
                if key == 'causal_drops' and gate_name.startswith('causal_') and fn is composition:
                    value = value.get(gate_name.removeprefix('causal_')) if value else None
                row[reference] = {'value': value, 'verdict': result.get('gates', {}).get(gate_name)}
            row['verdict_changed'] = row['same_episodes']['verdict'] != row['full_held_out']['verdict']
            rows.append(row)
    return {'schema': 'elpis-r13-ablation-reference/1',
            'what': 'ablations ran on the first two held-out batches; the unablated reference must use the same two',
            'gates': {f"{r['phase'][0]}:{r['gate']}": r['same_episodes']['verdict'] for r in rows},
            'comparison': rows}


# ------------------------------------------------------------------ R13H
def compatibility(runs: Runs, declared: dict) -> dict:
    diag = load_json(RUNS / 'diagnostics.json')
    arms = {}
    for label, condition in (('compat_plain', 'pretrained'), ('compat_calibrated', 'pretrained'),
                             ('compat_calibrated_random', 'random')):
        r = runs.seeds(label, condition)
        arms[label] = {'status': 'NOT_EXECUTED'} if not r else {
            'macro': seeds_of(r, macro), 'accuracy': kinds_table(r),
            'cap_activation': {str(s): x.get('cap_activation') for s, x in r.items()},
            'frozen_unchanged': all(x.get('frozen', {}).get('unchanged') for x in r.values())}
    plain, calibrated = runs.seeds('compat_plain', 'pretrained'), runs.seeds('compat_calibrated', 'pretrained')
    random_calibrated = runs.seeds('compat_calibrated_random', 'random')
    random_plain = runs.seeds(runs_label_for_cost(runs), 'random')
    gain = None
    if len(plain) == len(SEEDS) and len(calibrated) == len(SEEDS):
        gain = round(mean([macro(r) for r in calibrated.values()]) - mean([macro(r) for r in plain.values()]), 4)
    harm = None
    shared = [s for s in random_calibrated if s in random_plain]
    if shared:
        harm = round(mean([macro(random_calibrated[s]) - macro(random_plain[s]) for s in shared]), 4)
    supported = None if gain is None or harm is None else gain >= 0.05 and abs(harm) <= 0.02
    random_macro = seeds_of(random_plain, macro) if random_plain else None
    geometry = {}
    for label in ('geometry_zero_code', 'geometry_synthetic_code'):
        r = runs.seeds(label)
        geometry[label] = {'status': 'NOT_EXECUTED'} if not r else {
            'accuracy': {k: seeds_of(r, lambda x, k=k: acc(x, k)) for k in ('temporal', 'geometric', 'local')},
            'interventions': {n: {k: seeds_of(r, lambda x, n=n, k=k: intervention_acc(x, n, k))
                                  for k in ('temporal', 'geometric')} for n in ('geometry', 'temporal')},
            'synthetic_tower': label == 'geometry_synthetic_code',
            'frozen_unchanged': all(x.get('frozen', {}).get('unchanged') for x in r.values())}
    return {'schema': 'elpis-r13-frozen-compatibility/1', 'diagnostics': None if diag is None else diag['runs'],
            'geometry_fixture': geometry,
            'arms': arms, 'random_frozen_macro': random_macro, 'calibration_gain': gain,
            'calibration_random_change': harm,
            'correction_supported': supported,
            'criterion': 'predeclared: pretrained gain >= 0.05 and the random calibrated macro within 0.02 '
                         '(both directions) of the plain random macro of the same seed',
            'status': 'HOLD' if diag is None or gain is None else 'PASS'}


def runs_label_for_cost(runs: Runs) -> str:
    cost = selected_cost(calibration_rows(runs, gates()['B_compact_economy']['calibration']['costs']))
    if cost == 0.0:
        return 'dense_small'
    return 'compact_cost_0.03' if cost in (None, 0.03) else f'compact_cost_{cost}'


# ------------------------------------------------------------------ R13I, R13J
def execution(_runs: Runs) -> dict:
    profile = load_json(RUNS / 'profile.json')
    if profile is None:
        return {'status': 'HOLD', 'reason': 'profile not executed'}
    one = profile['latency'][0]
    targets = profile['targets_us']
    measured = {}
    for key, arm, variant in (('core_direct', 'core_direct', 'specialized'),
                              ('relational_direct', 'forced_direct', 'specialized'),
                              ('one_hop', 'forced_one_hop', 'specialized'),
                              ('two_hop', 'forced_two_hop', 'specialized'),
                              ('adaptive', 'adaptive', 'specialized')):
        entry = one.get(arm, {}).get(variant)
        eager = one.get(arm, {}).get('eager')
        if entry:
            measured[key] = {'p50_us': entry['p50_us'], 'p99_us': entry['p99_us'],
                             'eager_p50_us': eager and eager['p50_us'], 'eager_p99_us': eager and eager['p99_us'],
                             'speedup_over_eager': eager and round(eager['p50_us'] / entry['p50_us'], 2),
                             'r12_reported_us': profile['r12_reported_us'].get(key)}
    verdicts = {
        'core_direct_p50': gate(measured.get('core_direct', {}).get('p50_us'), targets['core_direct_p50'], False),
        'core_direct_p99': gate(measured.get('core_direct', {}).get('p99_us'), targets['core_direct_p99'], False),
        'relational_direct_p50': gate(measured.get('relational_direct', {}).get('p50_us'),
                                      targets['relational_direct_p50'], False),
        'relational_direct_p99': gate(measured.get('relational_direct', {}).get('p99_us'),
                                      targets['relational_direct_p99'], False),
        'one_hop_2x': gate(measured.get('one_hop', {}).get('speedup_over_eager'), targets['one_hop_speedup']),
        'two_hop_2x': gate(measured.get('two_hop', {}).get('speedup_over_eager'), targets['two_hop_speedup']),
        'complete_byte_below_1ms': gate(measured.get('adaptive', {}).get('p50_us'),
                                        targets['complete_relational_stretch'], False)}
    return {'schema': 'elpis-r13-runtime-performance/1', 'environment': profile['environment'],
            'threads_1': one, 'threads_4': profile['latency'][1], 'measured': measured, 'gates': verdicts,
            'note': 'speedups compare the traced kernels with the eager R12 execution path measured in the same run. '
                    'R12 published numbers (same VM image, earlier) are lower than those eager paths now, the '
                    'unchanged core included, so they are listed for reference only',
            'status': status(list(verdicts.values()))}


def execution_files(runs: Runs) -> tuple:
    perf = execution(runs)
    profile = load_json(RUNS / 'profile.json') or {}
    ext = receipt('R13', 'q13_extension') or {}
    traced = [c for c in ext.get('checks', []) if 'traced' in c['check']]
    prof = {'schema': 'elpis-r13-execution-profile/1', 'kernels_two_hop': profile.get('kernels_two_hop'),
            'components_two_hop': profile.get('components_two_hop'),
            'components_stimulated': profile.get('components_stimulated'),
            'internal_events': profile.get('internal_events'), 'operand_lookups': profile.get('operand_lookups'),
            'profile_two_hop': profile.get('profile_two_hop'), 'environment': profile.get('environment'),
            'git': profile.get('git')}
    native = {'schema': 'elpis-r13-native-specialization/1',
              'specialization': 'TorchScript traces of the relational kernels, taken inside the per-item exact mode '
                                '(same operators, no Python dispatch); inference only; training uses the eager forward',
              'native_cpp_operators': 'none added: the profile shows Python dispatch and many small operators '
                                      'rather than one dominant kernel', 'native_autograd': 'not applicable',
              'checks': [{'check': c['check'], 'ok': c['ok']} for c in traced],
              'verdict': None if not traced else all(c['ok'] for c in traced)}
    compact = {'schema': 'elpis-r13-compact-evidence/1', 'bounded_read': profile.get('bounded_read'),
               'r12_compact_evidence': load_json(R12 / 'compact_evidence.json'),
               'note': 'R13 adds no derived evidence structure; the bounded read ranks the existing keys'}
    device = {'schema': 'elpis-r13-device-readiness/1', 'cuda_available': (profile.get('environment') or {})
              .get('torch_cuda_available'), 'status': 'BLOCKED', 'reason': 'no CUDA device in this environment; no '
              'CUDA performance or parity is claimed', 'device_compatible_code': [
                  'relational kernels and calibration use device-free torch operators',
                  'operand encoder and window spans build CPU tensors (would need device placement)',
                  'traced graphs are keyed by weight generation and are rebuilt per device']}
    return prof, native, compact, device, perf


def swarm() -> dict:
    data = load_json(RUNS / 'swarm.json')
    if data is None:
        return {'status': 'HOLD', 'reason': 'swarm benchmark not executed'}
    for cell in data.get('cells', []):
        levels = [(r['active'], r['aggregate_actions_per_second'], r['completion']['p99_us'])
                  for r in cell.get('levels', [])]
        if not levels:
            continue
        best = max(rate for _, rate, _ in levels)
        cell['pareto_active'] = [a for a, rate, p99 in levels          # no level is both faster and lower-p99
                                 if not any(r2 >= rate and p2 <= p99 and (r2, p2) != (rate, p99)
                                            for _, r2, p2 in levels)]
        cell['saturation'] = {'max_actions_per_second': best,
                              'smallest_active_within_5_percent': min(a for a, rate, _ in levels
                                                                      if rate >= 0.95 * best)}
    return data


def qualification_matrix() -> dict:
    summary = load_json(ROOT / 'evidence' / 'summary.json')
    if summary is None:
        return {'status': 'HOLD', 'reason': 'no full qualification summary'}
    return {'schema': 'elpis-r13-qualification-matrix/1', 'git': summary.get('git'),
            'checks_passed': summary.get('checks_passed'), 'checks_total': summary.get('checks_total'),
            'blocked_gates': summary.get('blocked_gates'), 'failed_suites': summary.get('failed'),
            'suites': summary.get('suites')}


def ownership(runs: Runs) -> dict:
    """Trainable parameters by faculty for the selected configurations, from the run records."""
    out = {'schema': 'elpis-r13-parameter-ownership/1', 'shared_by_every_drone': True, 'per_drone_parameters': 0,
           'configurations': {}}
    for label in ('dense_small', runs_label_for_cost(runs), 'stim_feedback', 'stim_both', 'credit_retention',
                  'retrieval_operand', 'compose_learned'):
        r = runs.seeds(label)
        if not r:
            continue
        record = next(iter(r.values()))
        out['configurations'][label] = {
            'by_faculty': record['parameters'].get('by_faculty'), 'trainable': record['parameters'].get('trainable'),
            'total': record['parameters'].get('total'), 'frozen': record.get('frozen', {}).get('frozen_parameters'),
            'optimizer_owns': 'tower.relational only'}
    return out


# ------------------------------------------------------------------ RESULTS.md
def fmt(value, digits=3):
    if value is None:
        return '-'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def table(header: list, rows: list) -> str:
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(lines + ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows])


def seed_cells(entry: dict | None) -> str:
    if not entry or entry.get('mean') is None:
        return '-'
    return f"{entry['mean']:.3f} (" + ', '.join(fmt(v, 2) for v in entry['per_seed'].values()) + ')'


def kind_cells(arm: dict, kinds) -> list:
    accuracy = arm.get('accuracy', {})
    return [seed_cells(accuracy.get(k)) for k in kinds]


def results_markdown(out: dict, evolution: dict) -> str:
    parts = ['# R13 results: relational state evolution and temporal credit',
             'Generated by `tools/r13_report.py` from `evidence/R13/runs/`, the q13 receipts and git. Held-out '
             'accuracy with hard serving decisions; "mean (per seed 40001, 7, 123)". Gates were committed before '
             'the runs they judge (`predeclared_gates.json`). CPU only, synthetic fixtures: nothing here '
             'establishes the reasoning of a pretrained Tower or any production property.']
    findings = R13 / 'FINDINGS.md'
    if findings.is_file():
        parts.append(findings.read_text().strip())
    gate_rows = []
    for name, label in (('compact_computational_economy.json', 'B compact economy'),
                        ('ersa_relational_stimulation.json', 'C ERSA stimulation'),
                        ('temporal_credit_assignment.json', 'D temporal credit'),
                        ('generalizable_retrieval.json', 'E generalizable retrieval'),
                        ('compositional_relational_reasoning.json', 'G compositional reasoning'),
                        ('runtime_performance.json', 'I runtime')):
        value = out.get(name, {})
        for gate_name, verdict in value.get('gates', {}).items():
            gate_rows.append([label, gate_name, verdict])
    gate_rows += [['F independent evolution (learned)', name, verdict]
                  for name, verdict in evolution.get('gates', {}).items()]
    parts += ['## Gate verdicts', table(['phase', 'gate', 'verdict'], gate_rows)]
    comparison = out.get('ablation_reference.json', {}).get('comparison', [])
    rows = [[r['phase'], r['gate'], json.dumps(r['same_episodes']['value']), r['same_episodes']['verdict'],
             json.dumps(r['full_held_out']['value']), r['full_held_out']['verdict']] for r in comparison]
    if rows:
        parts += ['Causal gates compare each ablation with the unablated run on the same two held-out batches. The '
                  'report first compared them with the four-batch accuracy, which mixes samples; both are shown.',
                  table(['phase', 'gate', 'same two batches', 'verdict', 'four batches', 'verdict'], rows)]

    b = out.get('compact_computational_economy.json', {})
    rows = [[fmt(r['cost'], 3), fmt(r.get('macro')), fmt(r.get('one_hop')), fmt(r.get('two_hop')),
             fmt(r.get('local_hops')), fmt(r.get('executed_macs'), 0)] for r in b.get('calibration_seed_1', [])]
    parts += [f"## B: compact economy (selected hop cost {b.get('selected_cost')})",
              '### Calibration (seed 1)',
              table(['cost', 'macro', 'one-hop', 'two-hop', 'local hops', 'MACs'], rows), '### Arms']
    rows = []
    for title, arm in b.get('arms', {}).items():
        if 'macro' not in arm:
            continue
        rows.append([title, seed_cells(arm['macro']), *kind_cells(arm, ('lookup1', 'lookup2', 'local', 'register')),
                     seed_cells(arm['local_hops']), fmt(arm['executed_macs_per_position']['mean'], 0)])
    parts.append(table(['arm', 'macro', 'one-hop', 'two-hop', 'local', 'register', 'local hops', 'MACs'], rows))

    c = out.get('ersa_relational_stimulation.json', {})
    kinds = ('register', 'register_lookup', 'delayed', 'local', 'lookup1')
    rows = [[name, *kind_cells(arm, kinds)] for name, arm in c.get('arms', {}).items() if 'accuracy' in arm]
    parts += ['## C: ERSA stimulation', table(['arm', *kinds], rows)]
    rows = [[name, *[seed_cells(arm['retention'].get(h)) for h in ('1', '4', '16', '64', '128')]]
            for name, arm in c.get('arms', {}).items() if arm.get('retention')]
    if rows:
        parts += ['Register retention by delay:', table(['arm', '1', '4', '16', '64', '128'], rows)]
    rows = [[name, *[seed_cells(arm['soft_minus_hard'].get(k)) for k in ('local', 'lookup1', 'register', 'delayed')],
             seed_cells(arm.get('final_route_probability'))]
            for name, arm in c.get('arms', {}).items() if arm.get('soft_minus_hard')]
    if rows:
        parts += ['Probability-weighted accuracy minus serving accuracy (0 means training and serving agree):',
                  table(['arm', 'local', 'one-hop', 'register', 'delayed', 'final route p'], rows)]

    rows = []
    for arm, title in ((evolution, evolution.get('arm')), (evolution.get('post_hoc_feedback_only') or {},
                                                             'stim_internal_feedback (post hoc, not a gate)')):
        if arm.get('register'):
            rows.append([title, seed_cells(arm['register']), seed_cells(arm['local']),
                         seed_cells(arm['register_drop_under_orient_evolve']),
                         seed_cells(arm['register_drop_under_ersa_recurrence']),
                         seed_cells(arm['retention'].get('64'))])
    if rows:
        parts += ['## F: learned byte-free evolution', table(
            ['arm', 'register', 'local', 'drop without orient.evolve', 'drop without recurrence', 'retention 64'],
            rows)]

    d = out.get('temporal_credit_assignment.json', {})
    kinds = ('register', 'register_lookup', 'delayed', 'local')
    rows = [[name, *kind_cells(arm, kinds), seed_cells(arm.get('retention', {}).get('64'))]
            for name, arm in d.get('arms', {}).items() if 'accuracy' in arm]
    parts += [f"## D: temporal credit (selected mechanism: {d.get('selected_mechanism')})",
              table(['arm', *kinds, 'retention 64'], rows)]

    e = out.get('generalizable_retrieval.json', {})
    rows = []
    for name, arm in e.get('arms', {}).items():
        if 'familiar' not in arm:
            continue
        variants = arm.get('variants', {})
        rows.append([name, seed_cells(arm['familiar'].get('operand1')), seed_cells(arm['familiar'].get('operand2')),
                     *[seed_cells(variants.get(v, {}).get('operand1')) for v in
                       ('unseen', 'unseen_distractors', 'unseen_256_pages', 'unseen_length4')],
                     seed_cells(variants.get('unseen', {}).get('operand2'))])
    parts += ['## E: identity retrieval', table(
        ['arm', 'familiar 1-hop', 'familiar 2-hop', 'unseen', '+distractors', '256 pages', 'length 4',
         'unseen 2-hop'], rows)]
    novel = e.get('novel_bytes_post_hoc')
    if novel:
        rows = [[name, seed_cells(v['novel']['operand1']), seed_cells(v['novel']['operand2']),
                 seed_cells(v['novel_length1']['operand1']),
                 seed_cells(v['interventions_novel'].get('harp', {}).get('operand1'))]
                for name, v in novel['arms'].items()]
        parts += [e.get('failure_mechanism', ''),
                  f"Post hoc, not a gate: identities of punctuation bytes that occur in no training input "
                  f"(chance 0.06); study unseen numbers reproduced exactly: "
                  f"{novel['study_unseen_reproduced_exactly']}.",
                  table(['arm', 'never-seen 1-hop', 'never-seen 2-hop', 'single never-seen byte',
                         '1-hop, HARP ablated'], rows)]
        rows = [[x['seed'], variant, fmt(v['exact_identity_span'], 2), fmt(v['gold_page_given_exact_span'], 2),
                 fmt(v['gold_page_first_lookup'], 2), fmt(v['value_field_source'], 2),
                 fmt(v['gold_page_second_lookup'], 2)]
                for x in novel['selection'] for variant, v in x['variants'].items()]
        if rows:
            parts += ['Post hoc: which operand the learned lookups query (retrieval_operand):',
                      table(['seed', 'variant', 'exact identity queried', 'gold page given that', 'gold page, hop 1',
                             'value field queried, hop 2', 'gold page, hop 2'], rows)]

    g = out.get('compositional_relational_reasoning.json', {})
    kinds = ('recall_lookup', 'recall_chain', 'update', 'operand2', 'local')
    rows = [[name, *kind_cells(arm, kinds)] for name, arm in g.get('arms', {}).items() if 'accuracy' in arm]
    parts += ['## G: compositions (recall_chain never trained)', table(['arm', *kinds], rows)]
    held = g.get('holdouts_post_hoc')
    if held:
        columns = sorted({k for arm in held['arms'].values() for k in arm})
        parts += [f"Post hoc, not a gate (stored recall_chain reproduced exactly, frozen unchanged: "
                  f"{held['reproduced_and_frozen']}): never-trained register_chain, and twice the trained length "
                  f"of {held['trained_length']}.",
                  table(['arm', *columns], [[name, *[seed_cells(arm.get(c)) for c in columns]]
                                            for name, arm in held['arms'].items()])]
    removed = g.get('resident_evidence_post_hoc')
    if removed:
        columns = ('recall_lookup', 'update', 'operand2', 'recall_chain', 'local', 'register')
        rows = [[f'{name}, {state}', *[seed_cells(arm[k][state]) for k in columns]]
                for name, arm in removed['arms'].items() for state in ('intact', 'removed')]
        control = removed.get('control_without_resident_evidence')
        if control:
            rows.append(['control retrained without resident evidence, APRA or recurrence',
                         *[seed_cells(control[k]) for k in columns]])
        parts += ["Post hoc, not a gate. The `harp` ablation zeroes only the retrieved code, so retention (value "
                  "bytes read through the page index) survives it, and so does the study's no-faculty control. Here "
                  "every resident read returns no page:",
                  table(['arm', *columns], rows)]
    rows = [[title, name, *[seed_cells(arm['soft_minus_hard'].get(k)) for k in keys]]
            for title, section, keys in (('E', e, ('local', 'operand1', 'operand2')),
                                         ('G', g, ('local', 'recall_lookup', 'update')))
            for name, arm in section.get('arms', {}).items() if arm.get('soft_minus_hard')]
    if rows:
        parts += ['Probability-weighted minus serving accuracy in E (local, operand1, operand2) and G (local, '
                  'recall_lookup, update):', table(['phase', 'arm', 'local', 'first kind', 'second kind'], rows)]

    h = out.get('frozen_faculty_compatibility.json', {})
    rows = []
    for run in h.get('diagnostics') or []:
        rep, pr, oracle = run['representation'], run['probes'], run['oracle_interface_cap1']
        rows.append([run['condition'], run['seed'], fmt(rep['h_effective_rank'], 1), fmt(rep['h_constant_offset'], 2),
                     fmt(pr['current_byte'], 2), fmt(pr['register_letter_at_64'], 2),
                     fmt(oracle['lookup']['capped_oracle_accuracy'], 2),
                     fmt(oracle['lookup']['direct_top_probability'], 2)])
    parts += ['## H: frozen faculty compatibility', table(
        ['condition', 'seed', 'h rank', 'h offset', 'probe byte', 'probe letter@64', 'oracle interface',
         'direct top p'], rows)]
    rows = [[name, seed_cells(arm.get('macro')), *kind_cells(arm, ('local', 'lookup1', 'temporal', 'geometric'))]
            for name, arm in h.get('arms', {}).items() if 'macro' in arm]
    parts.append(table(['arm', 'macro', 'local', 'one-hop', 'temporal', 'geometric'], rows))
    if h.get('calibration_gain') is not None:
        parts.append(f"Input calibration: pretrained macro {h['calibration_gain']:+.3f} (criterion at least +0.05); "
                     f"random calibrated minus random plain {fmt(h.get('calibration_random_change'))} (criterion "
                     f"within 0.02): correction supported = {h.get('correction_supported')}.")
    rows = [[name + (' (synthetic tower)' if arm.get('synthetic_tower') else ''),
             *[seed_cells(arm['accuracy'].get(k)) for k in ('temporal', 'geometric', 'local')]]
            for name, arm in h.get('geometry_fixture', {}).items() if 'accuracy' in arm]
    parts.append(table(['geometry fixture (random frozen, trained on temporal + geometric)', 'temporal', 'geometric',
                        'local'], rows))

    i = out.get('runtime_performance.json', {})
    rows = [[k, fmt(v.get('p50_us'), 1), fmt(v.get('p99_us'), 1), fmt(v.get('eager_p50_us'), 1),
             fmt(v.get('speedup_over_eager'), 2), fmt(v.get('r12_reported_us'), 0)]
            for k, v in i.get('measured', {}).items()]
    parts += ['## I: latency at one thread (microseconds)',
              table(['path', 'p50', 'p99', 'eager p50', 'speedup', 'R12 reported'], rows)]

    j = out.get('relational_swarm_qualification.json', {})
    rows = []
    for cell in j.get('cells', []):
        for row in cell.get('levels', []):
            if row['active'] in (1, 64, 1024):
                rows.append([cell['config']['workload'], row['active'], row['aggregate_actions_per_second'],
                             row['completion']['p50_us'], row['completion']['p99_us'], row['fairness_jain'],
                             cell.get('marginal_idle_rss_per_drone')])
    if rows:
        parts += ['## J: shared swarm', table(
            ['workload', 'active', 'actions/s', 'p50 us', 'p99 us', 'fairness', 'idle RSS/drone'], rows)]
    return '\n\n'.join(parts) + '\n'


# ------------------------------------------------------------------ assembly
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--skip-git', action='store_true')
    args = parser.parse_args(argv)
    runs = Runs()
    declared = gates()
    out: dict = {}
    out['reference_reproduction.json'] = reference_reproduction(runs)
    if not args.skip_git:
        out['repository_conservation.json'] = repository_conservation()
        out['authorized_maintenance.json'] = authorized_maintenance()
    out['compact_computational_economy.json'] = economy(runs, declared)
    out['ersa_relational_stimulation.json'] = stimulation(runs, declared)
    out['temporal_credit_assignment.json'] = temporal_credit(runs, declared)
    out['generalizable_retrieval.json'] = retrieval(runs, declared)
    out['compositional_relational_reasoning.json'] = composition(runs, declared)
    out['ablation_reference.json'] = ablation_reference(declared)
    out['frozen_faculty_compatibility.json'] = compatibility(runs, declared)
    prof, native, compact, device, perf = execution_files(runs)
    out['relational_execution_profile.json'] = prof
    out['native_specialization.json'] = native
    out['compact_evidence.json'] = compact
    out['device_readiness.json'] = device
    out['runtime_performance.json'] = perf
    out['relational_swarm_qualification.json'] = swarm()
    out['errors.json'] = runs.errors()
    out['qualification_matrix.json'] = qualification_matrix()
    out['relational_parameter_ownership.json'] = ownership(runs)
    for name, value in out.items():
        write(name, value)
    learned_evolution = internal_evolution_learned(runs, declared)
    (R13 / 'RESULTS.md').write_text(results_markdown(out, learned_evolution))
    evolution = load_json(R13 / 'independent_state_evolution.json')
    if evolution is not None:
        evolution['learned_utilization'] = learned_evolution
        write('independent_state_evolution.json', evolution)
    for name, value in out.items():
        if isinstance(value, dict) and 'status' in value:
            print(f'{name:44s} {value["status"]:8s} {value.get("gates", "")}')
    for row in out['ablation_reference.json']['comparison']:
        print(f"ablation reference {row['gate']}: {row['same_episodes']} (four batches {row['full_held_out']})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
