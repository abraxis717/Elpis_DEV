"""Build ``evidence/R15/RESULTS.md`` from the R15 JSON receipts, so every table is derived rather than transcribed.

python -B tools/r15_report.py --evidence evidence/R15
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SEEDS = ('40001', '7', '123')
MAIN = ('r13', 'r14', 'r14_balanced', 'r15')
ABLATION = ('r15', 'r15_copy', 'r15_entangled', 'r15_d2', 'r15_d4', 'r15_annealed', 'r15_nolabels')
FAMILIES = (
    'r13_local r13_lookup r13_chain r13_register r13_register_lookup r13_delayed r13_temporal r13_geometric '
    'r13_register_chain r14_lookup r14_chain r14_register_lookup r14_register_chain r14_delayed r14_erase '
    'r14_overwrite r14_retain128 r14_retain512 r14_assoc4 r14_assoc16 r14_lookup_64 r14_chain_64 snapshot live '
    'redirect works lives owner owned pair join register_chase relation_reversed chase_unseen chase_d1 chase_d2 '
    'chase_d3 chase_d4 chase_d8 chase_d12 chase_d16 walk_c1 walk_c2 walk_c4 walk_c8 walk_c16 walk_cycle5 '
    'walk_cycle24 long17 unresolved_missing unresolved_loop').split()
DEPTHS = ('chase_d1', 'chase_d2', 'chase_d3', 'chase_d4', 'chase_d8', 'chase_d12', 'chase_d16',
          'walk_c1', 'walk_c4', 'walk_c8', 'walk_c16')


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def number(v, digits: int = 3) -> str:
    return '–' if v is None else f'{v:.{digits}f}'


def table(header: list, rows: list) -> str:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(out) + '\n'


def values(results: dict, arm: str, entry: str, key: str = 'correct') -> list:
    got = [results.get(arm, {}).get(s, {}).get('entries', {}).get(entry, {}).get(key) for s in SEEDS]
    return [v for v in got if v is not None]


def mean_of(results: dict, arm: str, entry: str, key: str = 'correct'):
    got = values(results, arm, entry, key)
    return sum(got) / len(got) if got else None


def spread(results: dict, arm: str, entry: str, key: str = 'correct') -> str:
    got = values(results, arm, entry, key)
    if not got:
        return '–'
    return f'{sum(got) / len(got):.3f} ({min(got):.3f}–{max(got):.3f})'


def gate_sections(gates: dict) -> str:
    out = ['## Gates\n']
    names = ('2_preservation', '3_depth', '4_composition', '5_causality')
    rows = [['1_mechanics', gates['1_mechanics']['status'], '', '']]
    rows += [[g] + [gates[g][s]['status'] for s in SEEDS] for g in names]
    rows.append(['6_selection', gates['6_selection']['status'], '', ''])
    out.append(table(['gate', 'seed 40001', 'seed 7', 'seed 123'], rows))
    out.append(f"Selection: {gates['6_selection'].get('selected')}.\n")
    for gate in names:
        out.append(f'### {gate}\n')
        rows = []
        for i, first in enumerate(gates[gate][SEEDS[0]]['checks']):
            cells = [first['check'], number(first.get('floor', first.get('ceiling')), 2)]
            for seed in SEEDS:
                c = gates[gate][seed]['checks'][i]
                mark = '' if c.get('ok') else ' ✗' if c.get('ok') is False else ' blocked'
                if 'joint_drop' in c:
                    j, a = c['joint_drop'], c['answer_drop']
                    cell = (f"joint {j['difference']:.3f} [{j['low']:.3f}, {j['high']:.3f}], "
                            f"answer {a['difference']:.3f}")
                else:
                    cell = number(c.get('value'), 4)
                cells.append(cell + mark)
            rows.append(cells)
        out.append(table(['check', 'bound', '40001', '7', '123'], rows))
    claim = [[s, k, f"{v['difference']:.3f}", f"[{v['low']:.3f}, {v['high']:.3f}]", v['n']]
             for s in SEEDS for k, v in gates['5_causality'][s]['architecture_claim_vs_balanced_r14']
             ['differences'].items()]
    out.append('### Architecture claim: R15 minus balanced R14, paired\n')
    out.append(table(['seed', 'task', 'difference', '95% CI', 'n'], claim))
    pairs = gates['4_composition'][SEEDS[0]].get('multi_byte_exact')
    if pairs is not None:
        out.append('Exact multi-byte answers (free-running): ' + ', '.join(
            f"seed {s}: {number(gates['4_composition'][s].get('multi_byte_exact'), 4)}" for s in SEEDS) + '.\n')
    return '\n'.join(out)


def family_tables(results: dict) -> str:
    out = ['## Answer accuracy by family\n', 'Mean over the three evaluation seeds (min–max). `–`: not run.\n']
    out.append(table(['family'] + list(MAIN),
                     [[f] + [spread(results, a, f) for a in MAIN] for f in FAMILIES if values(results, 'r15', f)]))
    out.append('### Ablation and control arms (mean over seeds)\n')
    out.append(table(['family'] + list(ABLATION),
                     [[f] + [number(mean_of(results, a, f)) for a in ABLATION]
                      for f in FAMILIES if values(results, 'r15', f)]))
    return '\n'.join(out)


def depth_tables(results: dict) -> str:
    out = ['## Depth and the whole chain (r15)\n', 'Joint = answer, full path and read count all right.\n']
    rows = [[d] + [number(results['r15'][s]['entries'].get(d, {}).get('joint')) for s in SEEDS]
            + [number(mean_of(results, a, d, 'joint')) for a in ('r15_d2', 'r15_d4', 'r15_copy')]
            for d in DEPTHS if values(results, 'r15', d, 'joint')]
    out.append(table(['task', '40001', '7', '123', 'trained to 2', 'trained to 4', 'copy control'], rows))
    witness = results.get('learned_witness_16', {})
    if witness:
        out.append('The 17-read task exceeds the cap of 16, so no full path exists and only the unresolved status '
                   'can be right. Learned runs (per seed): ' + '; '.join(
                       f"seed {s}: unresolved {w['long17_unresolved']}/{w['long17_questions']}, all 16 reads made "
                       f"{w['long17_reached_16']}, both {w['long17_reached_16_and_unresolved']}; questions with 16 "
                       f"reads anywhere {w['questions_with_16_reads']}/{w['questions']}"
                       for s, w in ((k, witness[k]) for k in SEEDS if k in witness)) + '.\n')
    keys = ('first_ok', 'route_recall', 'reads_needed', 'reads_mean', 'premature', 'overshoot', 'stop_precision',
            'stop_recall', 'unresolved')
    rows = [[d] + [number(mean_of(results, 'r15', d, k), 2) for k in keys] for d in DEPTHS + ('long17',)
            if values(results, 'r15', d, 'joint')]
    out.append('Chain report, mean over seeds:\n')
    out.append(table(['task', 'first read ok', 'route recall', 'reads needed', 'reads made', 'premature',
                      'overshoot', 'stop precision', 'stop recall', 'unresolved'], rows))
    for name in ('chase_d4', 'chase_d8', 'chase_d16'):
        curves = [results['r15'][s]['survival'].get(name) for s in SEEDS]
        if all(curves):
            steps = range(min(len(c) for c in curves))
            out.append(f'Conditional survival per read, {name} (mean over seeds): ' + ', '.join(
                f"{k + 1}: {sum(c[k]['survived'] for c in curves) / 3:.2f}" for k in steps) + '.\n')
    return '\n'.join(out)


def intervention_table(results: dict, interventions: dict) -> str:
    out = ['## Frozen-weight interventions and oracle diagnostics (r15)\n',
           'Each cell: served → intervened, mean over seeds. Joint for chase, walk, works, redirect and chain '
           'tasks, answer otherwise. `supplied_*` and `oracle_*` use labels and are never autonomous results.\n']
    rows = []
    for label in interventions[SEEDS[0]]:
        cells = []
        for entry in interventions[SEEDS[0]][label]:
            key = 'joint' if entry.startswith(('chase', 'walk', 'redirect', 'works')) or 'chain' in entry \
                else 'correct'
            served = mean_of(results, 'r15', entry, key)
            cut = [interventions[s][label][entry][key] for s in SEEDS]
            cells.append(f"{entry.replace('r14_', '')} {number(served, 2)}→{sum(cut) / len(cut):.2f}")
        rows.append([label, '; '.join(cells)])
    out.append(table(['intervention', 'effect'], rows))
    return '\n'.join(out)


def diagnostics(evidence: Path) -> str:
    out = ['## Targeted diagnostics\n']
    copy = load(evidence / 'copy_agreement.json')
    if copy:
        rows = [[s, n, c[n]['questions'], c[n]['full_path_identical'], c[n]['later_reads'],
                 c[n]['later_reads_identical']] for s, c in copy.items() for n in ('chase_d4', 'chase_d16')]
        out.append('Learned reads against plain field copying (same weights):\n')
        out.append(table(['seed', 'task', 'questions', 'full path identical', 'later reads',
                          'later reads identical'], rows))
    bias = load(evidence / 'estimator_bias.json')
    if bias:
        out.append('Straight-through estimators against exact enumerated gradients (synthetic read-outs):\n')
        rows = [[k, number(v['cosine']['mean']), number(v['cosine']['median']),
                 number(v['sign_agreement_on_largest_exact_coordinate'])]
                for k, v in bias.items() if k.startswith('page_pick')]
        out.append(table(['page pick', 'cosine mean', 'cosine median', 'sign agreement'], rows))
        rows = [[k, number(v['sign_agreement']), number(v.get('hard_choice_wrong', {}).get('sign_agreement')),
                 number(v.get('hard_choice_already_right', {}).get('sign_agreement'))]
                for k, v in bias.items() if k.startswith('write_gate')]
        out.append(table(['write gate', 'sign agreement', 'when hard choice wrong', 'when already right'], rows))
    cells = load(evidence / 'memory_addressing.json')
    if cells:
        out.append('Explicit ERSA cells (R14 operator, unchanged):\n')
        out.append('```json\n' + json.dumps(cells, indent=2, sort_keys=True) + '\n```\n')
    return '\n'.join(out)


def calibration_table(evidence: Path) -> str:
    merged = load(evidence / 'calibration_followup.json')
    if not merged:
        return ''
    rows = []
    for name, run in merged['runs'].items():
        rows.append([name + (' (selected)' if name == merged['selected'] else ''),
                     ', '.join(run['floors_passed']) or 'none', f"{run['worst']:.3f} {run['worst_family']}",
                     f"{run['macro']:.3f}", f"{run['reads_mean']:.2f}"]
                    + [number(run['floors'].get(f)) for f in ('one_read', 'two_read', 'chase_d4', 'redirect')])
    return '\n'.join(['## Calibration and follow-up (seed 1, development graphs)\n', table(
        ['run', 'floors passed', 'worst family', 'macro', 'mean reads', 'one-read', 'two-read', 'chase d4',
         'redirect'], rows)])


def latency_tables(evidence: Path) -> str:
    single = load(evidence / 'latency_single.json')
    out = []
    if single:
        out += ['## Latency: one session, complete byte (request to commit)\n',
                f"Seed {single['seed']}, warm bytes; R13 and R14 measured in the same process. Peak RSS "
                f"{single['peak_rss_mb']} MB; steps over 1 s: {single['flags_over_1s']}.\n"]
        rows = []
        for threads, towers in single['threads'].items():
            for arm, classes in towers.items():
                for name, v in classes.items():
                    w = v['warm']
                    rows.append([threads, arm, name, w.get('n', 0), number(w.get('p50_ms')),
                                 number(w.get('p95_ms')), number(w.get('p99_ms')), number(w.get('max_ms')),
                                 number(v['logical_reads_mean'], 2), number(v['physical_reads_mean'], 2),
                                 number(v['cold_first_byte'].get('p50_ms'))])
        out.append(table(['threads', 'arm', 'class', 'n', 'p50 ms', 'p95 ms', 'p99 ms', 'max ms', 'logical reads',
                          'physical reads', 'cold p50 ms'], rows))
    swarms = sorted(evidence.glob('swarm_*.json'), key=lambda p: (load(p)['threads'], load(p)['size']))
    if swarms:
        rows = []
        for path in swarms:
            r = load(path)
            lat, warm = r['latency'], r['latency_after_two_ticks']
            rows.append([r['size'], r['threads'], r['bytes'], r['bytes_per_s'], number(lat.get('p50_ms')),
                         number(lat.get('p99_ms')), number(warm.get('p50_ms')), number(warm.get('p99_ms')),
                         warm.get('over_1s', 0), r['queue_wait_mean_ms'],
                         r['state']['state_bytes_per_drone'], r['peak_rss_mb'], r['failed'], r['cancelled']])
        out += ['## Latency: exact swarm\n', 'Mixed direct, one-read, eight-read, register-lookup and redirect '
                'drones; every fourth with a stalled temporal worker; churn at one third.\n',
                'Warm excludes the first two ticks, which carry one-time start-up work.\n',
                table(['drones', 'threads', 'bytes', 'bytes/s', 'p50 ms', 'p99 ms', 'warm p50 ms', 'warm p99 ms',
                       'warm over 1 s', 'queue ms', 'state B/drone', 'peak RSS MB', 'failed', 'cancelled'], rows)]
    return '\n'.join(out)


def parameters(evidence: Path) -> str:
    own = load(evidence / 'PARAMETER_OWNERSHIP.json')
    if not own:
        return ''
    macs = ', '.join(f'{k} {v:,}' for k, v in own['linear_macs_per_row'].items())
    return ('## Parameters\n\n'
            f"Trainable {own['trainable']:,} ({own['trainable_with_gradient']:,} receive gradient); frozen "
            f"{own['frozen']:,}, digest unchanged: {own['frozen_digest']['unchanged']}. Linear MACs per active row: "
            f'{macs}. Per-tensor owners in `PARAMETER_OWNERSHIP.json`.\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    ev = args.evidence
    results, gates, interventions = (load(ev / f) for f in ('results.json', 'gates.json', 'interventions.json'))
    digests = [f'`{n}` {hashlib.sha256((ev / n).read_bytes()).hexdigest()[:16]}'
               for n in ('results.json', 'gates.json', 'interventions.json', 'paired_comparisons.json')]
    parts = ['# R15 results\n', 'Generated by `tools/r15_report.py` from the JSON receipts in this directory; '
             'interpretation is in `FINDINGS.md`.\n', 'Inputs (sha256, first 16 hex): ' + ', '.join(digests) + '.\n',
             gate_sections(gates), family_tables(results), depth_tables(results),
             intervention_table(results, interventions), diagnostics(ev), calibration_table(ev),
             latency_tables(ev), parameters(ev)]
    (ev / 'RESULTS.md').write_text('\n'.join(p for p in parts if p))
    print('wrote', ev / 'RESULTS.md', (ev / 'RESULTS.md').stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
