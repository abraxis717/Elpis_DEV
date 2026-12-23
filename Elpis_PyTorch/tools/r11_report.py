#!/usr/bin/env python3
"""Render ``evidence/R11/RESULTS.md`` from the R11 JSON receipts (nothing is measured here).

    python -B tools/r11_report.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence' / 'R11'


def load(name: str) -> dict:
    path = EVIDENCE / name
    return json.loads(path.read_text()) if path.is_file() else {}


def table(headers: list, rows: list) -> str:
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    out += ['| ' + ' | '.join('' if v is None else str(v) for v in row) + ' |' for row in rows]
    return '\n'.join(out)


def seal() -> list:
    d = load('seal_correction.json')
    if not d:
        return []
    r = d.get('results', d)
    rep = r.get('reproduction', {})
    auto, old = r.get('automatic_seal_corrected', {}), r.get('automatic_seal_predecessor', {})
    rows = [[name, v.get('reads'), v.get('correct'), v.get('wrong_page'), v.get('unexpected_absent')] for name, v in (
        ('predecessor after seal (48 pages)', rep.get('predecessor_after_seal', {})),
        ('successor after seal', rep.get('corrected', {}).get('after_seal', {})),
        ('successor, automatic seal', auto.get('judge', {})), ('predecessor, automatic seal', old.get('judge', {})))]
    return ['## Seal correction (R11A)', table(['case', 'reads', 'correct', 'wrong page', 'unexpected absent'], rows)]


def divergence() -> list:
    d = load('segmented_context.json')
    if not d:
        return []
    rows = [[r['pages'], r['appended_bytes'], r['contiguous_private_after'], r['segmented_private_after'],
             r['contiguous_incremental'], r['segmented_incremental'], r['reduction']]
            for r in d.get('divergence_reduction', [])]
    out = ['## Divergence cost per drone (R11B)',
           'Private bytes after each drone appends its own bytes (address banks built).',
           table(['pages', 'appended B', 'R10-storage private B', 'segmented private B', 'R10 increment B',
                  'segmented increment B', 'reduction'], rows)]
    forks = [[f['config']['pages'], g['generation'], g['drones'], g['fork_us'], g['private_per_child_after_fork'],
              g['private_per_child_after_append']] for f in d.get('fork_generations', []) if 'error' not in f
             for g in f['generations']]
    if forks:
        out += ['### Fork generations', table(['pages', 'generation', 'drones', 'fork µs', 'private per child',
                                               'private after 64 B append'], forks)]
    return out


def geometry() -> list:
    d = load('segment_geometry.json')
    if not d:
        return []
    rows = [[r['config']['geometry'], r.get('pool_blocks'), r.get('first_page_differs', {}).get('private_mean'),
             r.get('append_64_private'), r.get('bank_product_1t_us'), r.get('bank_product_4t_us'),
             r.get('recurrent_step_p50_ms'), r.get('evict_quarter_ms'), r.get('exact_against_contiguous')]
            for r in d.get('geometries', [])]
    return ['## Segment geometry at 32768 pages (R11B)',
            f"(pages per block, blocks per cue directory, 512-page chunks per bank group); default {d.get('default')}.",
            table(['geometry', 'blocks', 'private B when only page 0 differs', '+64 B private', 'bank product 1t µs',
                   'bank product 4t µs', 'recurrent step ms', 'evict quarter ms', 'exact'], rows)]


def addressing() -> list:
    d = load('persistent_addressing.json')
    if not d:
        return []
    keys = ('create', 'evidence_build', 'observe_64B', 'carrier_read', 'bank_scores', 'lexical_select',
            'recurrent_act', 'evict_quarter', 'retire')
    rows = [[r['config']['mode'], r['config']['pages'], *(r.get(k, {}).get('p50_us') for k in keys)]
            for r in d.get('latency', []) if 'error' not in r]
    return ['## Addressing latency, µs p50, 4 threads (R11C)', table(['storage', 'pages', *keys], rows)]


def recurrence() -> list:
    d = load('apra_recurrence_performance.json')
    if not d:
        return []
    out = ['## APRA evidence recurrence (R11D)',
           'One drone, one recurrent act; median of per-process medians, ms (speedup over the R10 commit).']
    for threads, tbl in d.get('latency', {}).items():
        names = list(next(iter(tbl.values())))
        rows = [[pages, *(f"{v[n]['p50_of_runs_ms']} ({v[n]['speedup_over_r10']}×)" for n in names)]
                for pages, v in tbl.items()]
        out += [f'### {threads}', table(['pages', *names], rows)]
    profile = d.get('profile_ms_per_step', {})
    if profile:
        parts = sorted({k for v in profile.values() for k in v})
        out += ['### Components, ms per step', table(['component', *profile],
                                                     [[p, *(v.get(p) for v in profile.values())] for p in parts])]
    swarm = d.get('swarm', [])
    out += ['### 16 drones sharing 1024 pages, recurrent actions/s',
            table(['threads', 'cache', 'no cache'], [[s['config']['threads'],
                                                      s['cache']['recurrent_actions_per_second'],
                                                      s['no_cache']['recurrent_actions_per_second']]
                                                     for s in swarm])]
    return out


def ersa() -> list:
    d = load('ersa_specialization.json')
    if not d:
        return []
    out = ['## ERSA step and complete bytes (R11E)']
    rows = []
    for tree, cell in d.get('kernel', {}).items():
        for graph in ('eager', 'traced', 'compiled'):
            row = cell.get(graph, {})
            rows.append([tree, graph, row.get('build_seconds'), *(row.get(k, {}).get('p50_us') for k in (
                'ersa_graph_alone', 'advance_1', 'decide_1', 'advance_8', 'advance_64'))])
    out += [table(['tree', 'graph', 'build s', 'ERSA graph µs', 'commit 1 µs', 'decide 1 µs', 'commit 8 µs',
                   'commit 64 µs'], rows)]
    rows = [[key, *(cell[n][m] for n in ('r10', 'r11') for m in ('p50_us', 'p95_us', 'p99_us', 'max_us'))]
            for key, cell in d.get('bytes', {}).items()]
    out += ['### Complete byte of one drone over 128 pages, µs (median of per-process values)',
            table(['config/route/threads', 'R10 p50', 'R10 p95', 'R10 p99', 'R10 max', 'R11 p50', 'R11 p95',
                   'R11 p99', 'R11 max'], rows)]
    return out


def experts() -> list:
    d = load('expert_runtime.json')
    if not d:
        return []
    rows = [[k, v['p50_us']] for k, v in d.get('bytes', {}).items()]
    swarm = [[s.get('tree'), s['config']['n'], s['config']['config'], s.get('bytes_per_second')]
             for s in d.get('swarm', [])]
    return ['## Experts (R11F)',
            f"Overhead per byte {d.get('r10_overhead_us')} → {d.get('r11_overhead_us')} µs "
            f"({d.get('overhead_reduction')} less); synchronous accounting {d.get('r10_accounting_us')} → "
            f"{d.get('r11_accounting_us')} µs ({d.get('synchronous_accounting_reduction')} less).",
            table(['variant', 'byte p50 µs'], rows), '### Swarm bytes/s',
            table(['tree', 'drones', 'config', 'bytes/s'], swarm)]


def allocation() -> list:
    d = load('allocation_and_tail_latency.json')
    if not d:
        return []
    out = ['## Memory, allocation and tails (R11G)']
    foot = d.get('footprint', {})
    out += [table(['tree', 'marginal idle RSS B/drone', 'marginal active peak B/drone'], [
        [k, v.get('marginal_idle_rss_bytes'), v.get('marginal_active_peak_bytes')] for k, v in foot.items()])]
    rows = [[tree, route, v.get('container_objects_per_byte'), v.get('tensor_allocations_per_byte'),
             v.get('tensor_bytes_allocated_per_byte')] for tree, cell in d.get('allocations', {}).items()
            for route, v in cell.items() if isinstance(v, dict) and 'container_objects_per_byte' in v]
    out += ['### Allocations per committed byte',
            table(['tree', 'route', 'container objects', 'tensor allocations', 'tensor bytes'], rows)]
    rows = []
    for name, cell in d.get('lifecycle', {}).items():
        samples = cell.get('samples', [])
        if samples:
            first, last = samples[0], samples[-1]
            rows.append([name, cell.get('operations'), first['rss'], last['rss'], first['objects'], last['objects'],
                         cell.get('reclaimed_by_reference_counting'), cell.get('after_all_retired', {}).get('pool')])
    out += ['### Lifecycle churn (first and last sample)',
            table(['run', 'operations', 'RSS first', 'RSS last', 'objects first', 'objects last',
                   'reclaimed without GC', 'pool after'], rows)]
    rows = [[k, v.get('latency', {}).get('p50_ms'), v.get('latency', {}).get('p99_ms'),
             v.get('latency', {}).get('max_ms'), v.get('over_5ms'), v.get('over_20ms'),
             v.get('collections')] for k, v in d.get('long', {}).items()]
    out += ['### 20000 direct bytes of one drone',
            table(['run', 'p50 ms', 'p99 ms', 'max ms', '> 5 ms', '> 20 ms', 'collections'], rows)]
    return out


def scheduler() -> list:
    d = load('adaptive_scheduler.json')
    if not d:
        return []
    out = ['## Scheduling (R11H)', 'Closed-loop capacity (64 drones): ' + json.dumps(
        {k: v.get('bytes_per_second') for k, v in d.get('capacity', {}).items()})]
    rows = [[c.get('load_of_r10_capacity'), c.get('variant'), c.get('throughput'), c.get('latency', {}).get('p50_ms'),
             c.get('latency', {}).get('p99_ms'), c.get('queue_wait', {}).get('p99_ms'), c.get('deadline_missed_5ms'),
             c.get('fairness_jain'), [r.get('p99_ms') for r in c.get('runs', [])],
             c.get('overhead', {}).get('scheduling_us_per_byte')] for c in d.get('open_loop', [])]
    out += ['### Open loop, homogeneous direct bytes (load relative to the R10 capacity)',
            'Each row is the run with the median p99 of its repeats; all repeats\' p99 are listed.',
            table(['load', 'variant', 'bytes/s', 'p50 ms', 'p99 ms', 'queue p99 ms', '> 5 ms', 'Jain',
                   'p99 of each run', 'scheduling µs/B'], rows)]
    def front(c) -> str:
        def point(x):
            return (x.get('heavy', {}).get('throughput') or 0, x.get('light', {}).get('latency', {}).get('p99_ms'))
        mine = point(c)
        others = [point(x) for x in d.get('mixed', []) if x is not c
                  and x.get('config', {}).get('route') == c.get('config', {}).get('route')]
        dominated = any(h >= mine[0] and l is not None and l <= mine[1] and (h, l) != mine for h, l in others)
        return '' if mine[1] is None else ('no' if dominated else 'yes')
    sustainable = [[c.get('load_of_sustainable'), c.get('variant'), c.get('throughput'),
                    c.get('latency', {}).get('p50_ms'), c.get('latency', {}).get('p99_ms'),
                    [r.get('p99_ms') for r in c.get('runs', [])]] for c in d.get('open_loop_sustainable', [])]
    out += [f"### Open loop at fractions of the sustainable capacity ({d.get('sustainable_capacity')} bytes/s)",
            table(['load', 'variant', 'bytes/s', 'p50 ms', 'p99 ms', 'p99 of each run'], sustainable)]
    rows = [[c.get('config', {}).get('route'), c.get('variant'), c.get('light', {}).get('latency', {}).get('p50_ms'),
             c.get('light', {}).get('latency', {}).get('p99_ms'),
             c.get('heavy', {}).get('latency', {}).get('p50_ms'),
             c.get('heavy', {}).get('latency', {}).get('p99_ms'), c.get('heavy', {}).get('latency', {}).get('max_ms'),
             c.get('heavy', {}).get('throughput'), c.get('light', {}).get('deadline_missed_5ms'), front(c)]
            for c in d.get('mixed', [])]
    out += ['### Mixed routes: 16 direct drones open loop beside 8 heavy drones',
            table(['heavy route', 'variant', 'direct p50 ms', 'direct p99 ms', 'heavy p50 ms', 'heavy p99 ms',
                   'heavy max ms', 'heavy/s', 'direct > 5 ms', 'on the latency/throughput front'], rows)]
    rows = [[c.get('kind'), c.get('variant'), c.get('throughput'), c.get('latency', {}).get('p50_ms'),
             c.get('latency', {}).get('p99_ms'), c.get('queue_wait', {}).get('p99_ms'), c.get('failed'),
             c.get('observations', {}).get('latency', {}).get('p99_ms'),
             c.get('overhead', {}).get('scheduling_us_per_byte'), c.get('overhead', {}).get('publish_us_per_byte'),
             c.get('churn', {}).get('retired')] for c in d.get('workload', [])]
    out += ['### Workloads at half the sustainable capacity',
            table(['workload', 'variant', 'bytes/s', 'p50 ms', 'p99 ms', 'queue p99 ms', 'failed',
                   'observe p99 ms', 'scheduling µs/B', 'publication µs/B', 'retired during run'], rows)]
    rows = [[c.get('config', {}).get('n'), c.get('config', {}).get('active'), c.get('bytes_per_second'),
             c.get('latency', {}).get('p50_ms'), c.get('latency', {}).get('p99_ms'), c.get('rss'),
             c.get('peak_rss')] for c in d.get('resident', [])]
    out += ['### Resident and active drones', table(['resident', 'active', 'bytes/s', 'p50 ms', 'p99 ms',
                                                     'RSS', 'peak RSS'], rows)]
    rows = [[c.get('variant'), c.get('offered'), c.get('completed'), c.get('refused'),
             c.get('latency', {}).get('p99_ms'), [r.get('completed') for r in c.get('runs', [])]]
            for c in d.get('overload', [])]
    out += ['### Overload (1.5× capacity, queue limit 2, 128 pending)',
            table(['variant', 'offered', 'completed', 'refused', 'p99 ms', 'completed in each run'], rows)]
    rows = [[c.get('config', {}).get('options', {}).get('latency_budget_us'), c.get('config', {}).get('rate'),
             c.get('throughput'), c.get('latency', {}).get('p99_ms')] for c in d.get('budget', [])]
    out += ['### Latency budget (adaptive batch limits)', table(['budget µs', 'rate', 'bytes/s', 'p99 ms'], rows)]
    return out


def scaling() -> list:
    d = load('divergent_swarm_scaling.json')
    if not d:
        return []
    rows = []
    for c in d.get('cells', []):
        g = c.get('config', {})
        if 'error' in c:
            rows.append([g.get('pages'), g.get('n'), 'ERROR'])
            continue
        a, after = c['appended_64'], c['after_operations']
        rows.append([g['pages'], g['n'], 'distinct' if g.get('distinct') else 'shared',
                     c['admitted']['shared_bytes'], c['admitted']['private_mean'],
                     a['incremental_private_per_drone'], a['python_bytes_per_drone'], c['admission_ms_per_drone'],
                     a['latency'].get('p50_ms'), c['recurrent_latency'].get('p50_ms'), c['peak_rss'],
                     all(v is not False for v in c['integrity'].values())])
    return ['## Divergent swarms over long contexts (R11I)',
            f"Slope of the 64-byte increment against prefix pages: {d.get('increment_vs_prefix')}",
            table(['pages', 'drones', 'contexts', 'shared B', 'private B/drone', '+64 B private', '+64 B Python',
                   'admit ms/drone', 'observe p50 ms', 'recurrent p50 ms', 'peak RSS', 'integrity'], rows)]


def conservation() -> list:
    d = load('output_conservation.json')
    if not d:
        return []
    rows = [[k, v['compared_actions'], v['max_abs_logit_error'], v['max_recurrent_state_error'], v['equal']]
            for k, v in d.get('cases', {}).items()]
    seals = [[k, v['differences_from_r10'], len(v['unexplained_differences']), v['equals_corrected_reference']]
             for k, v in d.get('seal', {}).items()]
    return ['## Output conservation against the R10 commit (R11J)', f"Summary: {d.get('summary')}",
            table(['case', 'actions', 'max logit error', 'max state error', 'equal'], rows),
            '### With seal()', table(['case', 'differences from R10', 'unexplained', 'equals corrected'], seals)]


def device() -> list:
    d = load('device_readiness.json')
    if not d:
        return []
    cpu = d.get('entries', {}).get('cpu', {})
    return ['## Device readiness (R11K)', f"CUDA available: {d.get('cuda_available')}; every CUDA entry BLOCKED "
            'without a device.', '```json\n' + json.dumps(cpu, indent=1)[:3000] + '\n```']


def qualification() -> list:
    path = ROOT / 'evidence' / 'summary.json'
    if not path.is_file():
        return []
    d = json.loads(path.read_text())
    rows = [[r['suite'], r['status'], f"{r['checks_passed']}/{r['checks_total']}", r['blocked']]
            for r in d.get('suites', [])]
    return ['## Qualification', table(['suite', 'status', 'checks', 'blocked'], rows)]


def commits() -> str:
    """The commits the evidence files record, and whether the runtime sources differ between them."""
    seen = sorted({str(json.loads(p.read_text()).get('git', {}).get('commit', ''))[:7]
                   for p in EVIDENCE.glob('*.json')} - {''})
    same = all(subprocess.run(['git', '-C', str(ROOT), 'diff', '--quiet', seen[0], c, '--', 'src', 'Tower', 'OODA',
                               'UCB', 'qualification'], capture_output=True).returncode == 0 for c in seen[1:])
    return (f"Evidence commits: {', '.join(seen)}; runtime sources, conserved trees and suites "
            f"{'identical' if same else 'DIFFER'} across them.")


def main(argv=None) -> int:
    global EVIDENCE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--evidence', default=str(EVIDENCE))
    EVIDENCE = Path(parser.parse_args(argv).evidence)
    head = load('apra_recurrence_performance.json')
    lines = ['# R11 results', '',
             'CPU only, shared virtual machine; latency varies between runs up to about 2×. '
             'Nothing here is a production or hardware qualification.',
             f"Host: {json.dumps(head.get('environment', {}))}", commits()]
    for section in (seal, divergence, geometry, addressing, recurrence, ersa, experts, scheduler, allocation, scaling,
                    conservation, device, qualification):
        lines += ['', *section()]
    (EVIDENCE / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print(f'wrote {EVIDENCE / "RESULTS.md"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
