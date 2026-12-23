#!/usr/bin/env python3
"""Render the R10 measurement files as tables (``evidence/R10/RESULTS.md``).

    python -B tools/swarm_report.py

Reads only the JSON evidence; it measures nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'evidence' / 'R10'


def load(name: str) -> dict:
    path = E / name
    return json.loads(path.read_text()) if path.is_file() else {}


def mib(b) -> str:
    return '' if b is None else f'{b / 2**20:.0f}'


def ms(us) -> str:
    return '' if us is None else f'{us / 1e3:.2f}'


def table(headers: list, rows: list) -> str:
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join('---' for _ in headers) + '|']
    out += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows]
    return '\n'.join(out)


def kind(g: dict) -> str:
    extra = []
    if g.get('mode', 'exact') != 'exact':
        extra.append(g['mode'])
    if g.get('freeze'):
        extra.append('frozen heap')
    if g.get('pages'):
        extra.append(f"{g['pages']} pages")
    name = g.get('config', 'core') + ('' if g.get('identical', True) else ', distinct contexts')
    return name + (f" ({', '.join(extra)})" if extra else '')


def baseline_section(b: dict) -> list:
    rows = []
    for c in b.get('cells', []):
        g = c['config']
        if 'error' in c:
            continue
        variant = 'traced' if g.get('traced') else 'batched admission' if g.get('batched_admission') else 'canonical'
        full = c.get('full', {})
        done = full.get('completion', {})
        rows.append([g['config'], variant, g['n'], 'identical' if g['identical'] else 'distinct', g.get('pages', 32),
                     mib(c['memory_idle']['rss']), mib(full.get('memory_after', {}).get('peak')),
                     full.get('bytes_per_second', ''), ms(done.get('p50_us')), ms(done.get('p99_us')),
                     ms(c['creation']['p50_us']), c.get('temporary', {}).get('peak_live_bytes', '')])
    return ['## Starting runtime (one tower per drone, serial)', f"Commit `{b.get('git', {}).get('commit', '')[:7]}`. "
            f"A second session on one tower: {b.get('multiple_sessions_on_one_tower', {}).get('error', 'supported')}.",
            table(['config', 'execution', 'N', 'contexts', 'pages', 'RSS idle MiB', 'peak MiB', 'bytes/s',
                   'p50 ms', 'p99 ms', 'create p50 ms', 'peak temporary B'], rows)]


def latency_section(s: dict) -> list:
    out = ['## Single-drone complete byte (variants measured in alternating blocks)']
    for c in s.get('cells', []):
        g = c['config']
        rows = [[k, v['p50_us'], v['p95_us'], v['p99_us'], v['max_us'], v['n']]
                for k, v in c.items() if isinstance(v, dict) and 'p50_us' in v]
        out += [f"Intra-op threads: {g.get('threads', 4)}. Times in µs; `observe_64_bytes` is one external "
                f"Observe publication.", table(['variant', 'p50', 'p95', 'p99', 'max', 'samples'], rows)]
        kernels = [[k[:-8], name, v['execute_us_p50'], v['wait_us_p50'], v['apply_us_p50']]
                   for k, d in c.items() if k.endswith('_kernels') for name, v in d.items() if isinstance(v, dict)]
        if kernels:
            out.append(table(['runtime', 'kernel', 'execute p50 µs', 'wait p50 µs', 'apply p50 µs'], kernels))
        out.append(', '.join(f"{k[:-16]} graph build {v} s" for k, v in c.items() if k.endswith('_warm_up_seconds')))
    return out


def scaling_rows(cells: list) -> list:
    rows = []
    for c in cells:
        g = c['config']
        if 'error' in c:
            rows.append([kind(g), g['n'], 'ERROR'] + [''] * 11)
            continue
        f, p = c['full'], c['partial']
        rss = c['memory_idle']['rss']
        rows.append([kind(g), g['n'], mib(rss), mib(f['memory_after']['peak']), f['bytes_per_second'],
                     f['per_drone_bytes_per_second'], ms(f['completion']['p50_us']), ms(f['completion']['p99_us']),
                     f['scheduler_overhead_us_per_byte'], f['fairness_jain'],
                     round(f['bytes_per_second'] / (rss / 2**20), 2), c['creation_ms_per_drone'],
                     p['bytes_per_second'], ms(p['completion']['p50_us'])])
    return rows


def scaling_section(s: dict) -> list:
    return ['## Swarm scaling (closed loop: every active drone requests one byte per round)',
            'Per-drone latency is completion from the round start. `partial` is a quarter of the drones active.',
            table(['configuration', 'N', 'RSS MiB', 'peak MiB', 'bytes/s', 'bytes/s per drone', 'p50 ms', 'p99 ms',
                   'scheduler µs/byte', 'Jain', 'bytes/s per MiB', 'create ms/drone', 'partial bytes/s',
                   'partial p50 ms'], scaling_rows(s.get('cells', [])))]


def saturation_and_pareto(s: dict) -> list:
    points = [(c['config'], c['full'], c['memory_idle']['rss']) for c in s.get('cells', []) if 'error' not in c]
    modes: dict = {}
    for g, f, rss in points:
        if g.get('config', 'core') == 'core' and g.get('identical', True) and not g.get('pages'):
            modes.setdefault((g.get('mode', 'exact'), bool(g.get('freeze'))), []).append((g['n'], f, rss))
    saturation = []
    for (mode, freeze), values in sorted(modes.items()):
        values.sort()
        best = max(f['bytes_per_second'] for _, f, _ in values)
        knee = next(n for n, f, _ in values if f['bytes_per_second'] >= 0.9 * best)
        f = dict((n, f) for n, f, _ in values)[knee]
        saturation.append([mode + (' (frozen heap)' if freeze else ''), best, knee, ms(f['completion']['p50_us']),
                           ms(f['completion']['p99_us'])])
    core = [(g, f, rss) for g, f, rss in points if g.get('config', 'core') == 'core' and g.get('identical', True)
            and g.get('mode', 'exact') == 'exact' and not g.get('pages')]
    front = []
    for g, f, rss in core:
        dominated = any(o['bytes_per_second'] >= f['bytes_per_second'] and o['completion']['p50_us'] <= f['completion']['p50_us']
                        and r2 <= rss and (o['bytes_per_second'], -o['completion']['p50_us'], -r2)
                        != (f['bytes_per_second'], -f['completion']['p50_us'], -rss)
                        for _, o, r2 in core)
        if not dominated:
            front.append([g['n'], f['bytes_per_second'], ms(f['completion']['p50_us']), ms(f['completion']['p99_us']),
                          mib(rss), 'frozen' if g.get('freeze') else ''])
    return ['## Saturation (smallest N within 90% of the mode\'s best aggregate)',
            table(['mode', 'best bytes/s', 'saturation N', 'p50 ms there', 'p99 ms there'], saturation),
            '## Pareto front: exact core mode (throughput up, p50 latency and RSS down)',
            table(['N', 'bytes/s', 'p50 ms', 'p99 ms', 'RSS MiB', 'heap'], sorted(front))]


def context_section(s: dict) -> list:
    rows = []
    for c in s.get('cells', []):
        g = c['config']
        if 'error' in c:
            continue
        values = [c[k]['private_bytes_per_drone_mean'] if k in c else ''
                  for k in ('created', 'with_address_banks', 'after_divergent_append')]
        shared = c['created']['shared_between_drones_bytes']
        rows.append([g['config'], g['n'], g['pages'], 'identical' if g['identical'] else 'distinct',
                     c['raw_context_bytes_per_drone'], *values, shared, c['creation_ms_per_drone']])
    return ['## Resident context memory (storage walk)',
            'Private bytes per drone at creation, with its evidence address bank built, and after each drone '
            'appends its own 64 bytes; shared = storage held by several drones at creation.',
            table(['config', 'N', 'pages', 'contexts', 'raw B/drone', 'private B at creation', 'private B with bank',
                   'private B after divergence', 'shared B', 'create ms/drone'], rows)]


def policy_section(s: dict) -> list:
    rows = []
    for c in s.get('cells', []):
        g = c['config']
        if 'error' in c:
            continue
        rows.append([g['load'], g['policy'] + (f" {g['max_delay_us']:.0f} µs" if g['policy'] == 'bounded' else '')
                     + (' (frozen heap)' if g.get('freeze') else ''), c['offered'], c['completed'], c['dropped'],
                     c['throughput'], ms(c['latency'].get('p50_us')), ms(c['latency'].get('p99_us')),
                     ms(c['queue_wait'].get('p50_us')), ms(c['queue_wait'].get('p99_us')), c['fairness_jain']])
    return ['## Dispatch policies (open loop: Poisson arrivals, 32 drones)',
            f"Load is relative to the closed-loop capacity of {s.get('capacity')} bytes/s. `dropped` counts "
            "backpressure refusals (64 queued requests per drone).",
            table(['load', 'policy', 'offered', 'done', 'dropped', 'bytes/s', 'p50 ms', 'p99 ms', 'wait p50 ms',
                   'wait p99 ms', 'Jain'], rows)]


def workload_section(s: dict) -> list:
    rows = []
    for c in s.get('cells', []):
        g = c['config']
        if 'error' in c:
            rows.append([g['kind'], g['n'], 'ERROR', '', '', '', ''])
            continue
        routes = '; '.join(f"{k} {ms(v.get('p50_us'))}/{ms(v.get('p99_us'))}" for k, v in c['latency_by_route'].items())
        notes = []
        if 'temporal' in c:
            notes.append(f"temporal processed {c['temporal']['processed']}, dropped {c['temporal']['dropped']}")
        if 'drones_created' in c:
            rss = [r >> 20 for r in c['rss_every_10_rounds']]
            notes.append(f"{c['drones_created']} drones created, RSS {rss[0]} → {rss[-1]} MiB (max {max(rss)})")
        rows.append([g['kind'], g['n'], g.get('policy', 'opportunistic'), c['bytes_per_second'], routes,
                     mib(c['memory']['rss']), '; '.join(notes)])
    return ['## Workloads (closed loop; observe and unequal mix in external observations)',
            table(['workload', 'N', 'policy', 'bytes/s', 'p50/p99 ms by route', 'RSS MiB', 'notes'], rows)]


def kernel_sections(k: dict) -> list:
    s = k.get('sections', {})
    out = ['## Kernel study (`tools/kernel_study.py`)']
    if 'vmap' in s:
        out += ['Batched execution against per-row canonical results:',
                table(['variant', 'ms', 'max error', 'exact'],
                      [[name, v['ms'], f"{v['max_error']:.1e}", v['exact']] for name, v in s['vmap'].items()])]
    if 'single_row' in s:
        rows = [[threads, name, v.get('ms', v.get('unsupported', '')), v.get('exact', ''),
                 v.get('build_seconds', '')] for threads, d in s['single_row'].items() for name, v in d.items()]
        out += ['One drone, one byte (decision + ERSA step):', table(['threads', 'variant', 'ms', 'exact', 'build s'],
                                                                     rows)]
    if 'single_row_parts' in s:
        parts = s['single_row_parts']
        names = list(parts['threads1'])
        out += ['The runtime\'s single-row ERSA step, piece by piece (µs, medians):',
                table(['piece'] + list(parts), [[n[:-3]] + [parts[t][n] for t in parts] for n in names])]
    if 'threads' in s:
        rows = [[n, v['threads1_ms'], v['threads2_ms'], v['threads4_ms']] for n, v in s['threads'].items()]
        out += ['Intra-op threads by batch size:', table(['batch', '1 thread ms', '2 threads ms', '4 threads ms'], rows)]
    if 'chunks' in s:
        rows = [[name, v['per_row_ms'], v['batched']['ms'], f"{v['batched']['h_error']:.1e}", v['row_exact']['ms'],
                 f"{v['row_exact']['h_error']:.1e}"] for name, v in s['chunks'].items()]
        out += ['Multi-byte chunks batched: exact for some shapes only, so exact mode ingests one drone at a time.',
                table(['case', 'per-row ms', 'batched ms', 'error', 'row-exact ms', 'error'], rows)]
    if 'temporal' in s:
        t = s['temporal']
        out.append(f"Temporal policy: {t['observe_us_per_sample']} µs per sample (off the byte path). Lag search "
                   f"batched over 64 channels: {t['lag_search']['batched_ms']} ms vs {t['lag_search']['loop_ms']} ms "
                   f"in a loop (exact: {t['lag_search']['exact']}); batched dot products exact: "
                   f"{t['dot_products']}.")
    if 'evidence_encoder' in s:
        rows = [[name, v['separate_ms'], v['batched_ms'], f"{v['max_error']:.1e}"]
                for name, v in s['evidence_encoder'].items()]
        out += ['Evidence-hop candidate encoder across drones (not used: the error changes each drone\'s result):',
                table(['case', 'separate ms', 'batched ms', 'max error'], rows)]
    heap = [[name, v['round_p50_ms'], v['round_p99_ms'], v['round_max_ms'], v['gc_ms_per_round'],
             v['max_pause_ms_by_generation']['2'], v['frozen_objects']] for name, v in
            ((n, s[n]) for n in ('heap', 'heap_frozen') if n in s)]
    if heap:
        out += ['Cyclic GC in 256-drone rounds:', table(['case', 'round p50 ms', 'p99 ms', 'max ms', 'gc ms/round',
                                                         'max gen-2 pause ms', 'frozen objects'], heap)]
    return out


def ownership_section(r: dict) -> list:
    rows = []
    for key, m in r.get('measured', {}).items():
        private = list(m['private_bytes_per_drone'].values())
        rows.append([key, m['tower_bytes'], max(private), min(private), m['shared_between_drones_bytes'],
                     m['duplicated_content_redundant_bytes']])
    return ['## Storage ownership (`RUNTIME_OWNERSHIP.json`)',
            table(['case', 'tower B', 'private B max', 'private B min', 'shared between drones B',
                   'redundant identical content B'], rows)]


def profile_section(p: dict) -> list:
    if not p:
        return []
    rows = [[name[1:], v['round_ms'], v['formation_us_p50'], v['formation_us_p99'], f"{v['kernel_share']:.0%}",
             f"{v['apply_share']:.0%}", v['other_us_per_byte'], v['minor_faults_per_round']]
            for name, v in p['rounds'].items()]
    a = p['allocator']
    alloc = [[name, x['round_p50_ms'], x['minor_faults_per_round'], mib(x['rss'])] for name in ('default', 'tuned')
             for x in a[name]]
    return ['## Scheduler and allocation profile (`tools/scheduler_profile.py`)',
            table(['drones', 'round ms', 'formation p50 µs', 'formation p99 µs', 'kernels', 'bookkeeping',
                   'other µs/byte', 'minor faults/round'], rows),
            f"Python heap per idle drone: {p['python_heap_bytes_per_drone']} B. Keeping large buffers "
            f"(`{a['environment_variable']}`), 256 drones, alternated runs:",
            table(['allocator', 'round p50 ms', 'minor faults/round', 'RSS MiB'], alloc)]


def sharing_section(m: dict) -> list:
    rows = []
    for name, c in m.get('components', {}).items():
        modes = c.get('modes', {})
        cells = []
        for mode in ('independent', 'serial', 'interleaved', 'batched', 'concurrent'):
            v = modes.get(mode, {})
            exact = v.get('exact')
            cells.append('n/a' if exact is None else f"{'exact' if exact else 'DIFFERS'} {v.get('us_per_item', '')}")
        rows.append([name, c.get('verdict', ''), *cells])
    return ['## Component sharing (`COMPONENT_SHARING_MATRIX.json`; µs per item)',
            table(['component', 'verdict', 'independent', 'serial', 'interleaved', 'batched', 'concurrent'], rows),
            f"Module attributes changed by execution: {m.get('module_attributes_changed_by_execution')}."]


def main() -> int:
    bench = load('swarm_benchmark.json')
    sections = bench.get('sections', {})
    env = next((v['environment'] for v in sections.values() if 'environment' in v), bench.get('environment', {}))
    commits = sorted({v.get('git', {}).get('commit', '')[:7] for v in sections.values()})
    out = ['# R10 measured results', 'Generated by `tools/swarm_report.py` from the JSON files beside this one. '
           'CPU only, one shared virtual machine: expect run-to-run variation; compare variants within one table.',
           f"Host: {env.get('cpu_count')} CPUs, {env.get('platform')}, Python {env.get('python')}, torch "
           f"{env.get('torch')}, CUDA {env.get('torch_cuda_available')}. Benchmark commits: {', '.join(commits)}."]
    out += baseline_section(load('baseline.json'))
    out += latency_section(sections.get('latency', {}))
    out += scaling_section(sections.get('scaling', {}))
    out += saturation_and_pareto(sections.get('scaling', {}))
    out += context_section(sections.get('context', {}))
    out += policy_section(sections.get('policies', {}))
    out += workload_section(sections.get('workload', {}))
    out += ownership_section(load('RUNTIME_OWNERSHIP.json'))
    out += sharing_section(load('COMPONENT_SHARING_MATRIX.json'))
    out += kernel_sections(load('kernel_study.json'))
    out += profile_section(load('scheduler_profile.json'))
    (E / 'RESULTS.md').write_text('\n\n'.join(out) + '\n')
    print(f'wrote {E / "RESULTS.md"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
