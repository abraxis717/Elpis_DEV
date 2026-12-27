"""R17 runtime: the reference native swarm against the packed executor, on CPU (or CUDA when present).

python -B tools/r17_runtime.py parity NAME SEED --cache DIR --r13 DIR --out FILE
python -B tools/r17_runtime.py closed NAME SEED --mode reference|packed --size N --threads T --work mixed|d0|d1|...
python -B tools/r17_runtime.py open NAME SEED --mode ... --size N --load 0.5 --seconds S
python -B tools/r17_runtime.py components NAME SEED --mode ... --size N
python -B tools/r17_runtime.py memory NAME SEED --size N
python -B tools/r17_runtime.py cuda NAME SEED --size N
python -B tools/r17_runtime.py regression NAME SEED --size N --work d0   # packed NAME against the packed parent
python -B tools/r17_runtime.py matrix NAME,CAND SEED --out DIR  # every predeclared cell, one process each
python -B tools/r17_runtime.py report NAME SEED --out FILE --from DIR    # the cells as one report with verdicts

A byte is complete when it is committed; in a tick every ready drone's byte completes with the tick. Trace
collection (``components``) is separate from timing runs.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r17_experiments as experiments                                           # noqa: E402
from r16_profile import PeakBytes                                               # noqa: E402
from elpis_unified.native import engine, harp, memory, packed, r17, session, tasks   # noqa: E402
from elpis_unified.relational import faculties as ops                           # noqa: E402

MIXED = (('lookup', {}), ('chain', {}), ('register_lookup', {}), ('movedq', {'ask_rate': 0.2}),
         ('equal', {'ask_rate': 0.2}), ('counted', {'ask_rate': 0.2}))
DEPTHS = {'d0': ('local', {}), 'd1': ('lookup', {}), **{f'd{k}': ('tchain', {'depths': (k,), 'ask_rate': 0.2})
                                                        for k in (2, 4, 8, 16)}}
SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def load(args):
    tower, info = experiments.load(args.cache, args.name, args.seed, args.r13)
    return tower, info


def episodes(work: str, size: int, length: int) -> list:
    out = []
    for i in range(size):
        family, options = MIXED[i % len(MIXED)] if work == 'mixed' else DEPTHS[work]
        out.append(tasks.make(family, 80_000 + i, 1, length=length, **options))
    return out


def make(mode: str, tower, capacity: int):
    opt = engine.options()
    if mode == 'reference':
        return session.NativeSwarm(tower, capacity, opt)
    return packed.PackedNativeSwarm(tower, capacity, opt)


def stats(values: list, *, ci: bool = True) -> dict:
    if not values:
        return {'n': 0}
    t = torch.tensor(values, dtype=torch.float64) * 1e6
    q = lambda p: float(torch.quantile(t, p))                                                   # noqa: E731
    out = {'n': len(values), 'p50_us': round(q(0.5), 1), 'p95_us': round(q(0.95), 1), 'p99_us': round(q(0.99), 1),
           'max_us': round(float(t.max()), 1), 'mean_us': round(float(t.mean()), 1),
           'over_1s': int((t > 1e6).sum()), 'over_10ms': int((t > 1e4).sum())}
    if ci and len(values) > 1:
        g = torch.Generator().manual_seed(0)
        draws = t[torch.randint(len(t), (200, len(t)), generator=g)].median(1).values
        out['p50_ci95_us'] = [round(float(torch.quantile(draws, p)), 1) for p in (0.025, 0.975)]
    return out


def drive(swarm, drones: list, eps: list, tick: int) -> tuple:
    step = swarm.prepare(drones)
    swarm.commit({d: step[d][0] for d in drones}, {d: int(ep.x[0, tick + 1]) for d, ep in zip(drones, eps)})
    return step


def closed(args) -> dict:
    torch.set_num_threads(args.threads)
    tower, info = load(args)
    size, ticks, warm = args.size, args.ticks, args.warm
    eps = episodes(args.work, size, ticks + warm + 2)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    swarm = make(args.mode, tower, size + 4)
    drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
    latencies, by_reads = [], collections.defaultdict(list)
    reads = engaged = revisions = steps = right = asked = 0
    cold = None
    for tick in range(ticks + warm):
        start = time.perf_counter()
        step = drive(swarm, drones, eps, tick)
        took = time.perf_counter() - start
        if tick == 0:
            cold = took
        if tick < warm:
            continue
        latencies.append(took)
        for d, ep in zip(drones, eps):
            _, logits, report = step[d]
            reads += report['reads']
            engaged += report['engaged']
            steps += len(report['ops'])
            revisions += sum(o == 3 for o in report['ops'])
            if size == 1:
                by_reads[report['reads']].append(took)
            if bool(ep.mask[0, tick]):
                asked += 1
                right += int(logits[0].argmax()) == int(ep.y[0, tick])
    total = sum(latencies)
    for d in drones:
        swarm.retire(d)
    return {'arm': args.name, 'mode': args.mode, 'work': args.work, 'size': size, 'threads': args.threads,
            'ticks': ticks, 'bytes': size * ticks, 'bytes_per_s': round(size * ticks / total, 2),
            'byte_latency': stats(latencies), 'cold_first_tick_us': round(cold * 1e6, 1),
            'by_reads': {str(k): stats(v) for k, v in sorted(by_reads.items())},
            'engaged_per_byte': round(engaged / (size * ticks), 4), 'reads_per_byte': round(reads / (size * ticks), 4),
            'logical_steps_per_byte': round(steps / (size * ticks), 4), 'revisions': revisions,
            'asked': asked, 'accuracy_on_asked': round(right / asked, 4) if asked else None,
            'rss_before_mb': round(rss0 / 1024, 1),
            'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}


def open_loop(args) -> dict:
    """Open-loop Poisson arrivals in virtual time with real service times: each ready set is one tick."""
    torch.set_num_threads(args.threads)
    tower, _ = load(args)
    size = args.size
    length = 512
    eps = episodes(args.work, size, length)
    swarm = make(args.mode, tower, size + 4)
    drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
    position = [0] * size
    warm = []
    for tick in range(14):
        start = time.perf_counter()
        drive(swarm, drones, eps, tick)
        warm.append(time.perf_counter() - start)
    position = [14] * size
    mean_tick = sum(warm[2:]) / len(warm[2:])                # after two cold ticks
    saturation = size / mean_tick                            # closed-loop bytes per second, every drone ready
    rate = args.load * saturation / size                    # per drone
    rng = random.Random(7)
    arrival = [rng.expovariate(rate) for _ in range(size)]
    now, responses, waits, served, began, ticks_took = 0.0, [], [], 0, time.perf_counter(), []
    while now < args.seconds and time.perf_counter() - began < args.budget and max(position) < length - 2:
        ready = [i for i in range(size) if arrival[i] <= now]
        if not ready:
            now = min(arrival)
            continue
        start = time.perf_counter()
        ids = [drones[i] for i in ready]
        step = swarm.prepare(ids)
        swarm.commit({d: step[d][0] for d in ids},
                     {drones[i]: int(eps[i].x[0, position[i] + 1]) for i in ready})
        took = time.perf_counter() - start
        ticks_took.append(took)
        for i in ready:
            waits.append(now - arrival[i])
            responses.append(now + took - arrival[i])
            arrival[i] += rng.expovariate(rate)
            position[i] += 1
        served += len(ready)
        now += took
    backlog = sum(a <= now for a in arrival)
    for d in drones:
        swarm.retire(d)
    return {'arm': args.name, 'mode': args.mode, 'work': args.work, 'size': size, 'threads': args.threads,
            'offered_load_fraction': args.load, 'offered_bytes_per_s': round(rate * size, 2),
            'saturation_estimate_bytes_per_s': round(saturation, 2), 'virtual_seconds': round(now, 2),
            'served': served, 'response': stats(responses), 'wait': stats(waits), 'tick': stats(ticks_took, ci=False),
            'throughput_bytes_per_s': round(served / now, 2) if now else None,
            'starved_fraction_over_4_services': round(sum(w > 4 * mean_tick for w in waits) / max(1, len(waits)), 4),
            'ready_at_end': backlog}


class Timers:
    def __init__(self):
        self.total = collections.defaultdict(float)
        self.calls = collections.Counter()
        self.undo: list = []

    def wrap(self, owner, attribute: str, label: str) -> None:
        inner = getattr(owner, attribute)

        def timed(*a, **kw):
            start = time.perf_counter()
            try:
                return inner(*a, **kw)
            finally:
                self.total[label] += time.perf_counter() - start
                self.calls[label] += 1
        self.undo.append((owner, attribute, inner, attribute in vars(owner)))
        setattr(owner, attribute, timed)

    def restore(self) -> None:
        for owner, attribute, inner, was_own in reversed(self.undo):
            if was_own:
                setattr(owner, attribute, inner)
            else:
                delattr(owner, attribute)


def components(args) -> dict:
    torch.set_num_threads(args.threads)
    tower, _ = load(args)
    nat = tower.relational.native
    size, ticks = args.size, args.ticks
    eps = episodes(args.work, size, ticks + args.warm + 2)
    swarm = make(args.mode, tower, size + 4)
    drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
    for tick in range(args.warm):
        drive(swarm, drones, eps, tick)
    rows = collections.Counter()
    inner_act = engine.act

    def counted(tower_, tables, batch, *a, **kw):
        rows['native_action'] += int(batch['h0'].shape[0])
        return inner_act(tower_, tables, batch, *a, **kw)

    engine.act = counted
    t = Timers()
    t.wrap(swarm.runtime, 'propose', 'validate_and_queue')
    t.wrap(swarm.runtime, 'run', 'direct_path_and_commit_runtime')
    t.wrap(swarm.runtime, 'commit', 'commit_tickets')
    t.wrap(engine, 'act', 'native_action_total')
    if args.mode == 'reference':
        t.wrap(session.NativeState, 'perceive', 'native_perception_total')
        t.wrap(session, 'act_batch', 'batched_act_total')
        t.wrap(session.NativeState, 'advance', 'state_advance')
    else:
        t.wrap(swarm, '_perceive', 'native_perception_total')
        t.wrap(swarm, 'act', 'batched_act_total')
        t.wrap(swarm, 'advance', 'state_advance')
    for attribute, label in (('orient_step', 'kernel_ersa_step'), ('refine', 'kernel_apra_refine')):
        t.wrap(ops, attribute, label)
    t.wrap(memory.Bank, 'step', 'kernel_bank')
    for attribute in ('query_keys', 'rank'):
        t.wrap(harp, attribute, f'kernel_harp_{attribute}')
    for attribute, label in (('memory_ops', 'adapter_memory'), ('request', 'adapter_orient'),
                             ('interpret', 'adapter_observe'), ('apra_inputs', 'adapter_apra'),
                             ('revise', 'adapter_revision'), ('relation', 'adapter_compute'),
                             ('point', 'adapter_output'), ('compose', 'adapter_composer'),
                             ('next_operation', 'adapter_decide')):
        t.wrap(nat, attribute, label)
    if getattr(nat, 'r17', None) is not None:
        for attribute, label in (('compose', 'adapter_composer'), ('decide', 'adapter_decide')):
            t.wrap(r17, attribute, label)
        t.wrap(r17.Rows, 'read', 'reader')
    t.wrap(tower, 'act', 'frozen_decode')
    engaged = 0
    start = time.perf_counter()
    for tick in range(args.warm, args.warm + ticks):
        step = drive(swarm, drones, eps, tick)
        engaged += sum(step[d][2]['engaged'] for d in drones)
    wall = time.perf_counter() - start
    t.restore()
    engine.act = inner_act
    per_tick = {k: round(v / ticks * 1e6, 1) for k, v in sorted(t.total.items())}
    top = ('validate_and_queue', 'direct_path_and_commit_runtime', 'commit_tickets', 'batched_act_total',
           'state_advance')
    per_tick['gather_scatter_and_reports'] = round((t.total['batched_act_total'] - t.total['native_perception_total']
                                                    - t.total['native_action_total']) / ticks * 1e6, 1)
    per_tick['python_outside_these'] = round((wall - sum(t.total[k] for k in top)) / ticks * 1e6, 1)
    start = time.perf_counter()
    for d in drones:
        swarm.retire(d)
    per_tick['cleanup_all_drones_once'] = round((time.perf_counter() - start) * 1e6, 1)
    return {'arm': args.name, 'mode': args.mode, 'work': args.work, 'size': size, 'threads': args.threads,
            'ticks': ticks, 'wall_us_per_tick': round(wall / ticks * 1e6, 1), 'us_per_tick': per_tick,
            'calls_per_tick': {k: round(v / ticks, 2) for k, v in sorted(t.calls.items())},
            'engaged_rows': engaged, 'native_action_rows': rows['native_action'],
            'unengaged_rows_reaching_native_actions': rows['native_action'] - engaged,
            'reader_calls': t.calls['reader']}


def regression(args) -> dict:
    """The packed parent against packed NAME on the same bytes in one process, alternating which goes first."""
    torch.set_num_threads(args.threads)
    size, ticks, warm = args.size, args.ticks, args.warm
    eps = episodes(args.work, size, ticks + warm + 2)
    swarms = {}
    for label, name in (('parent', 'parent'), ('candidate', args.name)):
        tower, _ = experiments.load(args.cache, name, args.seed, args.r13)
        swarm = make('packed', tower, size + 4)
        swarms[label] = (swarm, [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps])
    times = {label: [] for label in swarms}
    engaged = collections.Counter()
    for tick in range(ticks + warm):
        for label in (('parent', 'candidate') if tick % 2 == 0 else ('candidate', 'parent')):
            swarm, drones = swarms[label]
            start = time.perf_counter()
            step = drive(swarm, drones, eps, tick)
            took = time.perf_counter() - start
            if tick >= warm:
                times[label].append(took)
                engaged[label] += sum(step[d][2]['engaged'] for d in drones)
    return {'arm': args.name, 'work': args.work, 'size': size, 'threads': args.threads, 'ticks': ticks,
            'parent': stats(times['parent'], ci=False), 'candidate': stats(times['candidate'], ci=False),
            'ratios': [round(c / p, 5) for p, c in zip(times['parent'], times['candidate'])],
            'engaged_rows': dict(engaged)}


TOLERANCE = 1.05                                             # PLAN_AMENDMENT_5.md


def pooled(trials: list, draws: int = 2000) -> dict:
    """Median candidate/parent time over paired ticks; bootstrap over processes, then pairs."""
    g = random.Random(0)
    medians = []
    for _ in range(draws):
        picked = [trials[g.randrange(len(trials))] for _ in trials]
        medians.append(statistics.median(r[g.randrange(len(r))] for r in picked for _ in r))
    medians.sort()
    low, high = medians[int(0.025 * draws)], medians[int(0.975 * draws) - 1]
    verdict = 'PASS' if high <= TOLERANCE else 'FAIL' if low > TOLERANCE else 'INCONCLUSIVE'
    return {'processes': len(trials), 'pairs': sum(map(len, trials)),
            'median_ratio': round(statistics.median(v for r in trials for v in r), 4),
            'ci95': [round(low, 4), round(high, 4)], 'tolerance': TOLERANCE, 'verdict': verdict}


def matrix_report(args) -> dict:
    """One report from the matrix cells, with the verdicts of PLAN_AMENDMENT_5.md."""
    cells = {p.stem: json.loads(p.read_text()) for p in sorted(args.source.glob('*.json'))}
    out: dict = {'closed': {}, 'open': {}, 'components': {}, 'memory': {}, 'parity': {}, 'regression': {},
                 'by_reads': {}, 'target_us': 1000}
    trials: dict = collections.defaultdict(list)
    for stem, cell in cells.items():
        kind = stem.split('_')[0]
        if kind == 'closed':
            lat = cell['byte_latency']
            out['closed'][stem[7:]] = {
                **{k: lat.get(k) for k in ('n', 'p50_us', 'p50_ci95_us', 'p95_us', 'p99_us', 'max_us', 'over_10ms',
                                           'over_1s')},
                **{k: cell[k] for k in ('bytes_per_s', 'cold_first_tick_us', 'reads_per_byte', 'engaged_per_byte',
                                        'logical_steps_per_byte', 'revisions', 'accuracy_on_asked', 'peak_rss_mb')},
                'p50_under_target': lat['p50_us'] < out['target_us']}
            if cell.get('by_reads'):
                out['by_reads'][stem[7:]] = cell['by_reads']
        elif kind == 'regression':
            trials[(cell['arm'], cell['size'])].append(cell)
        elif kind in ('open', 'components', 'memory', 'parity'):
            out[kind][stem[len(kind) + 1:]] = cell
    for (name, size), found in sorted(trials.items()):
        out['regression'][f'{name}_{size}'] = {
            **pooled([c['ratios'] for c in found]),
            'parent_p50_us': [c['parent']['p50_us'] for c in found],
            'candidate_p50_us': [c['candidate']['p50_us'] for c in found],
            'engaged_rows': [c['engaged_rows'] for c in found]}
    out['unengaged_rows_reaching_native_actions'] = sum(
        abs(c.get('unengaged_rows_reaching_native_actions', 0)) for c in out['components'].values())
    return out


def memory_report(args) -> dict:
    torch.set_num_threads(1)
    tower, _ = load(args)
    weights = sum(p.numel() * p.element_size() for p in tower.parameters())
    buffers = sum(b.numel() * b.element_size() for b in tower.buffers())
    eps = episodes('mixed', args.size, 24)
    rows = {}
    for mode in ('reference', 'packed'):
        tracemalloc.start()
        swarm = make(mode, tower, args.size + 4)
        drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
        for tick in range(4):
            drive(swarm, drones, eps, tick)
        heap = tracemalloc.get_traced_memory()[0]
        tracemalloc.stop()
        with PeakBytes() as meter:
            for tick in range(4, 8):
                drive(swarm, drones, eps, tick)
        churn = []
        for k in range(32):
            start = time.perf_counter()
            swarm.retire(drones[k % len(drones)])
            drones[k % len(drones)] = swarm.create(eps[k % len(eps)].pages[0], 65)
            churn.append(time.perf_counter() - start)
        if mode == 'packed':
            per_drone = swarm.private_bytes()
        else:
            s = swarm.states[drones[0]]
            size = lambda x: x.numel() * x.element_size()                                         # noqa: E731
            per_drone = sum(size(x) for x in (s.bank.state, s.bank.tags, s.bank.age, s.table.keys, s.table.mask,
                                              s.table.pages, s.pages)) + sum(size(x) for x in s.state.cells) + \
                sum(size(x) for x in s.state.tails if x is not None)
        rows[mode] = {'private_tensor_bytes_per_drone': int(per_drone), 'python_heap_bytes': int(heap),
                      'peak_temporary_tensor_bytes': int(meter.peak), 'retire_create': stats(churn, ci=False),
                      'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
        for d in drones:
            swarm.retire(d)
    return {'arm': args.name, 'size': args.size, 'unique_weight_bytes': weights, 'buffer_bytes': buffers,
            'modes': rows, 'transaction_scratch_bytes_event_rows': (r17.K * tower.relational.native.config.width * 4)
            if getattr(getattr(tower.relational.native, 'r17', None), 'reader', 'none') != 'none' else 0}


def parity(args) -> dict:
    torch.set_num_threads(1)
    tower, info = load(args)
    eps = [ep for work in ('mixed', 'd2', 'd4', 'd8', 'd16') for ep in episodes(work, 4, 40)]
    logs = {}
    for mode in ('reference', 'packed'):
        swarm = make(mode, tower, len(eps) + 4)
        drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
        log = []
        for tick in range(39):
            step = drive(swarm, drones, eps, tick)
            log += [(step[d][2]['engaged'], step[d][2]['status'], step[d][2]['reads'], step[d][2]['ops'],
                     step[d][2]['keys'], step[d][1]) for d in drones]
        logs[mode] = log
    a, b = logs['reference'], logs['packed']
    return {'arm': args.name, 'drone_steps': len(a), 'discrete_mismatches': sum(x[:5] != y[:5] for x, y in zip(a, b)),
            'bit_equal_logits': sum(bool(torch.equal(x[5], y[5])) for x, y in zip(a, b)),
            'engaged': sum(x[0] for x in a), 'reads': sum(x[2] for x in a)}


def cuda(args) -> dict:
    if not torch.cuda.is_available():
        return {'status': 'BLOCKED', 'reason': 'no CUDA device in this environment; RTX PRO 4000 Blackwell '
                'qualification needs that hardware. The packed executor keeps every per-drone array contiguous and '
                'is the unit to place on the device; the native engine still creates working tensors on the default '
                'device and must be run under torch.set_default_device with a device generator.'}
    device = torch.device('cuda')
    torch.set_default_device(device)
    tower, _ = load(args)
    tower.to(device)
    eps = episodes('mixed', args.size, args.ticks + 4)
    swarm = packed.PackedNativeSwarm(tower, args.size + 4, engine.options(), exact=False)
    drones = [swarm.create(ep.pages[0].to(device), int(ep.x[0, 0])) for ep in eps]
    torch.cuda.reset_peak_memory_stats(device)
    latencies = []
    for tick in range(args.ticks + 2):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        drive(swarm, drones, eps, tick)
        torch.cuda.synchronize(device)
        if tick >= 2:
            latencies.append(time.perf_counter() - start)
    return {'status': 'MEASURED', 'device': torch.cuda.get_device_name(device), 'size': args.size,
            'byte_latency': stats(latencies), 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device)}


def temporal(args) -> dict:
    """Actual influence of the optional temporal conditioning: the same streams with and without a publication of
    signal +1 or -1 every ``PERIOD`` bytes (stand-in publications: no live forecaster is available here)."""
    from elpis_unified.temporal import Publication
    PERIOD = 8
    torch.set_num_threads(args.threads)
    tower, info = load(args)
    eps = episodes(args.work, args.size, args.ticks + 2)

    def run(signal):
        swarm = make(args.mode, tower, args.size + 4)
        drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
        log = []
        for tick in range(args.ticks):
            if signal is not None and tick % PERIOD == 0:
                number = tick // PERIOD + 1
                for d in drones:
                    swarm.condition(d, Publication(number, tick, number, 0, 0.0, 0.0, signal, -1, PERIOD))
            step = drive(swarm, drones, eps, tick)
            log.extend((step[d][2]['engaged'], step[d][2]['status'], step[d][2]['ops'], step[d][2]['keys'], step[d][1])
                       for d in drones)
        return log

    plain = run(None)
    result = {'arm': args.name, 'seed': args.seed, 'checkpoint': info.get('checkpoint'), 'work': args.work,
              'streams': args.size, 'bytes': len(plain), 'period': PERIOD, 'signals': {}}
    for signal in (0.0, 1.0, -1.0):
        got = run(signal)
        result['signals'][str(signal)] = {
            'engagement_changed': sum(a[0] != b[0] for a, b in zip(plain, got)),
            'status_changed': sum(a[1] != b[1] for a, b in zip(plain, got)),
            'operations_changed': sum(a[2] != b[2] for a, b in zip(plain, got)),
            'operands_changed': sum(a[3] != b[3] for a, b in zip(plain, got)),
            'byte_changed': sum(int(a[4].argmax()) != int(b[4].argmax()) for a, b in zip(plain, got)),
            'logit_delta_max': max(float((a[4] - b[4]).abs().max()) for a, b in zip(plain, got))}
    return result


def matrix_cells(name: str) -> list:
    """The predeclared CPU cells. The candidate adds eager and packed cells at three sizes."""
    cells = []
    for threads in (1, 4):
        for mode in ('reference', 'packed'):
            for size in SIZES:
                cells.append(('closed', name, mode, size, threads, 'mixed'))
    for work in ('d0', 'd1', 'd2', 'd4', 'd8', 'd16'):
        for mode in ('reference', 'packed'):
            for size in (1, 16, 256):
                cells.append(('closed', name, mode, size, 1, work))
    for size in (16, 256):
        for mode in ('reference', 'packed'):
            for load_ in (0.5, 0.9):
                cells.append(('open', name, mode, size, 1, 'mixed', load_))
    for size in (1, 16, 256):
        for mode in ('reference', 'packed'):
            cells.append(('components', name, mode, size, 1, 'mixed'))
    cells.append(('memory', name, 'packed', 256, 1, 'mixed'))
    return cells


def matrix(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    names = args.name.split(',')
    cells = matrix_cells(names[0])
    for name in names[1:]:                                  # candidates: eager and packed at three sizes
        cells += [('closed', name, mode, size, 1, 'mixed') for size in (1, 16, 256) for mode in ('reference', 'packed')]
        cells += [('components', name, 'packed', 256, 1, 'mixed'), ('components', name, 'packed', 256, 1, 'd0'),
                  ('memory', name, 'packed', 256, 1, 'mixed'), ('parity', name, 'packed', 20, 1, 'mixed')]
    # the direct-path regression (and a parent-against-parent run for the noise floor), five processes each
    cells += [('regression', name, 'packed', size, 1, 'd0', trial) for name in (names[0], *names[1:])
              for size in (1, 256) for trial in range(5)]
    cells.append(('parity', names[0], 'packed', 20, 1, 'mixed'))
    for cell in cells:
        kind, name, mode, size, threads, work = cell[:6]
        ticks = 64 if size == 1 else 24 if size <= 64 else 8 if size <= 256 else 4
        if kind == 'regression':
            ticks = 200 if size == 1 else 16
        out = args.out / f'{"_".join(str(c) for c in cell)}.json'
        if out.exists():
            continue
        line = [sys.executable, '-B', str(Path(__file__).resolve()), kind, name, str(args.seed), '--cache',
                str(args.cache), '--r13', str(args.r13), '--mode', mode, '--size', str(size), '--threads',
                str(threads), '--work', work, '--ticks', str(ticks), '--warm', '2', '--out', str(out)]
        if kind == 'open':
            line += ['--load', str(cell[6]), '--seconds', '120', '--budget', '90']
        started = time.time()
        code = subprocess.run(line, timeout=3600).returncode
        print(out.name, 'exit', code, round(time.time() - started, 1), 's', flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('parity', 'closed', 'open', 'components', 'memory', 'cuda', 'temporal',
                                            'regression', 'matrix', 'report'))
    parser.add_argument('name')
    parser.add_argument('seed', type=int)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--mode', default='packed', choices=('reference', 'packed'))
    parser.add_argument('--size', type=int, default=16)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--work', default='mixed', choices=('mixed', *DEPTHS))
    parser.add_argument('--ticks', type=int, default=24)
    parser.add_argument('--warm', type=int, default=2)
    parser.add_argument('--load', type=float, default=0.5)
    parser.add_argument('--seconds', type=float, default=120.0)
    parser.add_argument('--budget', type=float, default=90.0)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--from', dest='source', type=Path, help='the matrix directory (report)')
    args = parser.parse_args(argv)
    if args.command == 'matrix':
        matrix(args)
        return 0
    report = {'parity': parity, 'closed': closed, 'open': open_loop, 'components': components,
              'memory': memory_report, 'cuda': cuda, 'temporal': temporal, 'regression': regression,
              'report': matrix_report}[args.command](args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(args.command, args.mode, args.size, args.work, 'done', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
