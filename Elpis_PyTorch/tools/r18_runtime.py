"""R18 runtime measurements: SI off / inactive / active / trained, per component, per swarm size (CPU).

python -B tools/r18_runtime.py closed CONFIG SEED --size N --threads T --work mixed|d0|d2|... --mode packed|reference
python -B tools/r18_runtime.py components CONFIG SEED --size N --mode packed
python -B tools/r18_runtime.py memory CONFIG SEED --size N
python -B tools/r18_runtime.py parity CONFIG SEED
python -B tools/r18_runtime.py session CONFIG SEED --work mixed       # ERSA sharing on and off, one session
python -B tools/r18_runtime.py matrix CONFIGS SEED --out DIR          # every cell, one process each
python -B tools/r18_runtime.py report DIR --out FILE

CONFIG: ``off`` (the parent), ``inactive:ARM`` (the arm's modules attached and removed at run time), ``active:ARM``
(attached, untrained: the same decisions and bytes as ``off``, every computation run), ``trained:ARM`` (its
checkpoint). All need ``--cache --r13 --base``. A byte is complete when it is committed.
"""
from __future__ import annotations

import argparse
import collections
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r17_runtime as base                                                      # noqa: E402
import r18_experiments as experiments                                           # noqa: E402
from r16_profile import PeakBytes                                               # noqa: E402
from elpis_unified.native import engine, harp, memory, packed, session          # noqa: E402
from elpis_unified.relational import faculties as ops                           # noqa: E402
from elpis_unified.si import attention as si_attention, attach as si_attach, core as si_core   # noqa: E402
from elpis_unified.si.config import SIConfig                                    # noqa: E402
from elpis_unified.swarm import ops as swarm_ops                                # noqa: E402

SIZES = {1: (300, 20), 2: (200, 12), 4: (120, 10), 8: (80, 8), 16: (48, 6), 32: (40, 5), 64: (32, 4),
         128: (20, 4), 256: (12, 3), 512: (8, 3), 1024: (6, 2)}                  # size: (ticks, warm)


def load(args) -> tuple:
    """The tower of a CONFIG and the engine options it runs with."""
    kind, _, arm = args.config.partition(':')
    if kind == 'trained':
        tower, _ = experiments.load(arm, args.seed, args.cache, args.r13, args.base)
        return tower, engine.options()
    tower, _ = experiments.load('parent', args.seed, args.cache, args.r13, args.base)
    if kind == 'off':
        return tower, engine.options()
    spec = experiments.spec_of(arm)
    si = SIConfig.from_dict(spec['si']) if spec.get('si') else None
    si_attach.attach(tower, si=si, sufficiency=spec.get('sufficiency') or 'none', seed=args.seed)
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    removed = ('si', 'sufficiency') if kind == 'inactive' else ()
    return tower, engine.options(ablate=removed)


def make(mode: str, tower, capacity: int, opt):
    if mode == 'reference':
        return session.NativeSwarm(tower, capacity, opt)
    return packed.PackedNativeSwarm(tower, capacity, opt)


def closed(args) -> dict:
    torch.set_num_threads(args.threads)
    tower, opt = load(args)
    size = args.size
    ticks, warm = SIZES[size]
    eps = base.episodes(args.work, size, ticks + warm + 2)
    swarm = make(args.mode, tower, size + 4, opt)
    drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
    times, engaged, reads, right, asked, cold = [], 0, 0, 0, 0, None
    for tick in range(ticks + warm):
        start = time.perf_counter()
        step = base.drive(swarm, drones, eps, tick)
        took = time.perf_counter() - start
        cold = took if cold is None else cold                       # the first tick after the drones are created
        if tick < warm:
            continue
        times.append(took)
        for d, ep in zip(drones, eps):
            _, logits, report = step[d]
            engaged += report['engaged']
            reads += report['reads']
            if bool(ep.mask[0, tick]):
                asked += 1
                right += int(logits[0].argmax()) == int(ep.y[0, tick])
    for d in drones:
        swarm.retire(d)
    total = sum(times)
    return {'config': args.config, 'mode': args.mode, 'work': args.work, 'size': size, 'threads': args.threads,
            'ticks': ticks, 'bytes_per_s': round(size * ticks / total, 2), 'tick_latency': base.stats(times),
            'cold_first_tick_us': round(cold * 1e6, 1),
            'engaged_per_byte': round(engaged / (size * ticks), 4), 'reads_per_byte': round(reads / (size * ticks), 4),
            'accuracy_on_asked': round(right / asked, 4) if asked else None,
            'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}


def components(args) -> dict:
    torch.set_num_threads(args.threads)
    tower, opt = load(args)
    nat = tower.relational.native
    size = args.size
    ticks, warm = SIZES[size]
    eps = base.episodes(args.work, size, ticks + warm + 2)
    swarm = make(args.mode, tower, size + 4, opt)
    drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
    for tick in range(warm):
        base.drive(swarm, drones, eps, tick)
    timers, samples = base.Timers(), collections.defaultdict(list)
    ersa_rows, si_rows, inside = collections.Counter(), collections.Counter(), [False]

    def sampled(owner, attribute, label):
        inner = getattr(owner, attribute)

        def timed(*a, **kw):
            start = time.perf_counter()
            try:
                return inner(*a, **kw)
            finally:
                samples[label].append(time.perf_counter() - start)
        setattr(owner, attribute, timed)
        timers.undo.append((owner, attribute, inner, attribute in vars(owner)))

    def counted(owner, attribute, label, rows_of, counts):
        """Time an entry point and count the rows it serves (ERSA has one entry point for the direct path and
        another for native perception); a call made from inside another is not counted twice."""
        inner = getattr(owner, attribute)

        def timed(*a, **kw):
            if inside[0]:
                return inner(*a, **kw)
            inside[0] = True
            start = time.perf_counter()
            try:
                return inner(*a, **kw)
            finally:
                inside[0] = False
                samples[label].append(time.perf_counter() - start)
                counts[label] += rows_of(a)
        timers.undo.append((owner, attribute, inner, attribute in vars(owner)))
        setattr(owner, attribute, timed)

    counted(ops, 'orient_step', 'ersa_native', lambda a: int(a[1].shape[0]), ersa_rows)
    counted(swarm_ops.Kernels, 'step', 'ersa_direct', lambda a: int(a[4].numel()), ersa_rows)   # swarm direct path
    counted(tower, 'encode_bytes', 'ersa_direct', lambda a: int(a[0].numel()), ersa_rows)
    counted(tower, 'encode_byte', 'ersa_direct', lambda a: int(a[0].numel()), ersa_rows)
    sampled(ops, 'refine', 'apra_refinement')
    sampled(memory.Bank, 'step', 'memory_bank')
    for attribute in ('query_keys', 'rank'):
        sampled(harp, attribute, f'harp_{attribute}')
    sampled(engine, 'act', 'native_actions')
    sampled(tower, 'act', 'decode')
    if getattr(nat, 'si', None) is not None:
        counted(si_core.SIContext, 'control', 'si_transformation', lambda a: int(a[1].shape[0]), si_rows)
        sampled(si_core.SIContext, 'publish', 'si_publication')
        sampled(si_attention.FacultyAttention, 'forward', 'si_faculty_attention')
        sampled(si_attention.DestinationRead, 'forward', 'si_destination_read')
    start = time.perf_counter()
    for tick in range(warm, warm + ticks):
        base.drive(swarm, drones, eps, tick)
    wall = time.perf_counter() - start
    timers.restore()
    for d in drones:
        swarm.retire(d)
    top = sum(sum(v) for k, v in samples.items()
              if k in ('ersa_direct', 'ersa_native', 'memory_bank', 'native_actions', 'decode'))
    return {'config': args.config, 'mode': args.mode, 'work': args.work, 'size': size, 'ticks': ticks,
            'wall_us_per_tick': round(wall / ticks * 1e6, 1),
            'per_call': {k: base.stats(v, ci=False) for k, v in sorted(samples.items())},
            'us_per_tick': {k: round(sum(v) / ticks * 1e6, 1) for k, v in sorted(samples.items())},
            'outside_kernels_and_actions_us_per_tick': round((wall - top) / ticks * 1e6, 1),
            'ersa_executions_per_byte': {k: round(v / (size * ticks), 4) for k, v in sorted(ersa_rows.items())},
            'si_control_rows_per_byte': round(si_rows['si_transformation'] / (size * ticks), 4)}


def memory_report(args) -> dict:
    torch.set_num_threads(1)
    tower, opt = load(args)
    nat = tower.relational.native
    weights = sum(p.numel() * p.element_size() for p in tower.parameters())
    size = args.size
    eps = base.episodes('mixed', size, 24)
    out = {'config': args.config, 'size': size, 'weight_bytes': weights,
           'parameters': sum(p.numel() for p in tower.parameters())}
    si = getattr(nat, 'si', None)
    if si is not None:
        state = si.initial_state(1, tower.dtype)
        out['si_state_bytes_per_drone'] = (sum(v.numel() * v.element_size() for v in state.values())
                                          if si.cfg.persist else 0)
    for mode in ('reference', 'packed'):
        swarm = make(mode, tower, size + 4, opt)
        drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
        for tick in range(4):
            base.drive(swarm, drones, eps, tick)
        with PeakBytes() as meter:
            for tick in range(4, 8):
                base.drive(swarm, drones, eps, tick)
        if mode == 'packed':
            per_drone = swarm.private_bytes()
            for store in (swarm.si_state, swarm.si_pending):              # not in private_bytes (R11 accounting)
                per_drone += sum(v[0].numel() * v.element_size() for v in (store or {}).values())
        else:
            s = swarm.states[drones[0]]
            n = lambda x: x.numel() * x.element_size()                                                  # noqa: E731
            per_drone = sum(n(x) for x in (s.bank.state, s.bank.tags, s.bank.age, s.table.keys, s.table.mask,
                                           s.table.pages, s.pages)) + sum(n(x) for x in s.state.cells) + \
                sum(n(x) for x in s.state.tails if x is not None)
            if s.si_state is not None:
                per_drone += sum(n(x) for x in s.si_state.values())
        out[mode] = {'private_tensor_bytes_per_drone': int(per_drone),
                     'peak_temporary_tensor_bytes': int(meter.peak)}
        for d in drones:
            swarm.retire(d)
    out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return out


def parity(args) -> dict:
    torch.set_num_threads(1)
    tower, opt = load(args)
    eps = [ep for work in ('mixed', 'd2', 'd4', 'd8') for ep in base.episodes(work, 8, 24)]
    logs = {}
    for mode in ('reference', 'packed'):
        swarm = make(mode, tower, len(eps) + 4, opt)
        drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
        log = []
        for tick in range(20):
            step = base.drive(swarm, drones, eps, tick)
            log += [(step[d][2]['engaged'], step[d][2]['status'], step[d][2]['reads'], step[d][2]['ops'],
                     step[d][2]['keys'], step[d][1]) for d in drones]
        logs[mode] = log
        for d in drones:
            swarm.retire(d)
    a, b = logs['reference'], logs['packed']
    return {'config': args.config, 'drones': len(eps), 'bytes': len(a),
            'identical_control': sum(x[:5] == y[:5] for x, y in zip(a, b)),
            'identical_logits': sum(torch.equal(x[5], y[5]) for x, y in zip(a, b)),
            'engaged': sum(x[0] for x in a)}


def session_report(args) -> dict:
    """One session: per byte time with the direct path's ERSA step reused by native perception and not."""
    torch.set_num_threads(1)
    tower, opt = load(args)
    eps = base.episodes(args.work, 6, 40)
    times, outputs = {False: [], True: []}, {False: [], True: []}
    for repeat in range(3):
        for share in ((False, True) if repeat % 2 == 0 else (True, False)):
            for ep in eps:
                one = session.NativeSession(tower, ep.pages[0], int(ep.x[0, 0]), opt, share_orientation=share)
                for t in range(1, 30):
                    start = time.perf_counter()
                    ticket, logits, _ = one.prepare()
                    one.commit(ticket, int(ep.x[0, t]))
                    if t > 2:
                        times[share].append(time.perf_counter() - start)
                    if repeat == 0:
                        outputs[share].append(logits.clone())
                one.retire()
    return {'config': args.config, 'work': args.work, 'separate': base.stats(times[False], ci=False),
            'shared': base.stats(times[True], ci=False),
            'identical_outputs': all(torch.equal(x, y) for x, y in zip(outputs[False], outputs[True]))}


def environment() -> dict:
    cpu = next((ln.split(':', 1)[1].strip() for ln in Path('/proc/cpuinfo').read_text().splitlines()
                if ln.startswith('model name')), platform.processor())
    return {'device': 'cpu', 'cpu': cpu, 'cores': len(__import__('os').sched_getaffinity(0)),
            'torch': torch.__version__, 'python': platform.python_version(), 'dtype': 'float32',
            'cuda_available': torch.cuda.is_available()}


def matrix(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    common = ['--cache', str(args.cache), '--r13', str(args.r13), '--base', str(args.base)]
    cells = []
    for config in args.config.split(','):
        for work in ('d0', 'd1', 'd4', 'd8', 'mixed'):       # direct, one read, multiple reads, mixed
            cells.append((f'closed_{config}_{work}_1_1t_packed', ['closed', config, '--size', '1', '--work', work]))
        cells.append((f'closed_{config}_mixed_1_1t_reference',
                      ['closed', config, '--size', '1', '--work', 'mixed', '--mode', 'reference']))
        for size in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
            cells.append((f'closed_{config}_mixed_{size}_1t_packed', ['closed', config, '--size', str(size)]))
        cells.append((f'closed_{config}_mixed_256_4t_packed',
                      ['closed', config, '--size', '256', '--threads', '4']))
        for size in (1, 64):
            cells.append((f'components_{config}_{size}', ['components', config, '--size', str(size)]))
        cells.append((f'memory_{config}', ['memory', config, '--size', '64']))
        cells.append((f'parity_{config}', ['parity', config]))
        cells.append((f'session_{config}', ['session', config]))
    for name, argv in cells:
        target = args.out / f'{name}.json'
        if target.exists():
            continue
        began = time.time()
        done = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), argv[0], argv[1], str(args.seed),
                               *argv[2:], *common, '--out', str(target)], capture_output=True, text=True)
        print(name, 'exit', done.returncode, round(time.time() - began), 's', flush=True)
        if done.returncode:
            print(done.stderr[-2000:], flush=True)
    print('matrix finished', flush=True)


def report(args) -> dict:
    out: dict = {'environment': environment(), 'closed': {}, 'components': {}, 'memory': {}, 'parity': {},
                 'session': {}}
    for path in sorted(args.source.glob('*.json')):
        kind, _, rest = path.stem.partition('_')
        out[kind][rest] = json.loads(path.read_text())
        out[kind][rest].pop('si_transforms_per_byte', None)      # early records: the count was never collected
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('closed', 'components', 'memory', 'parity', 'session', 'matrix',
                                            'report'))
    parser.add_argument('config')
    parser.add_argument('seed', nargs='?', type=int, default=1)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--r13', type=Path)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--size', type=int, default=1, choices=tuple(SIZES))
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--work', default='mixed')
    parser.add_argument('--mode', default='packed', choices=('packed', 'reference'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'matrix':
        matrix(args)
        return 0
    if args.command == 'report':
        args.source = Path(args.config)
        result = report(args)
    else:
        result = {'closed': closed, 'components': components, 'memory': memory_report, 'parity': parity,
                  'session': session_report}[args.command](args)
    text = json.dumps(result, sort_keys=True, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
