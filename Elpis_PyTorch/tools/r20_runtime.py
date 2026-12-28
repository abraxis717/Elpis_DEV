"""R20N runtime: complete-byte latency by kind for the R19, R20 and packed R20 sessions (R13 direct path, orientation
and control included, nothing precomputed), one direct byte's operation counts, exact packed parity, 16-hop bytes,
swarms and memory. One thread.

    python -B tools/r20_runtime.py --seed 40001 --cache DIR --r19 DIR --r13 R13 --out FILE
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_experiments as r19                                                 # noqa: E402
import r19_runtime as rt19                                                    # noqa: E402
import r20_experiments as r20x                                                # noqa: E402
from elpis_unified.dispatch import executor, train as train19                 # noqa: E402
from elpis_unified.dispatch.r20 import train as train20                       # noqa: E402
from elpis_unified.dispatch.r20.env import R20Env                             # noqa: E402
from elpis_unified.dispatch.r20.serving import FastDirectPath, PackedSession, PackedTables, Session   # noqa: E402
from elpis_unified.dispatch.session import DirectPath, Session as Session19   # noqa: E402
from elpis_unified.native import harp, memory as ersa, tasks                  # noqa: E402

percentiles = rt19.percentiles


class Timed:
    """Accumulate the wall time of calls to ``owner.name``."""

    def __init__(self, owner, name, into: list):
        self.owner, self.name, self.into = owner, name, into

    def __enter__(self):
        self.original = getattr(self.owner, self.name)
        original, into = self.original, self.into

        def timed(*a, **kw):
            start = time.perf_counter()
            out = original(*a, **kw)
            into.append(time.perf_counter() - start)
            return out
        setattr(self.owner, self.name, timed)

    def __exit__(self, *exc):
        setattr(self.owner, self.name, self.original)
        if self.name in self.owner.__dict__ and self.owner.__dict__[self.name] is self.original \
                and not isinstance(self.owner, type):
            delattr(self.owner, self.name)


def make_session(kind: str, towers: dict, ep, row: int, tables=None):
    tower = towers['r19' if kind == 'r19' else 'r20']
    signal = None if ep.signal is None else ep.signal[row:row + 1]
    if kind == 'r19':
        return Session19(tower, ep.pages[row], signal=signal)
    if kind == 'r20':
        return Session(tower, ep.pages[row], signal=signal)
    return PackedSession(tower, ep.pages[row], tables=tables, signal=signal)


def single(kind: str, towers: dict, ep, rows: int, steps: int, tables=None, warm: int = 2) -> dict:
    """One session at a time: complete bytes by transaction kind, the frozen parts inside them, SI's events and the
    control plane (the complete byte less orientation and the direct path, as in R19's measurement)."""
    tower = towers['r19' if kind == 'r19' else 'r20']
    controller = getattr(tower.relational, 'r19' if kind == 'r19' else 'r20').controller
    by_kind: dict = collections.defaultdict(list)
    control, calls = collections.defaultdict(list), collections.defaultdict(list)
    direct_times, orient_times, si_times = [], [], []
    path = FastDirectPath if kind == 'packed' else DirectPath
    for r in range(rows):
        session = make_session(kind, towers, ep, r, tables)
        for t in range(min(steps, ep.x.shape[1])):
            direct, orient, si = [], [], []
            decide = Timed(session, '_decide', si) if kind == 'packed' else contextlib.nullcontext()   # packed: SI first
            with Timed(path, 'step', direct), Timed(tower, 'orient', orient), Timed(controller, 'forward', si), decide:
                start = time.perf_counter()
                _, env = session.step(int(ep.x[r, t]))
                elapsed = time.perf_counter() - start
            if t < warm:
                continue
            if env is None:
                label = 'direct'
            else:
                ops = [env.ops[o] for o in env.ops_log[0].tolist() if o >= 0]
                reads = int(env.reads[0])
                label = 'direct' if ops == ['act'] else f'{min(reads, 3)}_read' if reads else 'memory'
            by_kind[label].append(elapsed)
            control[label].append(elapsed - sum(direct) - sum(orient))
            calls[label].append(len(si))
            direct_times += direct
            orient_times += orient
            si_times += si
        session.close()
    out = {'complete': {k: percentiles(v) for k, v in sorted(by_kind.items())}}
    if direct_times:
        out['r13_direct'] = percentiles(direct_times)
    if orient_times:
        out['orientation'] = percentiles(orient_times)
    every = [v for values in by_kind.values() for v in values]
    out['complete_all'] = percentiles(every)
    out['control'] = {k: percentiles(v) for k, v in sorted(control.items())}
    out['si_event'] = percentiles(si_times)
    out['si_invocations_per_byte'] = {k: round(statistics.fmean(v), 3) for k, v in sorted(calls.items())}
    return out


def profile_direct(kind: str, towers: dict, ep, tables=None) -> dict:
    """One direct byte under the profiler: operation, allocation and host-synchronisation counts."""
    for r in range(ep.rows()):
        session = make_session(kind, towers, ep, r, tables)
        for t in range(6):
            session.step(int(ep.x[r, t]))
        controller = getattr(towers['r19' if kind == 'r19' else 'r20'].relational, 'r19' if kind == 'r19' else 'r20').controller
        tower = towers['r19' if kind == 'r19' else 'r20']
        path = FastDirectPath if kind == 'packed' else DirectPath
        si, orient, direct, decode = [], [], [], []
        hook = controller.stack.register_forward_hook(lambda *a: si.append(1))    # one call per SI event
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof, \
                Timed(tower, 'orient', orient), Timed(path, 'step', direct), Timed(tower, 'act', decode):
            _, env = session.step(int(ep.x[r, 6]))
        hook.remove()
        session.close()
        if env is None or [o for o in env.ops_log[0].tolist() if o >= 0] == [0]:
            break
    counts = collections.Counter()
    for event in prof.events():
        counts[event.name] += 1
    allocations = sum(1 for e in prof.profiler.kineto_results.events() if e.name() == '[memory]' and e.nbytes() > 0)
    keys = ('aten::linear', 'aten::matmul', 'aten::mm', 'aten::einsum', 'aten::cat', 'aten::index',
            'aten::index_put_', 'aten::gather', 'aten::index_select', 'aten::_local_scalar_dense', 'aten::empty',
            'aten::zeros', 'aten::softmax', 'aten::layer_norm')
    return {'path': 'packed' if env is None else 'full', 'torch_operations': int(sum(v for k, v in counts.items()
                                                                                     if k.startswith('aten::'))),
            'si_invocations': len(si), 'orientation_calls': len(orient), 'direct_path_calls': len(direct),
            'decode_calls': len(decode),
            'allocations': allocations, **{k.split('::')[1]: counts.get(k, 0) for k in keys}}


def parity(towers: dict, tables, seed: int) -> dict:
    """Reference and packed R20 sessions, byte for byte, with their commitment and objective. One session at a time:
    each admits its own resident context."""
    differ, total, packed = 0, 0, 0

    def run(kind: str, ep, r: int) -> tuple:
        session, out = make_session(kind, towers, ep, r, tables), []
        for t in range(ep.x.shape[1]):
            byte, _ = session.step(int(ep.x[r, t]))
            out.append((byte, int(session.commit), session.objective is not None and bool(session.objective['has'][0])))
        used = session.stats['packed'] if kind == 'packed' else 0
        session.close()
        return out, used

    for family, rows in (('local', 16), ('lookup', 8), ('register_lookup', 8), ('tchain', 8), ('again', 8),
                         ('spell', 8), ('relation', 8), ('temporal', 8)):
        ep = train20.episode_of(family, seed, rows, 3, 12_345, torch.Generator().manual_seed(1))
        for r in range(rows):
            reference, _ = run('r20', ep, r)
            fast, used = run('packed', ep, r)
            differ += sum(x != y for x, y in zip(reference, fast))
            total += len(reference)
            packed += used
    return {'bytes': total, 'differing': differ, 'packed_bytes': packed}


def depth16(towers: dict, seed: int, repeats: int = 8) -> dict:
    out = {}
    ep = tasks.make('tchain', tasks.episode_seed(seed, 'dev', 11), repeats, depths=(16,), questions=1)
    for kind in ('r19', 'r20'):
        times, events = [], []
        for r in range(repeats):
            question = int(ep.mask[r].nonzero()[-1])
            session = make_session(kind, towers, ep, r)
            for t in range(question):
                session.step(int(ep.x[r, t]))
            start = time.perf_counter()
            _, env = session.step(int(ep.x[r, question]))
            times.append(time.perf_counter() - start)
            events.append(int(env.events.sum()))
            session.close()
        out[kind] = {**percentiles(times), 'mean_events': round(statistics.fmean(events), 2)}
    return out


class Swarm20(rt19.Swarm):
    """N R20 sessions advanced one byte per step (orientation, ERSA, commitment and objective batched)."""

    def __init__(self, tower, ep):
        super().__init__(tower, ep)
        self.objective = None

    def step(self):
        t = self.t % self.ep.x.shape[1]
        x = self.ep.x[:, t:t + 1]
        window = torch.cat((self.history, x), 1)
        with torch.no_grad():
            h = self.tower.orient(x, self.state)
            env = R20Env(self.tower, x, self.tables.pages, tables=self.tables, h=h, window=window, memory=self.bank,
                         commit=self.commit, objective=self.objective, direct=self.direct[:, t])
            executor.run(self.tower.relational.r20.controller, env)
        self.commit, self.objective = env.commit_after, env.objective_after
        self.history = window[:, 1:]
        self.t += 1
        return env


def swarm(towers: dict, seed: int, sizes=(1, 16, 64, 256, 1024), steps: int = 8) -> dict:
    """Complete bytes per second: orientation, the R13 direct path (batched) and control, none precomputed."""
    out = {}
    for n in sizes:
        ep = train19.episode_of('register_lookup', seed, n, 2, 5)
        row = {}
        for kind in ('r19', 'r20'):
            tower = towers[kind]
            fleet = (rt19.Swarm if kind == 'r19' else Swarm20)(tower, ep)
            fleet.step()
            times, direct = [], []
            for _ in range(steps):
                start = time.perf_counter()
                fleet.step()
                times.append(time.perf_counter() - start)
            prefix = ep.x[:, :fleet.t]
            import dataclasses
            start = time.perf_counter()
            train19.direct_bytes(tower, dataclasses.replace(ep, x=prefix))
            direct_per_byte = (time.perf_counter() - start) / max(1, prefix.shape[1])
            total = sum(times) + direct_per_byte * steps
            row[kind] = {'step_latency': percentiles(times), 'r13_direct_per_step_ms': round(1e3 * direct_per_byte, 3),
                         'complete_bytes_per_second': round(n * steps / total, 1)}
        out[str(n)] = row
    return out


def memory(towers: dict, seed: int) -> dict:
    tower = towers['r20']
    ep = train19.episode_of('register_lookup', seed, 1, 2, 3)
    fleet = Swarm20(tower, ep)
    for _ in range(4):
        fleet.step()
    env = fleet.step()
    state = fleet.state
    size = rt19.tensor_bytes
    orientation = size(state.cells) + size(state.tails) + size(getattr(state, 'history', None))
    bank = size(fleet.bank.state) + size(fleet.bank.tags) + size(fleet.bank.age)
    tables = size([fleet.tables.keys, fleet.tables.mask, fleet.tables.pages])
    objective = size(fleet.objective) if fleet.objective else 0
    transaction = sum(size(v) for v in vars(env).values() if torch.is_tensor(v))
    banks = tower.relational.r20
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        fleet.step()
    running = peak = 0
    for event in sorted((e for e in prof.profiler.kineto_results.events() if e.name() == '[memory]'),
                        key=lambda e: e.start_ns()):
        running += event.nbytes()
        peak = max(peak, running)
    r19_banks = towers['r19'].relational.r19
    return {'persistent_bytes_per_session': {'orientation_state': orientation, 'ersa_bank': bank,
                                             'commit_and_window': 32, 'objective': objective,
                                             'harp_tables_resident': tables,
                                             'total': orientation + bank + 32 + objective + tables},
            'transaction_local_bytes': transaction,
            'shared_bank_weight_bytes': sum(p.numel() * p.element_size() for p in banks.parameters()),
            'r19_shared_bank_weight_bytes': sum(p.numel() * p.element_size() for p in r19_banks.parameters()),
            'shared_frozen_weight_bytes': sum(p.numel() * p.element_size() for n, p in tower.named_parameters()
                                              if not n.startswith(('relational.r19.', 'relational.r20.'))),
            'peak_activation_bytes_one_byte': peak,
            'process_max_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=40001)
    ap.add_argument('--tag', default='act_compute')
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--r19', type=Path, required=True)
    ap.add_argument('--r13', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    towers = {'r19': r19.load(a.r19, 'base', a.seed, a.r13), 'r20': r20x.load(a.cache, a.tag, a.seed, a.r13)}
    tables = PackedTables(towers['r20'])
    report = {'seed': a.seed, 'threads': 1, 'torch': torch.__version__,
              'machine': platform.processor() or platform.machine(), 'cuda': 'BLOCKED: no CUDA device'}
    local = train19.episode_of('local', a.seed, 4, 2, 1)
    mixed = tasks.make('tchain', tasks.episode_seed(a.seed, 'dev', 21), 8, depths=(2, 3, 4))
    memory_ep = train19.episode_of('register_lookup', a.seed, 4, 2, 2)
    for name, ep in (('direct_stream', local), ('tchain_stream', mixed), ('memory_stream', memory_ep)):
        report[name] = {kind: single(kind, towers, ep, rows=4, steps=32, tables=tables)
                        for kind in ('r19', 'r20', 'packed')}
    report['direct_byte_profile'] = {kind: profile_direct(kind, towers, local, tables)
                                     for kind in ('r19', 'r20', 'packed')}
    report['packed_parity'] = parity(towers, tables, a.seed)
    report['depth16_byte'] = depth16(towers, a.seed)
    report['swarm'] = swarm(towers, a.seed)
    report['memory'] = memory(towers, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('packed_parity', 'depth16_byte')}))
    for kind in ('r19', 'r20', 'packed'):
        row = report['direct_stream'][kind]['complete']
        print(kind, {k: (v['p50_us'], v['p99_us']) for k, v in row.items()})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
