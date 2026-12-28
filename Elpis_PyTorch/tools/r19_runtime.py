"""R19 latency, memory and swarm measurements on CPU (one thread), over a trained or untrained R19 tower.

    python -B tools/r19_runtime.py --seed 7 [--cache DIR] --out evidence/R19/PERFORMANCE.json

Serving is the batched environment with one position per call: N sessions advance one byte together, each with its
own orientation state, ERSA bank, commitment register and resident HARP tables. Single-session latencies include the
R13 direct path served byte by byte; swarm and depth-16 runs take its bytes precomputed for the episode, so their
figures are the R19 control plane and orientation (the direct path's own cost is reported separately). No CUDA
measurement is claimed.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r19_experiments as experiments                                          # noqa: E402
from elpis_unified.dispatch import executor, train                             # noqa: E402
from elpis_unified.dispatch.banks import OPS                                   # noqa: E402
from elpis_unified.dispatch.native_env import Env                              # noqa: E402
from elpis_unified.dispatch.session import DirectPath                          # noqa: E402
from elpis_unified.native import harp, memory as ersa                          # noqa: E402

COMPONENTS = ('_observe', '_write', '_erase', '_recall', '_bind', '_refine', '_revise', '_act', '_miss', 'tokens')


def percentiles(values: list) -> dict:
    v = sorted(values)
    at = lambda q: v[min(len(v) - 1, int(q * len(v)))]                          # noqa: E731
    return {'n': len(v), 'p50_us': round(1e6 * at(0.5), 1), 'p95_us': round(1e6 * at(0.95), 1),
            'p99_us': round(1e6 * at(0.99), 1), 'mean_us': round(1e6 * statistics.fmean(v), 1)}


class Swarm:
    """N sessions over the rows of an episode, advanced one byte per step."""

    def __init__(self, tower, ep):
        self.tower, self.ep = tower, ep
        n = self.n = len(ep.x)
        with torch.no_grad():
            tables = harp.tables_of(tower, ep.pages, None, None, 1)
            self.tables = harp.Tables(tables.keys, tables.mask, tables.pages, torch.arange(n)[:, None])
            self.state = tower.new_state(n)
            if ep.signal is not None:
                tower.condition(self.state, ep.signal)
        self.bank = ersa.Bank(n)
        self.commit = torch.zeros(n, dtype=torch.long)
        self.history = torch.zeros(n, 3, dtype=torch.long)
        self.direct = train.direct_bytes(tower, ep)
        self.t = 0

    def step(self) -> Env:
        t = self.t % self.ep.x.shape[1]
        x = self.ep.x[:, t:t + 1]
        window = torch.cat((self.history, x), 1)
        with torch.no_grad():
            h = self.tower.orient(x, self.state)
            env = Env(self.tower, x, self.tables.pages, tables=self.tables, h=h, window=window, memory=self.bank,
                      commit=self.commit, direct=self.direct[:, t])
            executor.run(self.tower.relational.r19.controller, env)
        self.commit = env.commit_after
        self.history = window[:, 1:]
        self.t += 1
        return env


def instrument(env_class, totals: dict):
    """Wrap the environment's operations to accumulate their wall time."""
    saved = {}
    for name in COMPONENTS:
        original = getattr(env_class, name)
        saved[name] = original

        def timed(self, *a, _f=original, _n=name, **kw):
            start = time.perf_counter()
            out = _f(self, *a, **kw)
            totals.setdefault(_n, []).append(time.perf_counter() - start)
            return out
        setattr(env_class, name, timed)
    return saved


def single(tower, ep, rows: int, steps: int) -> dict:
    """One session at a time: complete byte latency by the kind of transaction, component latencies and overhead."""
    totals: dict = {}
    saved = instrument(Env, totals)
    controller = tower.relational.r19.controller
    original = controller.forward
    events: list = []

    def timed(*a, **kw):
        start = time.perf_counter()
        out = original(*a, **kw)
        events.append(time.perf_counter() - start)
        return out
    controller.forward = timed
    orient_times, direct_times, by_kind, control = [], [], {}, {}
    try:
        for r in range(rows):
            one = experiments_first(ep, r)
            session = Swarm(tower, one)
            direct = DirectPath(tower, one.pages[0])
            for t in range(min(steps, one.x.shape[1])):
                x = one.x[:, t:t + 1]
                start = time.perf_counter()
                proposal = direct.step(int(x))
                direct_times.append(time.perf_counter() - start)
                start = time.perf_counter()
                with torch.no_grad():
                    h = tower.orient(x, session.state)
                orient_times.append(time.perf_counter() - start)
                window = torch.cat((session.history, x), 1)
                before = time.perf_counter()
                with torch.no_grad():
                    env = Env(tower, x, session.tables.pages, tables=session.tables, h=h, window=window,
                              memory=session.bank, commit=session.commit, direct=torch.tensor([proposal]))
                    executor.run(controller, env)
                elapsed = time.perf_counter() - before + orient_times[-1] + direct_times[-1]
                session.commit, session.history = env.commit_after, window[:, 1:]
                ops = [OPS[o] for o in env.ops_log[0].tolist() if o >= 0]
                kind = 'direct' if ops == ['act'] else ('adaptive_%d_events' % len(ops) if 'observe' in ops
                                                        else 'memory')
                label = 'direct' if kind == 'direct' else 'adaptive' if 'observe' in ops else 'memory'
                by_kind.setdefault(label, []).append(elapsed)
                control.setdefault(label, []).append(elapsed - orient_times[-1] - direct_times[-1])
            direct.close()
    finally:
        controller.forward = original
        for name, f in saved.items():
            setattr(Env, name, f)
    out = {'orientation_step': percentiles(orient_times), 'r13_direct_step': percentiles(direct_times),
           'si_event': percentiles(events),
           'complete_byte': {k: percentiles(v) for k, v in by_kind.items()},
           'r19_control_byte': {k: percentiles(v) for k, v in control.items()},
           'operations': {k.strip('_'): percentiles(v) for k, v in totals.items() if v}}
    return out


def experiments_first(ep, row: int):
    """Row ``row`` of an episode as a one-row episode."""
    import dataclasses
    values = {}
    for f in dataclasses.fields(ep):
        v = getattr(ep, f.name)
        if torch.is_tensor(v) and v.dim() and len(v) == ep.rows():
            v = v[row:row + 1]
        elif isinstance(v, dict):
            v = {k: (t[row:row + 1] if torch.is_tensor(t) else t) for k, t in v.items()}
        values[f.name] = v
    return type(ep)(**values)


def depth16(tower, seed: int, repeats: int) -> dict:
    """A 16-hop chain question: its committing byte's transaction (16 observations when autonomous)."""
    from elpis_unified.native import tasks
    ep = tasks.make('tchain', tasks.episode_seed(seed, 'dev', 11), repeats, depths=(16,), questions=1)
    times, events = [], []
    for r in range(repeats):
        one = experiments_first(ep, r)
        question = int(one.mask[0].nonzero()[-1])
        session = Swarm(tower, one)
        for t in range(question):
            session.step()
        start = time.perf_counter()
        env = session.step()
        times.append(time.perf_counter() - start)
        events.append(int(env.events.sum()))
    return {**percentiles(times), 'mean_events': round(statistics.fmean(events), 2)}


def swarm(tower, seed: int, sizes=(1, 16, 64, 256, 1024), steps: int = 12) -> dict:
    out = {}
    for n in sizes:
        ep = train.episode_of('register_lookup', seed, n, 2, 5)
        fleet = Swarm(tower, ep)
        fleet.step()
        times, events = [], 0
        for _ in range(steps):
            start = time.perf_counter()
            env = fleet.step()
            times.append(time.perf_counter() - start)
            events += int(env.events.sum())
        total = sum(times)
        out[str(n)] = {'step_latency': percentiles(times), 'bytes_per_second': round(n * steps / total, 1),
                       'events_per_byte': round(events / (n * steps), 3)}
    return out


def tensor_bytes(obj) -> int:
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(v) for v in obj)
    if isinstance(obj, dict):
        return sum(tensor_bytes(v) for v in obj.values())
    return 0


def memory(tower, seed: int) -> dict:
    ep = train.episode_of('register_lookup', seed, 1, 2, 3)
    fleet = Swarm(tower, ep)
    for _ in range(4):
        fleet.step()
    state = fleet.state
    orientation = tensor_bytes(state.cells) + tensor_bytes(state.tails) + tensor_bytes(getattr(state, 'history', None))
    bank = tensor_bytes(fleet.bank.state) + tensor_bytes(fleet.bank.tags) + tensor_bytes(fleet.bank.age)
    tables = tensor_bytes([fleet.tables.keys, fleet.tables.mask, fleet.tables.pages])
    banks = tower.relational.r19
    weights = sum(p.numel() * p.element_size() for p in banks.parameters())
    frozen = sum(p.numel() * p.element_size() for n, p in tower.named_parameters()
                 if not n.startswith('relational.r19.'))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        fleet.step()
    running = peak = 0
    for event in sorted((e for e in prof.profiler.kineto_results.events() if e.name() == '[memory]'),
                        key=lambda e: e.start_ns()):
        running += event.nbytes()
        peak = max(peak, running)
    return {'persistent_bytes_per_session': {'orientation_state': orientation, 'ersa_bank': bank,
                                             'commit_and_window': 8 + 3 * 8, 'harp_tables_resident': tables,
                                             'total': orientation + bank + 32 + tables},
            'controller_state_bytes_persisted': 0, 'shared_bank_weight_bytes': weights,
            'shared_frozen_weight_bytes': frozen, 'peak_activation_bytes_one_byte': peak}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--cache', type=Path)
    ap.add_argument('--r13', type=Path, required=True)
    ap.add_argument('--arm', default='base')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    trained = args.cache is not None and experiments.checkpoint(args.cache, args.arm, args.seed).exists()
    tower = experiments.load(args.cache, args.arm, args.seed, args.r13) if trained \
        else experiments.build(args.seed, args.arm, args.r13)
    tower.requires_grad_(False)                        # sessions require a frozen tower
    tower.authority.capture()                          # and bind to one weight generation
    report = {'arm': args.arm, 'seed': args.seed, 'trained_checkpoint': trained, 'threads': 1,
              'torch': torch.__version__, 'machine': platform.processor() or platform.machine(),
              'cuda': 'BLOCKED: no CUDA device'}
    from elpis_unified.native import tasks
    mix = tasks.make('tchain', tasks.episode_seed(args.seed, 'dev', 21), 8, depths=(2, 3, 4))
    report['single_session_tchain'] = single(tower, mix, rows=8, steps=32)
    report['single_session_direct'] = single(tower, train.episode_of('local', args.seed, 4, 2, 1), rows=4, steps=32)
    report['single_session_memory'] = single(tower, train.episode_of('register_lookup', args.seed, 4, 2, 2), rows=4,
                                             steps=32)
    report['depth16_byte'] = depth16(tower, args.seed, 12)
    report['swarm'] = swarm(tower, args.seed)
    report['memory'] = memory(tower, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('depth16_byte', 'memory')})[:600])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
