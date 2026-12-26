#!/usr/bin/env python3
"""R14K: complete-action latency with explicit memory against the R13 and core paths, and where it goes.

    python -B tools/r14_profile.py --weights R13_COMPACT --memory-weights PRINCIPAL --out evidence/R14

One drone, 1 and 4 threads: core direct, R13 relational and memory sessions with 0, 1 and 2 hops forced (route
biases, recorded) and with their trained routes, eager and traced; per-operation times of the memory path (byte
step, controller, address, validation, each operation, read-out, register publication, APRA, resident read,
Decode, act); byte-free evolution, the R13 latent transition against R14 direct operations, measured in this run.
Writes ``runtime_performance.json`` and ``native_specialization.json``. Latencies are complete actions
(hypothesis and commitment). Run on an otherwise idle machine.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')]
sys.path.insert(0, str(ROOT / 'qualification'))

WARM = 16
TARGETS_US = {'core_direct_p50': 750, 'core_direct_p99': 1000, 'relational_direct_p50': 1000,
              'relational_direct_p99': 1500, 'adaptive_byte_p50': 1000, 'internal_speedup': 2.0}


def stats(seconds) -> dict:
    us = sorted(s * 1e6 for s in seconds)
    pick = lambda q: round(us[min(len(us) - 1, int(round(q * (len(us) - 1))))], 1)   # noqa: E731
    return {'n': len(us), 'p50_us': pick(.5), 'p95_us': pick(.95), 'p99_us': pick(.99),
            'max_us': round(us[-1], 1), 'mean_us': round(statistics.fmean(us), 1)}


def build(torch, model: str, weights: str | None, force: int | None, plan: bool):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.memory import MemoryConfig
    relationships = list(RelationalConfig().relationships)
    memory = None
    if model == 'memory':
        memory = MemoryConfig()
        relationships = [r for r in relationships if r not in ('orient.publish', 'observe.publish', 'state.recall')]
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(dense_hidden=64, relationships=tuple(relationships),
                                                                 memory=memory))).eval()
    tower.requires_grad_(False)
    if weights and model != 'core':
        tower.relational.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    if force is not None and model != 'core':
        with torch.no_grad():
            f = tower.relational.faculties
            for head, forced in ((f['orient'].heads['orient_route'], force >= 1),
                                 (f['decide'].heads['decide_continue'], force >= 2)):
                head.weight.zero_()
                head.bias.fill_(20.0 if forced else -20.0)
    tower.authority.capture()
    if plan:
        tower.install_inference_plan()
    return tower


def session_of(torch, tower, model: str, plan: bool, ep):
    from elpis_unified.relational.memory_session import MemorySession
    from elpis_unified.relational.session import RelationalSession
    from elpis_unified.session import TowerSession
    if model == 'core':
        s = TowerSession(tower, specialized=plan)
    elif model == 'memory':
        s = MemorySession(tower, specialized=plan)
    else:
        s = RelationalSession(tower, specialized=plan)
    s.admit_initial(ep.pages[0], ep.x[0, :1])
    return s


def actions(torch, session, model: str, x, count: int) -> tuple:
    samples, hops = [], []
    for t in range(count + WARM):
        byte = x[0, (t + 1) % x.shape[1]].reshape(1, 1)
        began = time.perf_counter()
        if model == 'core':
            ticket, _, report = session.hypothesize('direct')
        else:
            ticket, _, report = session.prepare_relational()
        session.commit(ticket, byte)
        elapsed = time.perf_counter() - began
        if t >= WARM:
            samples.append(elapsed)
            hops.append(report.get('hops', 0) if isinstance(report, dict) else 0)
    return samples, hops


def complete(torch, ep, weights, memory_weights, threads: int, count: int) -> dict:
    torch.set_num_threads(threads)
    out: dict = {}
    for model, force, label in (('core', None, 'core_direct'), ('r13', 0, 'relational_direct'),
                                ('memory', 0, 'memory_direct'), ('r13', 1, 'relational_one_hop'),
                                ('memory', 1, 'memory_one_hop'), ('r13', 2, 'relational_two_hop'),
                                ('memory', 2, 'memory_two_hop'), ('r13', None, 'relational_adaptive'),
                                ('memory', None, 'memory_adaptive')):
        w = memory_weights if model == 'memory' else weights
        if w is None and model != 'core' and force is None:
            continue
        for plan in (False, True):
            tower = build(torch, model, w, force, plan)
            session = session_of(torch, tower, model, plan, ep)
            samples, hops = actions(torch, session, model, ep.x, count)
            entry = stats(samples)
            if model != 'core':
                entry['hops_per_action'] = round(statistics.fmean(hops), 3)
            out.setdefault(label, {})['traced' if plan else 'eager'] = entry
            session.retire()
    return out


def timed(times: dict, name: str, fn):
    def wrapped(*args, **kwargs):
        began = time.perf_counter()
        out = fn(*args, **kwargs)
        times.setdefault(name, []).append(time.perf_counter() - began)
        return out
    return wrapped


def components(torch, ep, memory_weights, count: int) -> dict:
    """Memory-path operations inside complete actions (timers add overhead: compare parts with each other)."""
    from elpis_unified.relational import faculties as ops, memory as mem, memory_session as ms
    torch.set_num_threads(1)
    tower = build(torch, 'memory', memory_weights, 1, False)
    session = session_of(torch, tower, 'memory', False, ep)
    times: dict = {}
    restore = []

    def patch(obj, name, label):
        inner, own = getattr(obj, name), name in vars(obj)
        setattr(obj, name, timed(times, label, inner))
        restore.append((obj, name, inner if own else None))

    patch(session, '_memory_position', 'memory_step')
    patch(session, '_controller', 'controller')
    patch(session, '_keys', 'address_construction')
    patch(session, '_value', 'value_construction')
    patch(session, '_read_inputs', 'read_out')
    patch(ms, 'validate', 'validation')
    original_operator = ms.operator

    def operator(name, args):
        began = time.perf_counter()
        out = original_operator(name, args)
        times.setdefault(f'operator_{name}', []).append(time.perf_counter() - began)
        return out
    ms.operator = operator
    patch(ms, 'prepare', 'operation_prepare')
    patch(ms, 'finish', 'operation_commit')
    patch(tower.core.backbone, 'encode', 'byte_step_block') if hasattr(tower.core.backbone, 'encode') else None
    patch(session.core.backbone, 'encode', 'byte_boundary')
    patch(ops, 'refine', 'apra_refinement')
    patch(session.model.resident, 'read', 'resident_read')
    patch(tower, 'act', 'decode')
    patch(ms.Register if hasattr(ms, 'Register') else type(session.register), 'publish', 'register_publication')
    for name in ('orient', 'hop', 'act'):
        patch(session.kernels, name, f'kernel_{name}')
    try:
        actions(torch, session, 'memory', ep.x, count)
    finally:
        ms.operator = original_operator
        for obj, name, original in reversed(restore):
            if original is None:
                delattr(obj, name)
            else:
                setattr(obj, name, original)
        session.retire()
    out = {k: stats(v[-count:]) for k, v in times.items() if v}
    # operators alone on the drone's explicit columns, and each authority policy's byte step
    config = tower.relational.config.memory
    cells = torch.zeros(1, 4, 32, 32)
    key = torch.zeros(4, config.width())
    key[:, 3] = 1
    value = torch.ones(4, 32)
    part = cells[0][..., config.explicit()]
    micro = {}
    for name, fn in (('delta_overwrite', lambda: mem.apply(part, key, value, erase=torch.ones(4), write=torch.ones(4))),
                     ('delta_erase', lambda: mem.apply(part, key, value, erase=torch.ones(4), write=torch.zeros(4))),
                     ('delta_retain', lambda: mem.apply(part, key, value, erase=torch.zeros(4), write=torch.zeros(4),
                                                        retain=torch.full((4,), 0.5))),
                     ('delta_read', lambda: mem.read(part, key))):
        samples = []
        for i in range(count + WARM):
            began = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - began)
        micro[name] = stats(samples[WARM:])
    out['operator_micro'] = micro
    return out


def allocations(torch, ep, weights, memory_weights) -> dict:
    """Bytes allocated by one complete one-hop action (CPU allocator, profiler): temporary tensors."""
    from torch.profiler import ProfilerActivity, profile
    torch.set_num_threads(1)
    out = {}
    for model, w in (('relational', weights), ('memory', memory_weights)):
        tower = build(torch, 'r13' if model == 'relational' else 'memory', w, 1, False)
        session = session_of(torch, tower, 'r13' if model == 'relational' else 'memory', False, ep)
        actions(torch, session, 'r13' if model == 'relational' else 'memory', ep.x, 1)
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            ticket, _, _ = session.prepare_relational()
            session.commit(ticket, ep.x[0, 3].reshape(1, 1))
        allocated = sum(e.self_cpu_memory_usage for e in prof.key_averages() if e.self_cpu_memory_usage > 0)
        out[model] = {'bytes_allocated_per_action': int(allocated)}
        session.retire()
    return out


def specializations(torch, count: int) -> dict:
    """The two specializations made where the profile justified them: exact-address keys written directly instead
    of through the general key table, and compatible operations of many drones as one batched operator call."""
    from elpis_unified.relational import memory as explicit, memory_forward as mf
    from elpis_unified.relational.memory import MemoryConfig
    from elpis_unified.relational.memory_session import exact_keys
    torch.set_num_threads(1)
    config = MemoryConfig()
    window = [65, 66, 67, 68]
    emb = torch.zeros(1, len(window), 128)

    def measure(fn) -> dict:
        samples = []
        for _ in range(count + WARM):
            began = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - began)
        return stats(samples[WARM:])
    out = {'exact_keys_from_table': measure(lambda: mf.key_table(config, None, torch.tensor([window]), emb,
                                                                None)[0, -1]),
           'exact_keys_direct': measure(lambda: exact_keys(config, window))}
    g = torch.Generator().manual_seed(3)
    E = config.width()
    for drones in (16, 64, 256):
        items = [(torch.randn(4, 32, E, generator=g), torch.nn.functional.one_hot(torch.randint(0, E, (4,),
                  generator=g), E).float(), torch.randn(4, 32, generator=g), torch.ones(4), torch.ones(4),
                  torch.ones(4)) for _ in range(drones)]
        out[f'apply_{drones}_one_call_each'] = measure(lambda: [explicit.operator('apply', item) for item in items])
        out[f'apply_{drones}_batched'] = measure(lambda: explicit.operator(
            'apply', tuple(torch.stack(t) for t in zip(*items))).unbind())
    return out


def byte_steps(torch, count: int) -> dict:
    """The canonical and partitioned byte steps, eager and traced (native specialization)."""
    torch.set_num_threads(1)
    out = {}
    x = torch.tensor([[70]])
    for label, model, plan in (('canonical_eager', 'r13', False), ('canonical_traced', 'r13', True),
                               ('partition_eager', 'memory', False), ('partition_traced', 'memory', True)):
        tower = build(torch, model, None, None, plan)
        samples = []
        with torch.no_grad():
            state = tower.new_state(1)
            for i in range(count + WARM):
                began = time.perf_counter()
                tower.encode_byte(x, state) if plan else tower.encode_bytes(x, state)
                samples.append(time.perf_counter() - began)
        out[label] = stats(samples[WARM:])
    eager, traced = (build(torch, 'memory', None, None, p) for p in (False, True))
    with torch.no_grad():
        a, b = eager.new_state(1), traced.new_state(1)
        equal = True
        for byte in range(33, 97):
            y = torch.tensor([[byte]])
            equal &= torch.equal(eager.encode_bytes(y, a), traced.encode_byte(y, b))
        equal &= torch.equal(a.cells[0], b.cells[0])
    out['partition_traced_equals_eager'] = bool(equal)
    return out


def evolution(torch, ep, count: int) -> dict:
    """One byte-free evolution event: the R13 latent transition (frozen block) against an R14 explicit write and
    a read (no frozen block)."""
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.extension import ExtensionConfig
    from elpis_unified.relational.memory import MemoryOp
    from elpis_unified.relational.session import RelationalSession
    torch.set_num_threads(1)
    out = {}
    config = RelationalConfig(dense_hidden=64, extension=ExtensionConfig(relationships=('orient.stimulate',
                                                                                        'orient.evolve')))
    for plan in (False, True):
        tower = UnifiedTower(TowerConfig(relational=config)).eval()
        tower.requires_grad_(False)
        with torch.no_grad():
            gate = tower.relational.extension.heads['orient_stimulate_gate']
            gate.weight.zero_()
            gate.bias.fill_(20.0)
        tower.authority.capture()
        if plan:
            tower.install_inference_plan()
        session = RelationalSession(tower, specialized=plan)
        session.admit_initial(ep.pages[0], ep.x[0, :1])
        samples = []
        for t in range(count + WARM):
            ticket, _, _ = session.prepare_relational()
            began = time.perf_counter()
            report = session.evolve()
            elapsed = time.perf_counter() - began
            assert report['latent_transitions'] == 1
            session.commit(ticket, ep.x[0, (t + 1) % ep.x.shape[1]].reshape(1, 1))
            if t >= WARM:
                samples.append(elapsed)
        out['r13_latent_transition_' + ('traced' if plan else 'eager')] = stats(samples)
        session.retire()
    tower = build(torch, 'memory', None, None, False)
    from elpis_unified.relational.memory_session import MemorySession
    session = MemorySession(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :1])
    width = tower.relational.config.memory.width()
    for kind in ('overwrite', 'read', 'erase'):
        samples = []
        for t in range(count + WARM):
            key = torch.zeros(4, width)
            key[:, t % width] = 1
            began = time.perf_counter()
            op = MemoryOp(kind, session.memory_revisions(), session.memory_sequence + 1, key,
                          torch.ones(4, 32) if kind == 'overwrite' else None,
                          None if kind == 'read' else torch.ones(4))
            accepted, _ = session.apply_memory(op)
            samples.append(time.perf_counter() - began)
            assert accepted
        out[f'r14_direct_{kind}'] = stats(samples[WARM:])
    session.retire()
    best_r13 = min(out['r13_latent_transition_traced']['p50_us'], out['r13_latent_transition_eager']['p50_us'])
    out['speedup_direct_write_p50'] = round(best_r13 / out['r14_direct_overwrite']['p50_us'], 2)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', default=None, help='R13 compact relational state')
    parser.add_argument('--memory-weights', default=None)
    parser.add_argument('--count', type=int, default=300)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14'))
    args = parser.parse_args(argv)
    import os

    import torch
    from harness import environment, git_head, sha256_file

    from elpis_unified.relational import fixtures
    warnings.simplefilter('ignore', torch.jit.TracerWarning)
    ep = fixtures.chain(4242, rows=1, length=256)
    load = os.getloadavg()[0]
    head = {'environment': environment(), 'git': git_head(), 'load_average_at_start': load,
            'weights': {k: None if v is None else sha256_file(v)
                        for k, v in (('r13_compact', args.weights), ('memory_principal', args.memory_weights))}}
    performance = {'schema': 'elpis-r14-runtime-performance/1', **head, 'targets_us': TARGETS_US,
                   'complete_actions': {}, 'components_memory_one_hop': None, 'byte_free_evolution': None}
    for threads in (1, 4):
        performance['complete_actions'][f'{threads}_threads'] = complete(torch, ep, args.weights, args.memory_weights,
                                                                         threads, args.count)
        print(threads, json.dumps({k: {p: v['p50_us'] for p, v in e.items()} for k, e in
                                   performance['complete_actions'][f'{threads}_threads'].items()}), flush=True)
    performance['components_memory_one_hop'] = components(torch, ep, args.memory_weights, args.count)
    performance['byte_free_evolution'] = evolution(torch, ep, args.count)
    performance['temporary_allocation'] = allocations(torch, ep, args.weights, args.memory_weights)
    native = {'schema': 'elpis-r14-native-specialization/1', **head, 'byte_steps': byte_steps(torch, args.count),
              'specializations': specializations(torch, args.count),
              'note': 'the traced partition step is installed with the inference plan and invalidated with it; direct '
                      'exact keys equal the key table bit for bit and batched operator calls equal single calls '
                      '(q14_memory_contracts, q14_device); no numerical contract changes; the differentiable path is '
                      'unchanged and no native (non-traceable) inference path was added'}
    print(json.dumps(native['byte_steps']), flush=True)
    print(json.dumps(native['specializations']), flush=True)
    print(json.dumps(performance['byte_free_evolution']), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'runtime_performance.json').write_text(json.dumps(performance, indent=1) + '\n')
    (out / 'native_specialization.json').write_text(json.dumps(native, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
