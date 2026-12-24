#!/usr/bin/env python3
"""R13I: where a relational action spends its time, and what the specializations change.

    python -B tools/r13_profile.py --weights <compact relational state> [--operand-weights ...]

One drone at 1 and 4 threads: core-only, relational with 0, 1 and 2 hops forced, and the trained adaptive
policy, each with the eager kernels (the R12 execution) and the traced ones; internal transitions; operand
lookups; a torch profile (operator time against the rest, calls and allocations per action). Latencies are
complete actions (hypothesis and commitment). Weights are local files and never published.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')]
sys.path.insert(0, str(ROOT / 'qualification'))

WARM = 16
R12_REPORTED_US = {'core_direct': 1350.0, 'relational_direct': 3540.0, 'one_hop': 5590.0, 'two_hop': 7610.0}
TARGETS_US = {'core_direct_p50': 750, 'core_direct_p99': 1000, 'relational_direct_p50': 1000,
              'relational_direct_p99': 1500, 'one_hop_speedup': 2.0, 'two_hop_speedup': 2.0,
              'complete_relational_stretch': 1000}


def pct(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def stats(seconds) -> dict:
    us = [s * 1e6 for s in seconds]
    return {'n': len(us), 'p50_us': round(pct(us, .5), 1), 'p99_us': round(pct(us, .99), 1),
            'mean_us': round(statistics.fmean(us), 1), 'max_us': round(max(us), 1)}


def build(torch, relational=None, weights=None, force_hops=None, stimulate=None, specialized=False):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(relational=relational or RelationalConfig(dense_hidden=64))).eval()
    tower.requires_grad_(False)
    if weights:
        tower.relational.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    with torch.no_grad():
        if force_hops is not None:                 # the route weights are zeroed so the bias alone decides
            f = tower.relational.faculties
            for head, forced in ((f['orient'].heads['orient_route'], force_hops >= 1),
                                 (f['decide'].heads['decide_continue'], force_hops >= 2)):
                head.weight.zero_()
                head.bias.fill_(20.0 if forced else -20.0)
        if stimulate:                              # every position stimulates (internal event latency)
            f = tower.relational.extension.heads['orient_stimulate_gate']
            f.weight.zero_()
            f.bias.fill_(20.0)
    tower.authority.capture()
    if specialized:                                # the traced core recurrence and decision (R10/R11)
        tower.install_inference_plan()
    return tower


def stream(torch, length: int, seed: int = 4242):
    """A held-out mixed stream over a chain context: local bytes, lookups and pointer lookups."""
    from elpis_unified.relational import fixtures
    ep = fixtures.chain(seed, rows=1, length=length)
    return ep


def actions(torch, session, x, count: int, policy: str, relational_timer=None) -> tuple:
    """``count`` complete actions after warm-up: ``(seconds, hops per action)``."""
    samples, hops = [], []
    for t in range(count + WARM):
        byte = x[0, (t + 1) % x.shape[1]].reshape(1, 1)
        start = time.perf_counter()
        if policy == 'relational':
            ticket, _, report = session.prepare_relational()
        else:
            ticket, _, report = session.hypothesize('direct')
        session.commit(ticket, byte)
        elapsed = time.perf_counter() - start
        if t >= WARM:
            samples.append(elapsed)
            hops.append(report['hops'] if policy == 'relational' else 0)
    return samples, hops


def relational_latency(torch, threads: int, weights, count: int) -> dict:
    from elpis_unified.relational.session import RelationalSession
    from elpis_unified.session import TowerSession
    torch.set_num_threads(threads)
    ep = stream(torch, 256)
    out: dict = {'threads': threads}
    for label, force in (('forced_direct', 0), ('forced_one_hop', 1), ('forced_two_hop', 2), ('adaptive', None)):
        if force is None and not weights:
            continue
        for specialized in (False, True):
            tower = build(torch, weights=weights, force_hops=force, specialized=specialized)
            s = RelationalSession(tower, specialized=specialized)
            s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
            samples, hops = actions(torch, s, ep.x, count, 'relational')
            entry = stats(samples)
            entry['hops_per_action'] = round(statistics.fmean(hops), 3)
            out.setdefault(label, {})['specialized' if specialized else 'eager'] = entry
            s.retire()
    for specialized in (False, True):
        tower = build(torch, specialized=specialized)
        s = TowerSession(tower, specialized=specialized)
        s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        out.setdefault('core_direct', {})['specialized' if specialized else 'eager'] = stats(
            actions(torch, s, ep.x, count, 'direct')[0])
        s.retire()
    return out


def kernel_breakdown(torch, weights, count: int, specialized: bool) -> dict:
    """Per-kernel time of forced two-hop actions, and the resident read."""
    from elpis_unified.relational.session import RelationalSession
    torch.set_num_threads(1)
    ep = stream(torch, 256)
    tower = build(torch, weights=weights, force_hops=2, specialized=specialized)
    s = RelationalSession(tower, specialized=specialized)
    s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
    times: dict = {}

    def timed(name, fn):
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            out = fn(*args, **kwargs)
            times.setdefault(name, []).append(time.perf_counter() - start)
            return out
        return wrapped
    kernels = s.kernels
    for name in ('orient', 'hop', 'act'):
        setattr(kernels, name, timed(name, getattr(kernels, name)))
    carrier = s.model.resident
    carrier.read = timed('harp_read', carrier.read)
    s._window = timed('window', s._window) if tower.relational.config.extension is not None else s._window
    actions(torch, s, ep.x, count, 'relational')
    out = {name: stats(v) for name, v in times.items()}
    del carrier.read
    s.retire()
    return out


def component_breakdown(torch, weights, count: int, stimulation: bool = False) -> dict:
    """Per-component time of forced two-hop actions with the eager kernels (a traced graph cannot be split): per
    action, each relationship's block and heads, the input projections, APRA refinement, integration, Decode, the
    resident read, the register, validation and the recurrent step at commit. The timers add overhead: compare the
    components with each other, not their sum with an unprofiled latency. With ``stimulation`` the configuration
    adds ``orient.stimulate`` with its gate forced open (timing does not depend on weight values)."""
    from elpis_unified.relational import RelationalConfig, evolution, faculties as ops, session as rs
    from elpis_unified.relational.extension import ExtensionConfig
    torch.set_num_threads(1)
    ep = stream(torch, 256)
    config = RelationalConfig(dense_hidden=64, extension=ExtensionConfig(relationships=('orient.stimulate',))) \
        if stimulation else None
    tower = build(torch, relational=config, weights=None if stimulation else weights, force_hops=2,
                  stimulate=stimulation)
    s = rs.RelationalSession(tower, specialized=False)
    s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
    spent: dict = {}
    restore: list = []

    def patch(obj, name: str, label):
        """Time ``obj.name``; ``label`` is a string or a function of the call's arguments."""
        inner, own = getattr(obj, name), name in vars(obj)

        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            out = inner(*args, **kwargs)
            key = label(args) if callable(label) else label
            spent[key] = spent.get(key, 0.0) + time.perf_counter() - start
            return out
        setattr(obj, name, wrapped)
        restore.append((obj, name, inner if own else None))

    sub = tower.relational
    for name, faculty in sub.faculties.items():
        if name == 'act':                    # timed whole, inside the integration
            continue
        patch(faculty, 'represent', lambda args: 'relation:' + args[0])
        patch(faculty, 'project', f'projection:{name}')
        for head_name, head in faculty.heads.items():
            relation = max((r for r in faculty.relations if head_name.startswith(r.replace('.', '_'))), key=len)
            patch(head, 'forward', 'relation:' + relation)
    if sub.extension is not None:
        patch(sub.extension, 'emit', lambda args: 'relation:' + args[1])
    patch(sub, 'integrate', 'integration')
    patch(tower, 'act', 'decode')
    patch(ops, 'refine', 'apra_refinement')
    patch(evolution, 'step_serial', 'stimulated_recurrent_step')
    patch(rs, 'validate', 'revision_validation')
    for method in ('publish', 'read', 'read_operand', 'retain'):
        patch(rs.Register, method, 'register')
    carrier = s.model.resident
    patch(carrier, 'read' if tower.relational.config.extension is None else 'read_bounded', 'harp_read')
    patch(s.core.backbone, 'encode', 'recurrent_step')
    groups = {'router': ('relation:orient.route', 'relation:decide.continue'),
              'query_construction': ('relation:orient.query', 'relation:decide.query'),
              'publication': ('relation:orient.publish', 'relation:observe.publish', 'register'),
              'stimulation': ('relation:orient.stimulate',)}
    per_action: list = []
    try:
        for t in range(count + WARM):
            spent.clear()
            start = time.perf_counter()
            ticket, _, report = s.prepare_relational()
            s.commit(ticket, ep.x[0, (t + 1) % ep.x.shape[1]].reshape(1, 1))
            elapsed = time.perf_counter() - start
            if t >= WARM:
                row = dict(spent, action=elapsed)
                row.update({g: sum(spent.get(k, 0.0) for k in keys) for g, keys in groups.items()})
                per_action.append(row)
    finally:
        for obj, name, original in reversed(restore):
            if original is None:
                delattr(obj, name)
            else:
                setattr(obj, name, original)
        s.retire()
    keys = sorted({k for row in per_action for k in row})
    return {k: stats([row.get(k, 0.0) for row in per_action]) for k in keys}


def internal_events(torch, count: int) -> dict:
    """Internal transitions (``orient.evolve``): the latency of one evolve() event after a proposal."""
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.extension import ExtensionConfig
    from elpis_unified.relational.session import RelationalSession
    torch.set_num_threads(1)
    ep = stream(torch, 256)
    out = {}
    config = RelationalConfig(dense_hidden=64,
                              extension=ExtensionConfig(relationships=('orient.stimulate', 'orient.evolve')))
    for specialized in (False, True):
        tower = build(torch, relational=config, stimulate=True, specialized=specialized)
        s = RelationalSession(tower, specialized=specialized)
        s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        transitions, reflections = [], []
        for t in range(count + WARM):
            ticket, _, _ = s.prepare_relational()
            start = time.perf_counter()
            s.evolve()
            middle = time.perf_counter()
            s.evolve(reflect=True)
            end = time.perf_counter()
            s.commit(ticket, ep.x[0, (t + 1) % ep.x.shape[1]].reshape(1, 1))
            if t >= WARM:
                transitions.append(middle - start)
                reflections.append(end - middle)
        out['specialized' if specialized else 'eager'] = {'transition': stats(transitions),
                                                          'reflection': stats(reflections)}
        s.retire()
    return out


def operand_latency(torch, weights, count: int) -> dict:
    """Operand-lookup actions on identity pages (the E configuration), encoder passes included."""
    from elpis_unified.relational import RelationalConfig, fixtures13
    from elpis_unified.relational.extension import ExtensionConfig
    from elpis_unified.relational.session import RelationalSession
    torch.set_num_threads(1)
    ep = fixtures13.operand_lookup(4321, rows=1, length=256, queries=30)
    config = RelationalConfig(dense_hidden=64, extension=ExtensionConfig(
        relationships=('orient.lookup', 'decide.lookup'), candidate_limit=1024))
    out = {}
    for specialized in (False, True):
        tower = build(torch, relational=config, weights=weights, specialized=specialized)
        s = RelationalSession(tower, specialized=specialized)
        s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        samples, hops = actions(torch, s, ep.x, count, 'relational')
        entry = stats(samples)
        entry['hops_per_action'] = round(statistics.fmean(hops), 3)
        out['specialized' if specialized else 'eager'] = entry
        s.retire()
    out['weights'] = 'trained' if weights else 'untrained (learned query source)'
    return out


def profile_split(torch, weights, specialized: bool) -> dict:
    from elpis_unified.relational.session import RelationalSession
    torch.set_num_threads(1)
    tower = build(torch, weights=weights, force_hops=2, specialized=specialized)
    ep = stream(torch, 256)
    s = RelationalSession(tower, specialized=specialized)
    s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
    actions(torch, s, ep.x, 8, 'relational')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        actions(torch, s, ep.x, 32 - WARM, 'relational')
    events = prof.key_averages()
    operators = sum(e.self_cpu_time_total for e in events)
    allocated = sum(max(0, e.self_cpu_memory_usage) for e in events)
    calls = sum(e.count for e in events if not e.key.startswith('['))
    wall = []
    for t in range(40, 72):
        start = time.perf_counter()
        ticket, _, _ = s.prepare_relational()
        s.commit(ticket, ep.x[0, t + 1:t + 2].reshape(1, 1))
        wall.append(time.perf_counter() - start)
    top = sorted(events, key=lambda e: -e.self_cpu_time_total)[:12]
    s.retire()
    return {'actions_profiled': 32, 'operator_self_us_per_action': round(operators / 32, 1),
            'operator_calls_per_action': round(calls / 32, 1),
            'allocated_bytes_per_action': round(allocated / 32),
            'wall_p50_us_unprofiled': round(statistics.median(wall) * 1e6, 1),
            'top_operators': [{'op': e.key, 'self_us_per_action': round(e.self_cpu_time_total / 32, 1),
                               'calls_per_action': round(e.count / 32, 1)} for e in top]}


def context_read(torch, pages_list=(16, 64, 256, 1024)) -> list:
    """The bounded exact read at growing same-cue candidate counts."""
    from elpis_unified.relational import fixtures13
    from elpis_unified.relational.session import RelationalSession
    torch.set_num_threads(1)
    out = []
    for pages in pages_list:
        tower = build(torch)
        ep = fixtures13.operand_lookup(99, rows=1, length=16, distractors=pages - 16) if pages > 16 \
            else fixtures13.operand_lookup(99, rows=1, length=16)
        s = RelationalSession(tower)
        s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        carrier, cue = s.model.resident, s._cue()
        u = torch.randn(1, 128, generator=torch.Generator().manual_seed(1))
        read = dict(generation=carrier.generation, requested=True, cursor=24, authority=tower.authority,
                    limit=1 << 20)
        samples = []
        for _ in range(200):
            start = time.perf_counter()
            carrier.read_bounded(tower.harp, cue, u, **read)
            samples.append(time.perf_counter() - start)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
            carrier.read_bounded(tower.harp, cue, u, **read)
        temporary = sum(max(0, e.self_cpu_memory_usage) for e in prof.key_averages())
        candidates = len(carrier.cue_candidates(int(carrier.cue(cue))))
        resident = sum(t.numel() * t.element_size() for t in (carrier.pages, carrier.keys, carrier.cues,
                                                               carrier.order))
        out.append({'candidates': candidates, 'read': stats(samples), 'allocated_bytes_per_read': temporary,
                    'resident_bytes': resident,
                    'raw_bytes': carrier.pages.numel(), 'derived_bytes_per_raw_byte': round(
                        (resident - carrier.pages.numel()) / carrier.pages.numel(), 2)})
        s.retire()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', default=None, help='compact relational state (adaptive policy)')
    parser.add_argument('--operand-weights', default=None)
    parser.add_argument('--count', type=int, default=400)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R13' / 'runs' / 'profile.json'))
    args = parser.parse_args(argv)
    import torch
    from harness import environment, git_head, sha256_file
    report = {'schema': 'elpis-r13-profile/1', 'environment': environment(), 'git': git_head(),
              'weights': None if args.weights is None else {'sha256': sha256_file(args.weights),
                                                            'name': Path(args.weights).name},
              'r12_reported_us': R12_REPORTED_US, 'targets_us': TARGETS_US}
    report['latency'] = [relational_latency(torch, t, args.weights, args.count) for t in (1, 4)]
    report['kernels_two_hop'] = {label: kernel_breakdown(torch, args.weights, args.count // 2, spec)
                                 for label, spec in (('eager', False), ('specialized', True))}
    report['components_two_hop'] = component_breakdown(torch, args.weights, args.count // 2)
    report['components_stimulated'] = component_breakdown(torch, args.weights, args.count // 2, stimulation=True)
    report['internal_events'] = internal_events(torch, args.count // 2)
    report['operand_lookups'] = operand_latency(torch, args.operand_weights, args.count // 2)
    report['profile_two_hop'] = {label: profile_split(torch, args.weights, spec)
                                 for label, spec in (('eager', False), ('specialized', True))}
    report['bounded_read'] = context_read(torch)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report['latency'], indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
