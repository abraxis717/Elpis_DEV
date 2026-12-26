#!/usr/bin/env python3
"""R10: conservation of the shared-tower swarm runtime against independent reference sessions.

The reference for every drone is a ``TowerSession`` on its own frozen tower with
identical weights, executed alone. The swarm runs the same per-drone scripts on
one shared tower with batched, interleaved execution. Predeclared tolerance on
this CPU host: **bit equality** of every logit and recurrent tensor, and
equality of every committed byte, route, retrieval selection, evidence path,
revision counter and resident buffer. No tolerance is used unless a check says so.
"""
from __future__ import annotations

import gc
import random
import sys
import time
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

SEED = 40001
POLICIES = ('direct', 'refined', 'adaptive', 'direct', 'recurrent')


def configs() -> dict:
    from elpis_unified import EvidenceRefinerConfig, ExpertConfig, TowerConfig
    from elpis_unified.config import EXPERT_SITES
    return {'core': TowerConfig(),
            'evidence': TowerConfig(evidence=EvidenceRefinerConfig()),
            'full': TowerConfig.full(),
            'experts': TowerConfig.full(experts=ExpertConfig(sites=EXPERT_SITES))}


def frozen(config, *, ties: bool = False):
    from elpis_unified import UnifiedTower
    tower = UnifiedTower(config).eval().requires_grad_(False)
    if tower.experts is not None:            # make the experts matter (fresh output weights are zero)
        with torch.no_grad():
            tower.experts.bank.down.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(7))
    if ties:                                 # every logit equal: argmax and margin ties on every action
        with torch.no_grad():
            tower.core.backbone.final.weight.zero_()
    tower.authority.capture()
    return tower


def context(seed: int, pages: int = 32) -> torch.Tensor:
    return torch.randint(32, 127, (pages, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def history(seed: int) -> torch.Tensor:
    return torch.randn(512, generator=torch.Generator().manual_seed(seed))


# ----------------------------------------------------------------- scripts
def make_script(drone: int, steps: int, *, policies=POLICIES, temporal=True, teacher=False,
                observe_every=7, evict=True) -> list:
    """A deterministic per-drone operation list (seeded by the drone index)."""
    rng = random.Random(1000 + drone)
    script = []
    for i in range(steps):
        if temporal and i % 5 == 2:
            script.append(('temporal', rng.gauss(0, 1)))
        if observe_every and i % observe_every == 3:
            data = bytes(rng.randrange(32, 127) for _ in range(rng.choice((5, 33, 70, 96))))
            script.append(('observe', data, rng.random() < 0.8))
        if evict and i == steps // 2 and drone % 3 == 0:
            script.append(('evict', 2))
        if i == 2 * steps // 3 and drone % 4 == 1:
            script.append(('seal',))
        policy = policies[(i + drone) % len(policies)]
        page = rng.randrange(32)
        byte = rng.randrange(32, 127) if teacher else None
        script.append(('act', policy, page, byte))
    return script


class Reference:
    """One drone executed alone through ``TowerSession`` on its own tower."""

    def __init__(self, config, pages, prefix, temporal_seed=None, *, ties=False, tower=None):
        from elpis_unified.session import TowerSession
        from elpis_unified.temporal import TemporalChannel
        self.pages = pages
        self.channel = None if temporal_seed is None else TemporalChannel(history(temporal_seed))
        self.session = TowerSession(tower or frozen(config, ties=ties), temporal=self.channel)
        self.session.admit_initial(pages, prefix)
        self.log: list = []

    def run(self, script) -> list:
        s = self.session
        for op in script:
            if op[0] == 'temporal':
                self.channel.observe(op[1])
            elif op[0] == 'observe':
                self.log.append(('observe', s.observe_external(op[1], resident=op[2])))
            elif op[0] == 'evict':
                self.log.append(('evict', s.evict_oldest(op[1])))
            elif op[0] == 'seal':
                self.log.append(('seal', s.seal()))
            else:
                _, policy, page, byte = op
                if policy == 'recurrent' and s.model.evidence is None:
                    policy = 'direct'
                kwargs = {'prefix': self.pages[page, :24]} if policy in ('refined', 'adaptive') else {}
                ticket, logits, report = s.hypothesize(policy, **kwargs)
                chosen = int(logits[0].argmax()) if byte is None else byte
                s.commit(ticket, torch.tensor([[chosen]]))
                self.log.append(('act', chosen, report['route'], logits, getattr(s, 'last_evidence_path', None)))
        return self.log


class SwarmDrones:
    """The same scripts on one shared tower: each round submits one operation per drone."""

    def __init__(self, tower, specs, *, config=None):
        from elpis_unified.swarm.runtime import SwarmRuntime
        from elpis_unified.temporal import TemporalChannel
        self.runtime = SwarmRuntime(tower, config)
        self.pages = [spec[0] for spec in specs]
        self.channels = [None if seed is None else TemporalChannel(history(seed)) for _, _, seed in specs]
        self.ids = self.runtime.create_many([dict(pages=p, prefix=x, temporal=c)
                                             for (p, x, _), c in zip(specs, self.channels)])
        self.logs: list = [[] for _ in specs]

    def run(self, scripts, *, order=None) -> list:
        rt = self.runtime
        cursors = [0] * len(scripts)
        order = list(range(len(scripts))) if order is None else order
        while any(c < len(s) for c, s in zip(cursors, scripts)):
            waiting = []
            for k in order:
                script = scripts[k]
                # temporal samples and boundary operations precede the drone's next action
                while cursors[k] < len(script) and script[cursors[k]][0] != 'act':
                    op = script[cursors[k]]
                    cursors[k] += 1
                    if op[0] == 'temporal':
                        self.channels[k].observe(op[1])
                        continue
                    if op[0] == 'observe':
                        request = rt.observe(self.ids[k], op[1], resident=op[2])
                        rt.run([request])
                        self.logs[k].append(('observe', request.result()))
                    else:
                        session = rt.drones[self.ids[k]].session
                        value = session.evict_oldest(op[1]) if op[0] == 'evict' else session.seal()
                        self.logs[k].append((op[0], value))
                if cursors[k] >= len(script):
                    continue
                _, policy, page, byte = script[cursors[k]]
                cursors[k] += 1
                if policy == 'recurrent' and rt.tower.evidence is None:
                    policy = 'direct'
                kwargs = {'prefix': self.pages[k][page, :24]} if policy in ('refined', 'adaptive') else {}
                waiting.append((k, rt.act(self.ids[k], policy, byte=byte, **kwargs)))
            rt.run([r for _, r in waiting])
            for k, request in waiting:
                chosen, logits, route = request.result()
                path = getattr(rt.drones[self.ids[k]].session, 'last_evidence_path', None)
                self.logs[k].append(('act', chosen, route, logits, path))
        return self.logs

    def session(self, k):
        return self.runtime.drones[self.ids[k]].session


# ----------------------------------------------------------------- storage (contiguous or segmented)
def resident_tensors(carrier) -> dict:
    """The resident context in the contiguous carrier's form (the segmented one materialized)."""
    if hasattr(carrier, 'materialize'):
        return carrier.materialize()
    return {name: getattr(carrier, name) for name in ('pages', 'keys', 'cues', 'order', 'codes')}


def bank_of(evidence) -> torch.Tensor:
    """The retained address-bank rows as one tensor."""
    return torch.cat(evidence.parts()) if hasattr(evidence, 'parts') else evidence.provider.bank


def storage_tensors(carrier) -> list:
    if hasattr(carrier, 'blocks'):
        return [t for block in carrier.blocks for t in block.tensors()]
    return [carrier.pages, carrier.keys]


# ----------------------------------------------------------------- comparisons
class Conservation:
    """Error figures over every action compared in exact mode (expected to stay at zero)."""

    def __init__(self):
        self.actions = self.top1 = 0
        self.abs = self.rel = self.kl = self.state = 0.0

    def logits(self, expected: torch.Tensor, got: torch.Tensor) -> None:
        self.actions += 1
        self.top1 += int(expected.argmax() == got.argmax())
        difference = float((expected - got).abs().max())
        self.abs = max(self.abs, difference)
        self.rel = max(self.rel, difference / max(float(expected.abs().max()), 1e-12))
        p, q = expected.double().log_softmax(-1), got.double().log_softmax(-1)
        self.kl = max(self.kl, float((p.exp() * (p - q)).sum(-1).max()))

    def note(self) -> dict:
        return {'compared_actions': self.actions, 'top1_agreement': self.top1 / max(self.actions, 1),
                'max_abs_logit_error': self.abs, 'max_relative_logit_error': self.rel,
                'max_kl_divergence': self.kl, 'max_recurrent_state_error': self.state}


EXACT = Conservation()


def compare_logs(expected: list, got: list) -> str | None:
    if len(expected) != len(got):
        return f'{len(got)} events, expected {len(expected)}'
    for i, (a, b) in enumerate(zip(expected, got)):
        if a[0] != b[0]:
            return f'event {i}: {b[0]} expected {a[0]}'
        if a[0] != 'act':
            if a[1] != b[1]:
                return f'event {i} {a[0]}: {b[1]} expected {a[1]}'
            continue
        if a[1] != b[1] or a[2] != b[2] or a[4] != b[4]:
            return f'event {i}: byte/route/path {b[1], b[2], b[4]} expected {a[1], a[2], a[4]}'
        EXACT.logits(a[3], b[3])
        if not torch.equal(a[3], b[3]):
            return f'event {i}: logits differ by {float((a[3] - b[3]).abs().max()):.3e}'
    return None


def same_state(reference, session) -> str | None:
    a, b = reference, session
    tensors = [('hidden', a._h, b._h), *[(f'cells{i}', x, y) for i, (x, y) in enumerate(zip(a._s.cells, b._s.cells))],
               *[(f'tails{i}', x, y) for i, (x, y) in enumerate(zip(a._s.tails, b._s.tails))]]
    history_a, history_b = getattr(a._s, 'history', None), getattr(b._s, 'history', None)
    if history_a is not None:
        tensors.append(('history', history_a, history_b))
    for name, x, y in tensors:
        if x.is_floating_point():
            EXACT.state = max(EXACT.state, float((x - y).abs().max()))
        if not torch.equal(x, y):
            return f'{name} differs'
    if (a.position, bytes(a.recent)) != (b.position, bytes(b.recent)):
        return 'position or recent bytes differ'
    ra, rb = a.revisions(), b.revisions()
    if ra != rb:
        return f'revisions differ: { {k: (rb[k], ra[k]) for k in ra if ra[k] != rb[k]} }'
    ca, cb = a.model.resident, b.model.resident
    expected, got = resident_tensors(ca), resident_tensors(cb)
    for name in ('pages', 'keys', 'cues', 'order', 'codes'):
        if not torch.equal(expected[name], got[name]):
            return f'resident {name} differ'
    if (list(ca._pending_pages), ca._pending_cues, bytes(ca._tail)) != \
            (list(cb._pending_pages), cb._pending_cues, bytes(cb._tail)):
        return 'resident pending directory or tail differs'
    if a.resident_evidence is not None:
        b.materialize_evidence()                                  # the swarm builds it lazily
        ea, eb = a.resident_evidence, b.resident_evidence
        if eb is None:                  # legitimate only after a weight transition (stale, never read)
            if b._weight_generation == b.model.authority.generation:
                return 'address bank missing'
        elif not torch.equal(bank_of(ea), bank_of(eb)) or ea.provider.end != eb.provider.end:
            return 'address bank differs'
    return None


def build_specs(n: int, *, contexts: int = 3, pages: int = 32, temporal=True) -> list:
    out = []
    for i in range(n):
        ctx = context(100 + i % contexts, pages)
        length = (16, 40, 64)[i % 3]
        out.append((ctx, ctx.reshape(-1)[:length], (500 + i) if temporal else None))
    return out


def equivalence(suite, label: str, config, *, drones: int, steps: int, runtime_config=None, ties=False,
                order=None, teacher=False, temporal=True, policies=POLICIES, extra_drones: int = 0,
                expected=None):
    specs = build_specs(drones + extra_drones, temporal=temporal)
    scripts = [make_script(i, steps, teacher=teacher, temporal=temporal, policies=policies)
               for i in range(drones + extra_drones)]
    if expected is None:
        expected = []
        for i in range(drones):
            reference = Reference(config, specs[i][0], specs[i][1], specs[i][2], ties=ties)
            reference.run(scripts[i])
            expected.append(reference)
    swarm = SwarmDrones(frozen(config, ties=ties), specs, config=runtime_config)
    logs = swarm.run(scripts, order=order)
    problems = []
    for i in range(drones):
        problem = compare_logs(expected[i].log, logs[i]) or same_state(expected[i].session, swarm.session(i))
        if problem:
            problems.append(f'drone {i}: {problem}')
    acts = sum(1 for log in logs[:drones] for e in log if e[0] == 'act')
    suite.check(not problems, f'{label}: {drones} drones x {steps} steps equal their reference sessions bit for bit',
                acts=acts, problems=problems[:4])
    stats = swarm.runtime.note()
    return expected, swarm, stats


TOLERANCE = 1e-4       # predeclared, non-exact kernels only: logit and state absolute error


def tolerant(suite, label: str, config, runtime_config, *, drones: int, steps: int, expected=None):
    """Non-exact kernels: same bytes, routes, paths and counters; logits and state within ``TOLERANCE``."""
    specs = build_specs(drones)
    scripts = [make_script(i, steps) for i in range(drones)]
    if expected is None:
        expected = []
        for i in range(drones):
            reference = Reference(config, specs[i][0], specs[i][1], specs[i][2])
            reference.run(scripts[i])
            expected.append(reference)
    swarm = SwarmDrones(frozen(config), specs, config=runtime_config)
    logs = swarm.run(scripts)
    worst_logit = worst_state = 0.0
    discrete = []
    for i in range(drones):
        for a, b in zip(expected[i].log, logs[i]):
            if a[0] != 'act':
                if a[1] != b[1]:
                    discrete.append((i, a[0]))
                continue
            if (a[1], a[2], a[4]) != (b[1], b[2], b[4]):
                discrete.append((i, 'byte/route/path', a[1], b[1]))
                break
            worst_logit = max(worst_logit, float((a[3] - b[3]).abs().max()))
        ref, got = expected[i].session, swarm.session(i)
        worst_state = max(worst_state, float((ref._h - got._h).abs().max()),
                          float((ref._s.cells[0] - got._s.cells[0]).abs().max()))
        if ref.revisions() != got.revisions():
            discrete.append((i, 'revisions'))
    suite.check(not discrete and worst_logit <= TOLERANCE and worst_state <= TOLERANCE,
                f'{label}: bytes, routes, counters equal; logits and state within {TOLERANCE}',
                logit_error=worst_logit, state_error=worst_state, discrete=discrete[:4])
    suite.metric(f'{label}/max_logit_error', worst_logit)
    suite.metric(f'{label}/max_state_error', worst_state)
    return expected


def inexact_modes(suite):
    from elpis_unified.swarm.runtime import RuntimeConfig
    config = configs()['core']
    expected = tolerant(suite, 'core/plain-batched', config, RuntimeConfig(exact=False), drones=6, steps=200)
    tolerant(suite, 'core/compiled', config, RuntimeConfig(exact=False, graph='compiled'), drones=6, steps=200,
             expected=expected)
    suite.expect_raise(lambda: RuntimeConfig(graph='compiled') and __import__(
        'elpis_unified.swarm.runtime', fromlist=['SwarmRuntime']).SwarmRuntime(frozen(config),
                                                                             RuntimeConfig(graph='compiled')),
        RuntimeError, 'compiled kernels are refused in exact mode')


def switches(suite):
    """Runtime switches change arithmetic without a weight generation; admissions must follow them."""
    from elpis_unified.session import TowerSession
    from elpis_unified.swarm.runtime import SwarmRuntime
    for name, config in (('experts', configs()['experts']), ('lexical', configs()['full'])):
        tower = frozen(config)
        runtime = SwarmRuntime(tower)
        ctx = context(5, 16)
        prefix = ctx.reshape(-1)[:32]
        states = {}
        for on in (True, False, True):
            if name == 'experts':
                tower.experts.disabled = set() if on else set(tower.experts.norms)
            else:
                tower.lexical.enabled = on
            session = runtime.drones[runtime.create(ctx, prefix)].session
            reference = TowerSession(tower)
            reference.admit_initial(ctx, prefix)
            suite.check(torch.equal(session._h, reference._h) and torch.equal(session._s.cells[0], reference._s.cells[0]),
                        f'switches/{name}/{"on" if on else "off"}: admission follows the switch (reference equal)')
            states.setdefault(on, session._h.clone())
            reference.retire()
        suite.check(not torch.equal(states[True], states[False]), f'switches/{name}: the switch changes the state')
        runtime.close()


def lazy_evidence(suite):
    """Whatever triggers the lazy build (first use, first append or first eviction), the bank and every
    later bank update equal the reference built at admission."""
    from elpis_unified.session import TowerSession
    from elpis_unified.swarm.runtime import SwarmRuntime
    config = configs()['evidence']
    pages = context(100, 24)
    prefix = pages.reshape(-1)[:40]
    runtime = SwarmRuntime(frozen(config))
    data = bytes(range(32, 127))
    for trigger in ('use', 'append', 'evict'):
        reference = TowerSession(frozen(config))
        reference.admit_initial(pages, prefix)
        ident = runtime.create(pages, prefix)
        session = runtime.drones[ident].session
        suite.check(session.resident_evidence is None, f'lazy/{trigger}: nothing built at creation')
        ops = {'use': [('use',), ('append',), ('evict',)], 'append': [('append',), ('use',), ('evict',)],
               'evict': [('evict',), ('append',), ('use',)]}[trigger]
        problems = []
        for k, op in enumerate(ops):
            if op[0] == 'append':
                reference.observe_external(data)
                runtime.run([runtime.observe(ident, data)])
            elif op[0] == 'evict':
                reference.evict_oldest(2)
                session.evict_oldest(2)
            else:
                expected_ticket, expected_logits = reference.prepare_recurrent(3)
                request = runtime.propose(ident, 'recurrent', hops=3)
                runtime.run([request])
                ticket, logits, _ = request.result()
                if not torch.equal(logits, expected_logits):
                    problems.append(f'{op[0]}: logits differ')
                runtime.run([runtime.discard(ident, ticket)])
                reference.discard(expected_ticket)
            if k == 0:
                suite.check(session.resident_evidence is not None, f'lazy/{trigger}: the trigger built the bank')
            difference = same_state(reference, session)
            if difference:
                problems.append(f'{op[0]}: {difference}')
        a, b = reference.resident_evidence, session.resident_evidence
        suite.check(not problems and torch.equal(bank_of(a), bank_of(b)) and a.pages_encoded == b.pages_encoded,
                    f'lazy/{trigger}: bank, state, logits and revisions equal the reference after every step',
                    problems=problems)
        runtime.retire(ident)
        reference.retire()


def queued(suite, config, *, drones: int = 8, steps: int = 30):
    """Every drone's whole script (mixed routes and observations) is queued up front, so the
    scheduler alone decides the interleaving; each drone still equals its reference."""
    from elpis_unified.swarm.runtime import RuntimeConfig
    specs = build_specs(drones, temporal=False)
    scripts = [[op for op in make_script(i, steps, temporal=False, observe_every=4, evict=False) if op[0] != 'seal']
               for i in range(drones)]
    expected = []
    for i in range(drones):
        reference = Reference(config, specs[i][0], specs[i][1])
        reference.run(scripts[i])
        expected.append(reference)
    for order in ('rotate', 'oldest'):
        swarm = SwarmDrones(frozen(config), specs, config=RuntimeConfig(order=order, queue_limit=4 * steps))
        requests = []
        for i, script in enumerate(scripts):
            entries = []
            for op in script:
                if op[0] == 'observe':
                    entries.append(('observe', swarm.runtime.observe(swarm.ids[i], op[1], resident=op[2])))
                    continue
                _, policy, page, byte = op
                if policy == 'recurrent' and swarm.runtime.tower.evidence is None:
                    policy = 'direct'
                kwargs = {'prefix': specs[i][0][page, :24]} if policy in ('refined', 'adaptive') else {}
                entries.append(('act', swarm.runtime.act(swarm.ids[i], policy, **kwargs)))
            requests.append(entries)
        swarm.runtime.run([r for entries in requests for _, r in entries])
        problems = []
        for i, entries in enumerate(requests):
            log = [('observe', r.result()) if kind == 'observe' else ('act', *r.result()[0:1], r.result()[2],
                                                                        r.result()[1]) for kind, r in entries]
            wanted = [e if e[0] == 'observe' else e[:4] for e in expected[i].log]
            for k, (a, b) in enumerate(zip(wanted, log)):
                if a[0] == 'act':
                    EXACT.logits(a[3], b[3])
                if a[:3] != b[:3] or (a[0] == 'act' and not torch.equal(a[3], b[3])):
                    problems.append(f'drone {i} event {k}')
                    break
            difference = same_state(expected[i].session, swarm.session(i))
            if difference or len(log) != len(wanted):
                problems.append(f'drone {i}: {difference}')
        suite.check(not problems, f'queued/{order}: {drones} drones with queued mixed scripts equal their references',
                    problems=problems[:4])


def outcome(fn):
    try:
        return ('ok', fn())
    except Exception as exc:
        return ('raised', type(exc).__name__, str(exc))


def weight_transition(suite):
    """A controlled weight transition (advance + capture): every later operation of an existing drone
    succeeds or is rejected exactly as in the reference session, and new drones match new sessions."""
    from elpis_unified.session import TowerSession
    from elpis_unified.swarm.runtime import SwarmRuntime
    for name in ('core', 'evidence', 'full'):
        config = configs()[name]
        pages = context(100, 24)
        prefix = pages.reshape(-1)[:40]
        towers = [frozen(config), frozen(config)]
        reference = TowerSession(towers[0])
        reference.admit_initial(pages, prefix)
        runtime = SwarmRuntime(towers[1])
        ident = runtime.create(pages, prefix)
        session = runtime.drones[ident].session

        def ref_act(policy, **kwargs):
            ticket, logits, report = reference.hypothesize(policy, **kwargs)
            byte = int(logits[0].argmax())
            reference.commit(ticket, torch.tensor([[byte]]))
            return byte, report['route'], logits

        def swarm_act(policy, **kwargs):
            request = runtime.act(ident, policy, **kwargs)
            runtime.run([request])
            byte, logits, route = request.result()
            return byte, route, logits

        def swarm_observe(data):
            request = runtime.observe(ident, data)
            runtime.run([request])
            return request.result()

        ref_act('direct'), swarm_act('direct')
        for tower in towers:
            with torch.no_grad():
                tower.core.backbone.embed.weight.add_(0.01)
            tower.authority.advance()
            tower.authority.capture()
        recurrent = ['recurrent'] if config.evidence is not None else []
        steps = ['direct', 'refined', *recurrent, 'observe', 'adaptive', 'direct', 'evict', *recurrent, 'direct']
        problems = []
        for k, step in enumerate(steps):
            if step == 'observe':
                a = outcome(lambda: reference.observe_external(b'external bytes after the transition' * 2))
                b = outcome(lambda: swarm_observe(b'external bytes after the transition' * 2))
            elif step == 'evict':
                a, b = outcome(lambda: reference.evict_oldest(2)), outcome(lambda: session.evict_oldest(2))
            else:
                kwargs = {'prefix': pages[3, :24]} if step in ('refined', 'adaptive') else {}
                a, b = outcome(lambda: ref_act(step, **kwargs)), outcome(lambda: swarm_act(step, **kwargs))
            if a[0] != b[0] or (a[0] == 'raised' and a[1:] != b[1:]):
                problems.append(f'{k} {step}: {b[:3] if b[0] == "raised" else b[0]} expected '
                                f'{a[:3] if a[0] == "raised" else a[0]}')
            elif a[0] == 'ok' and isinstance(a[1], tuple):
                EXACT.logits(a[1][2], b[1][2])
                if a[1][:2] != b[1][:2] or not torch.equal(a[1][2], b[1][2]):
                    problems.append(f'{k} {step}: result differs')
            elif a[0] == 'ok' and a[1] != b[1]:
                problems.append(f'{k} {step}: {b[1]} expected {a[1]}')
            if reference.revisions() != session.revisions():
                problems.append(f'{k} {step}: revisions differ '
                                f'{ {x: (session.revisions()[x], v) for x, v in reference.revisions().items() if session.revisions()[x] != v} }')
        suite.check(not problems and same_state(reference, session) is None,
                    f'transition/{name}: results, rejections, revisions and state equal the reference',
                    problems=problems[:4])
        twin = frozen(config)                    # same seed, then the same transition
        with torch.no_grad():
            twin.core.backbone.embed.weight.add_(0.01)
        twin.authority.advance()
        twin.authority.capture()
        fresh = TowerSession(twin)
        fresh.admit_initial(pages, prefix)
        new = runtime.drones[runtime.create(pages, prefix)].session
        difference = same_state(fresh, new)
        suite.check(difference is None, f'transition/{name}: a new drone equals a new session', difference=difference)
        runtime.close()


def at_scale(suite, drones: int = 256, steps: int = 10):
    """Each of ``drones`` swarm drones equals a reference session fed the same operations; the references
    run one after another on one tower (the starting runtime holds one session per tower)."""
    config = configs()['evidence']
    specs = build_specs(drones, temporal=False)
    scripts = [make_script(i, steps, temporal=False, observe_every=5) for i in range(drones)]
    from elpis_unified.carrier import CorrectedCarrier
    swarm = SwarmDrones(frozen(config), specs)
    logs = swarm.run(scripts)
    tower = frozen(config)
    problems = []
    for i in range(drones):
        tower.harp.resident = CorrectedCarrier()         # its counters start at zero, as on a new tower
        reference = Reference(config, specs[i][0], specs[i][1], tower=tower)
        reference.run(scripts[i])
        problem = compare_logs(reference.log, logs[i]) or same_state(reference.session, swarm.session(i))
        if problem:
            problems.append(f'drone {i}: {problem}')
        reference.session.retire()
    suite.check(not problems, f'scale: {drones} drones x {steps} mixed steps equal their reference sessions',
                problems=problems[:4])
    suite.metric('max_drones_conserved_end_to_end', drones)


def concurrent_clients(suite, threads: int = 4, per_thread: int = 2, steps: int = 30):
    """Client threads submit to and drive one runtime at the same time; each drone equals its
    reference, and no drone state keeps an autograd graph."""
    import threading
    config = configs()['full']
    drones = threads * per_thread
    specs = build_specs(drones, temporal=False)
    scripts = [[op for op in make_script(i, steps, temporal=False, observe_every=6, evict=False) if op[0] != 'seal']
               for i in range(drones)]
    expected = []
    for i in range(drones):
        reference = Reference(config, specs[i][0], specs[i][1])
        reference.run(scripts[i])
        expected.append(reference)
    swarm = SwarmDrones(frozen(config), specs)
    rt = swarm.runtime
    logs: list = [[] for _ in range(drones)]
    errors: list = []
    barrier = threading.Barrier(threads)

    def client(t: int) -> None:
        try:
            barrier.wait()
            mine = range(t * per_thread, (t + 1) * per_thread)
            for j in range(len(scripts[0])):
                submitted = []
                for i in mine:
                    op = scripts[i][j]
                    if op[0] == 'observe':
                        submitted.append((i, 'observe', rt.observe(swarm.ids[i], op[1], resident=op[2])))
                        continue
                    _, policy, page, byte = op
                    if policy == 'recurrent' and rt.tower.evidence is None:
                        policy = 'direct'
                    kwargs = {'prefix': specs[i][0][page, :24]} if policy in ('refined', 'adaptive') else {}
                    submitted.append((i, 'act', rt.act(swarm.ids[i], policy, **kwargs)))
                rt.run([r for _, _, r in submitted])
                for i, kind, r in submitted:
                    if kind == 'observe':
                        logs[i].append(('observe', r.result()))
                    else:
                        byte, logits, route = r.result()
                        path = getattr(swarm.session(i), 'last_evidence_path', None)
                        logs[i].append(('act', byte, route, logits, path))
        except Exception as exc:                             # surfaced as a failed check
            errors.append(f'thread {t}: {type(exc).__name__}: {exc}')
    workers = [threading.Thread(target=client, args=(t,)) for t in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(600)
    problems = list(errors)
    for i in range(drones):
        problem = compare_logs(expected[i].log, logs[i]) or same_state(expected[i].session, swarm.session(i))
        if problem:
            problems.append(f'drone {i}: {problem}')
    suite.check(not problems, f'concurrency: {threads} client threads over {drones} drones equal the references',
                problems=problems[:4])
    graphs = []
    for i in range(drones):
        s = swarm.session(i)
        tensors = [s._h, *s._s.cells, *s._s.tails, *storage_tensors(s.model.resident)]
        if s.resident_evidence is not None:
            tensors.append(bank_of(s.resident_evidence))
        graphs += [i for t in tensors if t.requires_grad or t.grad_fn is not None]
    suite.check(not graphs, 'no drone state retains an autograd graph', drones=sorted(set(graphs)))


def removal(suite):
    """Retiring unrelated drones mid-run, and admitting others, leaves every remaining drone on its
    reference trajectory."""
    config = configs()['core']
    specs = build_specs(10)
    scripts = [make_script(i, 24) for i in range(10)]
    expected = []
    for i in range(4):
        reference = Reference(config, specs[i][0], specs[i][1], specs[i][2])
        reference.run(scripts[i])
        expected.append(reference)
    swarm = SwarmDrones(frozen(config), specs)
    half = [len(s) // 2 for s in scripts]
    swarm.run([s[:h] for s, h in zip(scripts, half)])
    for k in range(4, 10):
        swarm.runtime.retire(swarm.ids[k])
    for _ in range(3):
        ctx = context(300, 32)
        swarm.runtime.create(ctx, ctx.reshape(-1)[:48])
    logs = swarm.run([s[h:] for s, h in zip(scripts[:4], half[:4])])
    problems = []
    for i in range(4):
        problem = compare_logs(expected[i].log, logs[i]) or same_state(expected[i].session, swarm.session(i))
        if problem:
            problems.append(f'drone {i}: {problem}')
    suite.check(not problems, 'retiring and admitting unrelated drones leaves the others unchanged',
                problems=problems[:4])


def scaling(suite):
    """Memory, throughput and latency against drone count (predeclared: each added drone adds the same
    storage, tower storage constant, batched throughput at 64 drones at least twice one drone's)."""
    from elpis_unified.swarm.ownership import analyse
    from elpis_unified.swarm.runtime import SwarmRuntime
    tower = frozen(configs()['core'])
    runtime = SwarmRuntime(tower)
    ctx = context(7, 32)
    private, total, towers, rate, latency = {}, {}, {}, {}, {}
    for n in (1, 16, 64):
        ids = runtime.create_many([dict(pages=ctx, prefix=ctx.reshape(-1)[:64])] * n)
        for _ in range(3):
            runtime.run([runtime.act(i) for i in ids])
        report = analyse([tower], {f'd{i}': [runtime.drones[i].session, runtime.drones[i].session.model.resident]
                                   for i in ids})
        private[n] = sorted(set(report['private_bytes_per_drone'].values()))
        total[n] = sum(report['private_bytes_per_drone'].values()) + report['shared_between_drones_bytes']
        towers[n] = report['tower_bytes']
        samples = []
        started = time.perf_counter()
        for _ in range(max(10, 320 // n)):
            at = time.perf_counter()
            requests = [runtime.act(i) for i in ids]
            runtime.run(requests)
            samples += [r.finished - at for r in requests]
        rate[n] = len(samples) / (time.perf_counter() - started)
        samples.sort()
        latency[n] = {'p50_ms': round(samples[len(samples) // 2] * 1e3, 3),
                      'p99_ms': round(samples[int(len(samples) * 0.99)] * 1e3, 3)}
        for i in ids:
            runtime.retire(i)
    suite.metric('scaling/private_bytes_per_drone', private)
    suite.metric('scaling/bytes_per_second', {n: round(v, 1) for n, v in rate.items()})
    suite.metric('scaling/latency', latency)
    marginal = ((total[16] - total[1]) / 15, (total[64] - total[16]) / 48)
    suite.metric('scaling/drone_storage_total', total)
    suite.metric('scaling/marginal_storage_per_drone', marginal)
    suite.check(marginal[0] == marginal[1] == private[64][-1] and private[16] == private[64],
                'every added drone adds the same private storage, independent of the count',
                marginal=marginal, private=private)
    suite.check(towers[1] == towers[16] == towers[64], 'tower storage does not grow with the number of drones')
    suite.check(rate[64] >= 2 * rate[1], 'batched execution at 64 drones commits at least twice as fast',
                rate=rate)


# ----------------------------------------------------------------- sections
def conservation(suite):
    from elpis_unified.swarm.runtime import RuntimeConfig
    cfgs = configs()
    references = {}
    for name, config in cfgs.items():
        references[name], swarm, stats = equivalence(suite, f'{name}/autoregressive', config, drones=6, steps=24)
        sizes = [b[1] for b in swarm.runtime.batches]
        suite.metric(f'{name}/mean_batch', round(sum(sizes) / len(sizes), 2))
        suite.metric(f'{name}/context_pool', stats['context'])
        suite.check(max(sizes) >= 4, f'{name}: compatible operations were actually batched', largest=max(sizes))
    equivalence(suite, 'full/teacher-forced', cfgs['full'], drones=4, steps=16, teacher=True)
    for policy in ('immediate', 'bounded'):
        equivalence(suite, f'full/{policy}-dispatch', cfgs['full'], drones=6, steps=24,
                    runtime_config=RuntimeConfig(policy=policy, max_delay_us=200.0), expected=references['full'])
    for name in ('core', 'full'):
        order = list(range(6))
        random.Random(9).shuffle(order)
        equivalence(suite, f'{name}/permuted-submission', cfgs[name], drones=6, steps=24, order=order,
                    expected=references[name])
        equivalence(suite, f'{name}/with-7-unrelated-drones', cfgs[name], drones=6, steps=24, extra_drones=7,
                    expected=references[name])
    equivalence(suite, 'core/eager-kernels', cfgs['core'], drones=6, steps=24,
                runtime_config=RuntimeConfig(graph='eager'), expected=references['core'])
    equivalence(suite, 'full/unshared-context', cfgs['full'], drones=6, steps=24,
                runtime_config=RuntimeConfig(share_context=False), expected=references['full'])
    equivalence(suite, 'core/all-ties', cfgs['core'], drones=4, steps=12, ties=True)


def long_horizon(suite):
    """Autoregressive recurrent drift over thousands of steps (bit equality, so drift must be zero)."""
    config = configs()['core']
    expected, swarm, _ = equivalence(suite, 'core/long-horizon', config, drones=4, steps=1500,
                                     policies=('direct',))
    suite.metric('long_horizon_steps_per_drone', 1500)


def near_ties(suite):
    """Adaptive routing exactly at its threshold: identical margins give identical routes."""
    from elpis_unified.session import TowerSession
    from elpis_unified.swarm.runtime import SwarmRuntime
    config = configs()['core']
    pages = context(100)
    prefix = pages.reshape(-1)[:40]
    reference = TowerSession(frozen(config))
    reference.admit_initial(pages, prefix)
    runtime = SwarmRuntime(frozen(config))
    ids = runtime.create_many([dict(pages=pages, prefix=prefix)] * 3)
    agreed = 0
    for i in range(12):
        ticket, logits = reference.prepare()
        top = logits.topk(2, -1).values
        margin = float((top[:, 0] - top[:, 1]).min())
        reference.discard(ticket)
        tau = margin if i % 2 == 0 else float(torch.nextafter(torch.tensor(margin), torch.tensor(float('inf'))))
        ticket, logits, report = reference.hypothesize('adaptive', prefix=pages[i, :24], tau=tau)
        byte = int(logits.argmax())
        reference.commit(ticket, torch.tensor([[byte]]))
        requests = [runtime.act(d, 'adaptive', prefix=pages[i, :24], tau=tau) for d in ids]
        runtime.run(requests)
        agreed += all(r.result()[0] == byte and r.result()[2] == report['route'] and torch.equal(r.result()[1], logits)
                      for r in requests)
    suite.check(agreed == 12, 'adaptive decisions at tau equal to (and one ulp above) the margin match', agreed=agreed)


def lifecycle(suite):
    """Creation and retirement churn, cancellation and failure isolation."""
    from elpis_unified.swarm.runtime import Backpressure, RuntimeConfig, SwarmRuntime
    config = configs()['evidence']
    tower = frozen(config)
    runtime = SwarmRuntime(tower, RuntimeConfig(queue_limit=4))
    pages = [context(100 + i) for i in range(4)]
    keep = runtime.create_many([dict(pages=pages[0], prefix=pages[0].reshape(-1)[:32])] * 2)
    sessions = []
    rng = random.Random(3)
    for cycle in range(60):
        ids = runtime.create_many([dict(pages=pages[rng.randrange(4)], prefix=pages[0].reshape(-1)[:8 + cycle % 3])
                                   for _ in range(8)])
        requests = [runtime.act(i, ('direct', 'recurrent')[rng.randrange(2)]) for i in ids + keep]
        observes = [runtime.observe(ids[0], bytes(rng.randrange(32, 127) for _ in range(40)))]
        runtime.run(requests + observes)
        sessions.extend(weakref.ref(runtime.drones[i].session) for i in ids)
        for i in ids:
            runtime.retire(i)
    gc.collect()
    alive = sum(1 for r in sessions if r() is not None)
    pool = runtime.pool.note()
    suite.check(alive == 0, 'every retired session is reclaimed', alive=alive)
    if runtime.config.context == 'segmented':      # one admission: its block, directory and evidence segment
        holds = (pool['blocks'], pool['directories'], pool['evidence_segments']) == (1, 1, 1)
    else:
        holds = pool['contexts'] == 1 and pool['address_banks'] == 1
    suite.check(holds, 'the context pool holds only the surviving drones content', pool=pool)
    suite.metric('churn', {'cycles': 60, 'drones_created': runtime.counters['created'],
                           'retired': runtime.counters['retired'], 'pool': pool})

    # failure isolation: a stale ticket and a poisoned state fail only their own request
    a, b = keep
    proposal = runtime.propose(a)
    runtime.run([proposal])
    ticket = proposal.result()[0]
    runtime.run([runtime.commit(a, ticket, 65)])
    stale = runtime.commit(a, ticket, 65)
    others = runtime.act(b)
    runtime.run([stale, others])
    suite.check(stale.state == 'failed' and others.state == 'done'
                and runtime.drones[a].session.rejections == 1,
                'a repeated commitment fails and is counted without affecting other drones')
    session = runtime.drones[a].session
    good_h = session._h
    session._h = good_h * float('nan')
    poisoned, fine = runtime.act(a), runtime.act(b)
    runtime.run([poisoned, fine])
    suite.check(poisoned.state == 'failed' and 'finite' in str(poisoned.error) and fine.state == 'done',
                'a non-finite row fails only its drone inside a shared batch', error=str(poisoned.error))
    session._h = good_h
    suite.check(session._pending is None and runtime.act(a) and True, 'the drone continues after the failure')
    runtime.run()

    # cancellation: queued and running requests
    queued = [runtime.act(b) for _ in range(3)]
    runtime.cancel(queued[1])
    running = runtime.act(a, 'recurrent')
    runtime.step()                                   # start programs
    runtime.cancel(running)
    runtime.run()
    suite.check([r.state for r in queued] == ['done', 'cancelled', 'done'] and running.state == 'cancelled'
                and runtime.drones[a].session._pending is None,
                'cancelled requests release their ticket and leave other requests intact',
                states=[r.state for r in queued] + [running.state])
    rejected = None
    try:
        for _ in range(6):
            runtime.act(b)
    except Backpressure as exc:
        rejected = str(exc)
    runtime.run()
    suite.check(rejected is not None, 'a full per-drone queue applies backpressure', error=rejected)
    runtime.suspend(b)
    parked, moving = runtime.act(b), runtime.act(a)
    runtime.run([moving])
    for _ in range(3):
        runtime.step()
    suite.check(moving.state == 'done' and parked.state == 'queued', 'a suspended drone does not progress')
    runtime.resume(b)
    runtime.run([parked])
    suite.check(parked.state == 'done', 'a resumed drone progresses')
    runtime.retire(a)
    survivor = runtime.act(b)
    runtime.run([survivor])
    suite.check(survivor.state == 'done', 'retiring one drone leaves the others and shared weights intact')
    runtime.close()


def sharing_invariants(suite):
    """One parameter set; shared content is copy-on-write."""
    from elpis_unified.swarm.runtime import SwarmRuntime
    tower = frozen(configs()['evidence'])
    runtime = SwarmRuntime(tower)
    pages = context(100)
    ids = runtime.create_many([dict(pages=pages, prefix=pages.reshape(-1)[:32])] * 3)
    sessions = [runtime.drones[i].session for i in ids]
    suite.check(all(s.resident_evidence is None and s.has_evidence for s in sessions),
                'no address bank is built before first use')
    for s in sessions:
        s.materialize_evidence()
    names = {id(p) for p in tower.parameters()}
    suite.check(all({id(p) for p in s.model.parameters()} == names for s in sessions),
                'every drone executes the shared parameter objects (no copies)')
    carriers = [s.model.resident for s in sessions]
    banks = [s.resident_evidence.provider for s in sessions]
    segmented = runtime.config.context == 'segmented'

    def storage(k):
        if segmented:
            return [*carriers[k].blocks, *sessions[k].resident_evidence.segments]
        return [carriers[k].pages.data_ptr(), banks[k].bank.data_ptr()]
    suite.check(all(storage(k) == storage(0) and carriers[k].codes is carriers[0].codes
                    and banks[k].table is banks[0].table for k in range(3)),
                'identical contexts share pages, keys, byte codes, address table and bank storage')

    def content(k):
        data = resident_tensors(carriers[k])
        return data['pages'].clone(), data['keys'].clone(), bank_of(sessions[k].resident_evidence).clone()
    before = content(2)
    runtime.run([runtime.observe(ids[0], bytes(range(32, 127)) * 2)])
    sessions[1].evict_oldest(3)
    unchanged = all(torch.equal(x, y) for x, y in zip(content(2), before))
    suite.check(unchanged and len(carriers[0].pages) > 32 and len(carriers[1].pages) == 29,
                'one drone appending or evicting never alters another drone context')
    if segmented:           # the shared prefix stays; only the appended block and segment are new
        owns = (storage(0)[0] is storage(2)[0] and len(carriers[0].blocks) == 2
                and carriers[0].blocks[1] not in carriers[2].blocks
                and len(sessions[0].resident_evidence.segments) == 2
                and sessions[0].resident_evidence.segments[0] is sessions[2].resident_evidence.segments[0])
    else:
        owns = all(x != y for x, y in zip(storage(0), storage(2)))
    suite.check(owns, 'the appending drone owns its new extent')


def temporal_nonblocking(suite):
    """A stalled forecaster on the shared temporal executor never delays byte execution."""
    import threading
    from elpis_unified.swarm.runtime import SwarmRuntime
    from elpis_unified.swarm.temporal import TemporalExecutor
    from elpis_unified.temporal import TemporalChannel
    release = threading.Event()

    def stalled(window):
        release.wait(20)
        return None

    tower = frozen(configs()['core'])
    runtime = SwarmRuntime(tower)
    pages = context(100)
    channels = [TemporalChannel(history(1 + i), forecaster=stalled if i == 0 else None) for i in range(4)]
    ids = runtime.create_many([dict(pages=pages, prefix=pages.reshape(-1)[:16], temporal=c) for c in channels])
    executor = TemporalExecutor()
    for k in range(8):
        for i, channel in enumerate(channels):
            executor.submit(channel, 0.1 * (k + i))
    done = 0
    for _ in range(16):
        requests = [runtime.act(i) for i in ids]
        runtime.run(requests)
        done += sum(r.state == 'done' for r in requests)
    blocked = not release.is_set()
    release.set()
    executor.drain()
    executor.close()
    suite.check(done == 64 and blocked, 'all 64 bytes commit while one forecaster is stalled', done=done)
    suite.check(executor.processed + executor.dropped == 32 and executor.errors == 0,
                'every submitted sample is processed or counted as dropped', note=executor.note())


def utility(suite):
    """The existing synthetic assays, evaluated through the swarm and the reference session."""
    from elpis_unified import EvidenceRefinerConfig, TowerConfig, UnifiedTower, assays
    from elpis_unified.session import TowerSession
    from elpis_unified.swarm.runtime import SwarmRuntime
    from elpis_unified.training import Trainer, TrainingConfig

    for task, steps in (('local', 200), ('retention', 200), ('evidence', 400)):
        torch.manual_seed(SEED)
        config = TowerConfig(seed=SEED, evidence=EvidenceRefinerConfig() if task == 'evidence' else None)
        trainer = Trainer(UnifiedTower(config), TrainingConfig(tbptt=assays.TBPTT))
        for step in range(steps):
            trainer.step([assays.training_batch(task, SEED, step)])
        trainer.close()
        tower = trainer.tower
        tower.requires_grad_(False)
        tower.authority.capture()
        batch = assays.heldout(task, SEED, count=1)[0]
        pages = context(5, 16)
        results = {}
        for runner in ('reference', 'swarm'):
            predictions = []
            if runner == 'reference':
                for row in range(len(batch.x)):
                    session = TowerSession(tower)
                    ctx, prefix, target = _assay_drone(task, batch, row, pages)
                    session.admit_initial(ctx, prefix)
                    predictions.append(_assay_answer(task, batch, row, target, session.hypothesize, session.commit))
                    session.retire()
            else:
                runtime = SwarmRuntime(tower)
                specs = [_assay_drone(task, batch, row, pages) for row in range(len(batch.x))]
                ids = runtime.create_many([dict(pages=c, prefix=p) for c, p, _ in specs])
                predictions = _assay_swarm(task, batch, runtime, ids, [t for _, _, t in specs])
                runtime.close()
            results[runner] = predictions
        correct = {k: sum(int(p == y) for p, y, *_ in v) for k, v in results.items()}
        total = sum(len(_assay_positions(task, batch, row)) for row in range(len(batch.x)))
        for a, b in zip(results['reference'], results['swarm']):
            EXACT.logits(a[2], b[2])
        same = all(a[0] == b[0] and torch.equal(a[2], b[2]) for a, b in zip(results['reference'], results['swarm']))
        suite.check(same and len(results['reference']) == len(results['swarm']),
                    f'{task} assay: swarm predictions and logits equal the reference session', scored=total)
        suite.metric(f'utility/{task}', {'steps': steps, 'positions': len(results['swarm']),
                                         'reference_correct': correct['reference'],
                                         'swarm_correct': correct['swarm']})


def _assay_positions(task, batch, row) -> list:
    if task == 'evidence':
        return [t.position for t in batch.evidence if t.row == row]
    mask = torch.ones(batch.x.shape[1], dtype=torch.bool) if batch.mask is None else batch.mask[row]
    return [int(i) for i in mask.nonzero().flatten()][:12]


def _assay_drone(task, batch, row, pages):
    """(resident pages, prefix, scored positions) for one assay row."""
    positions = _assay_positions(task, batch, row)
    if task == 'evidence':
        target = next(t for t in batch.evidence if t.row == row)
        ctx = torch.cat((target.archive.reshape(-1, 32).to(torch.uint8), pages))
        return ctx, batch.x[row, :target.position + 1].to(torch.uint8), [target.position]
    return pages, batch.x[row, :1].to(torch.uint8), positions


def _assay_answer(task, batch, row, positions, hypothesize, commit):
    """Teacher-forced byte-by-byte run; returns the last scored (prediction, label, logits)."""
    start = positions[0] if task == 'evidence' else 0
    answer = None
    for t in range(start if task == 'evidence' else 0, positions[-1] + 1):
        ticket, logits, _ = hypothesize('recurrent' if task == 'evidence' else 'direct')
        if t in positions:
            answer = (int(logits.argmax()), int(batch.y[row, t]), logits)
        commit(ticket, torch.tensor([[int(batch.x[row, t + 1]) if t + 1 < batch.x.shape[1] else 0]]))
    return answer


def _assay_swarm(task, batch, runtime, ids, positions) -> list:
    answers = [None] * len(ids)
    starts = [p[0] if task == 'evidence' else 0 for p in positions]
    cursor = list(starts)
    while True:
        live = [i for i in range(len(ids)) if cursor[i] <= positions[i][-1]]
        if not live:
            return answers
        proposals = {i: runtime.propose(ids[i], 'recurrent' if task == 'evidence' else 'direct') for i in live}
        runtime.run(proposals.values())
        commits = []
        for i in live:
            ticket, logits, _ = proposals[i].result()
            t = cursor[i]
            if t in positions[i]:
                answers[i] = (int(logits.argmax()), int(batch.y[i, t]), logits)
            following = int(batch.x[i, t + 1]) if t + 1 < batch.x.shape[1] else 0
            commits.append(runtime.commit(ids[i], ticket, following))
            cursor[i] += 1
        runtime.run(commits)


def exactness_kernels(suite):
    """The row-exact mode on this host: calibration, operator check and larger batches."""
    from elpis_unified.swarm.exact import self_check, vector_block
    from elpis_unified.swarm.ops import Kernels
    check = self_check(torch.float32)
    suite.check(check['ok'], 'batched operators equal per-item operators (float32)', report=check)
    suite.check(self_check(torch.float64)['ok'], 'batched operators equal per-item operators (float64)')
    suite.metric('vector_block', {'float32': vector_block(torch.float32), 'float64': vector_block(torch.float64)})
    for name, counts in (('core', (1, 2, 17, 128, 256)), ('full', (1, 2, 17, 64)), ('experts', (1, 2, 17, 64))):
        tower = frozen(configs()[name])
        traced, eager = Kernels(tower), Kernels(tower, graph='eager')
        lexical = tower.lexical is not None
        for n in counts:
            g = torch.Generator().manual_seed(n)
            state = tower.new_state(n)
            with torch.no_grad():
                tower.encode_bytes(torch.randint(0, 256, (n, 20), generator=g), state)
            cells = [state.cells[0][i:i + 1].clone() for i in range(n)]
            tails = [state.tails[0][i:i + 1].clone() for i in range(n)]
            histories = [state.history[i:i + 1].clone() for i in range(n)] if lexical else None
            data = [[int(b)] for b in torch.randint(0, 256, (n,), generator=g)]
            signals = [float(v) if i % 3 == 0 else None for i, v in enumerate(torch.randn(n, generator=g).tanh())]
            a = traced.advance(cells, tails, histories, data, signals)
            b = eager.advance(cells, tails, histories, data, signals)
            worst = 0
            for i in range(n):
                s = tower.new_state(1)
                s.cells, s.tails = [cells[i].clone()], [tails[i]]
                if lexical:
                    s.history = histories[i]
                with torch.no_grad():
                    if signals[i] is not None:
                        tower.condition(s, torch.tensor([signals[i]], dtype=torch.float32))
                    h = tower.encode_bytes(torch.tensor([data[i]]), s)[:, -1]
                    logits = tower.decision(h, 'one', None, allow_plan=False)
                ha = a[0][i:i + 1]
                same = (torch.equal(h, ha) and torch.equal(s.cells[0], a[1][i:i + 1])
                        and torch.equal(s.tails[0], a[2][i:i + 1]) and torch.equal(h, b[0][i:i + 1])
                        and torch.equal(logits, traced.decide([ha], 'one')[0]))
                if lexical:
                    same = same and torch.equal(s.history, a[3][i:i + 1])
                worst += not same
            chunked = 0
            if n in (2, 17):
                for length in (2, 5, 33, 70):
                    chunk = torch.randint(0, 256, (n, length), generator=g).tolist()
                    c = traced.advance(cells, tails, histories, chunk, signals)
                    for i in range(n):
                        d = traced.advance([cells[i]], [tails[i]], None if histories is None else [histories[i]],
                                           [chunk[i]], [signals[i]])
                        chunked += not all(torch.equal(x[i:i + 1], y) for x, y in zip(c[:3], d[:3]))
                suite.check(chunked == 0, f'{name} N={n}: chunked ingestion equals each drone run alone',
                            rows_wrong=chunked)
            batched = traced.decide([a[0][i:i + 1] for i in range(n)], 'one')[0]
            with torch.no_grad():
                singles = torch.cat([tower.decision(a[0][i:i + 1], 'one', None, allow_plan=False) for i in range(n)])
            suite.check(worst == 0 and torch.equal(batched, singles),
                        f'{name} N={n}: traced and eager kernels equal per-row canonical execution', rows_wrong=worst)


def main() -> int:
    suite = Suite('q10_swarm', 'R10', seed=SEED)
    torch.manual_seed(SEED)
    exactness_kernels(suite)
    conservation(suite)
    queued(suite, configs()['full'])
    inexact_modes(suite)
    switches(suite)
    lazy_evidence(suite)
    weight_transition(suite)
    at_scale(suite)
    concurrent_clients(suite)
    removal(suite)
    scaling(suite)
    near_ties(suite)
    long_horizon(suite)
    sharing_invariants(suite)
    lifecycle(suite)
    temporal_nonblocking(suite)
    utility(suite)
    suite.metric('exact_conservation', EXACT.note())
    suite.check(EXACT.actions > 0 and EXACT.abs == 0.0 and EXACT.state == 0.0 and EXACT.top1 == EXACT.actions,
                'every compared exact-mode action: zero logit and state error, identical top-1', **EXACT.note())
    suite.block('cuda_execution', 'no CUDA device: the swarm runtime is unqualified on GPU')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
