#!/usr/bin/env python3
"""R13 extension mechanics: R12 parity, additive parameters, neutrality, exact operand lookups, no future
information, frozen conservation and resume under the new training objectives, serving and swarm equality,
and the bounded exact read beyond 64 candidates. Learned quality is measured by the studies, not here.
"""
from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()

ALL = ('orient.stimulate', 'orient.lookup', 'decide.lookup', 'orient.retain', 'observe.retain', 'state.operand',
       'state.copy')
# evidence stimulation is defined for the learned query only, so it is combined with everything but lookups
STIMULATING = ('orient.stimulate', 'orient.retain', 'observe.retain', 'state.operand', 'state.copy')


def tower(torch, relationships=ALL, extra=(), control=None, noise=0.0, seed=40001, head_seed=3, **ext):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.extension import ExtensionConfig
    base = RelationalConfig()
    extension = None if relationships is None else ExtensionConfig(relationships=relationships,
                                                                   stimulus_control=control, **ext)
    cfg = RelationalConfig(dense_hidden=64, relationships=base.relationships + tuple(extra), extension=extension)
    t = UnifiedTower(TowerConfig(seed=seed, relational=cfg))
    if noise:
        g = torch.Generator().manual_seed(head_seed)
        with torch.no_grad():
            for n, p in t.relational.named_parameters():
                if 'heads' in n:
                    p.add_(torch.randn(p.shape, generator=g) * (noise if p.dim() == 2 else noise / 3))
    return t


def sealed(t):
    t.seal_inference()
    return t


def parity(suite, torch):
    from elpis_unified import TowerConfig
    from elpis_unified.relational import RelationalConfig, evolution, fixtures, forward
    suite.check('extension' not in TowerConfig(relational=RelationalConfig()).to_dict()['relational'],
                'a configuration without an extension serializes as R12 did')
    t = tower(torch, None, noise=0.05)
    bad = []
    for family in fixtures.FAMILIES:
        ep = fixtures.FAMILIES[family](11, rows=4, length=24)
        for decisions in ('soft', 'hard'):
            for ablate in ((), ('register',), ('relation:decide.query',), ('ersa_recurrence',)):
                with torch.no_grad():
                    a = forward.run(t, ep, decisions=decisions, ablate=frozenset(ablate))
                    b = evolution.run(t, ep, decisions=decisions, ablate=frozenset(ablate))
                    same = torch.equal(forward.plan_logits(t, a), evolution.plan_logits(t, b)) and all(
                        torch.equal(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(forward.Trace)
                        if f.name != 'logits' and getattr(a, f.name) is not None)
                if not same:
                    bad.append((family, decisions, ablate))
    suite.check(not bad, 'the extended executor without an extension equals the R12 forward bit for bit '
                         '(every R12 family, soft and hard, with interventions)', differing=bad[:5])
    plain = dict(tower(torch, None).named_parameters())
    extended = tower(torch, STIMULATING + ('orient.evolve',), extra=('observe.stimulate',))
    moved = [n for n, p in extended.named_parameters() if n in plain and not torch.equal(p, plain[n])]
    suite.check(not moved, 'extension parameters are additive: every R12 parameter is initialized identically',
                moved=moved[:4])
    suite.metric('extension_parameters', extended.relational.parameter_report()['extension'])
    # neutral until trained: an untrained extension changes no hard decision and no logit. Without stimulation
    # relationships the execution is bit for bit; a stimulating configuration runs the one-position serial
    # recurrence, equal to the R12 chunked one only to float32 rounding
    ep = fixtures.chain(5, rows=4)
    for label, relationships, extra, limit in (
            ('lookup and retention', ('orient.lookup', 'decide.lookup', 'orient.retain', 'observe.retain',
                                      'state.operand', 'state.copy'), (), 0.0),
            ('stimulation and internal transitions', STIMULATING + ('orient.evolve',), ('observe.stimulate',), 1e-5)):
        untrained, reference = tower(torch, relationships, extra=extra), tower(torch, None, extra=extra)
        with torch.no_grad():
            a = evolution.run(reference, ep, decisions='hard')
            b = evolution.run(untrained, ep, decisions='hard')
            difference = float((evolution.plan_logits(reference, a) - evolution.plan_logits(untrained, b)).abs().max())
        suite.check(difference <= limit and torch.equal(a.plan(), b.plan()),
                    f'an untrained extension ({label}) is neutral in hard execution', largest=difference, limit=limit)


def lookups(suite, torch):
    from elpis_unified.relational import faculties as ops, fixtures13, operands as opn
    from elpis_unified.relational.extension import ExtensionConfig
    t = tower(torch)
    encoder = opn.OperandEncoder(t, b'CTXT:ns0')
    for unseen in (False, True):
        ep = fixtures13.operand_lookup(99, rows=16, unseen=unseen, chain_share=0.0, distractors=20,
                                       prefix_distractors=8)
        keys, mask = ops.page_keys(t, ep.pages), ops.cue_mask(ep.pages, b'CTXT:ns0')
        hit, total, margin = 0, 0, 1.0
        for r, at in ep.mask.nonzero().tolist():
            length = 1
            while 65 <= int(ep.x[r, at - 1 - length]) <= 90:
                length += 1
            operand = ep.x[r, at - length:at].to(torch.uint8)[None]
            q = t.harp.project_query(encoder.queries(operand))[0]
            scores = (keys[r] @ q).masked_fill(~mask[r], -9.0)
            top = scores.topk(2).values
            hit += int(scores.argmax()) == int(ep.gold[r, at, 0])
            margin = min(margin, float((top[0] - top[1]).detach()))
            total += 1
        suite.check(total > 0 and hit == total,
                    f'the gold operand selects the gold page for every {"unseen" if unseen else "familiar"} identity',
                    hit=hit, total=total, minimum_margin=round(margin, 5))
    bounded = opn.OperandEncoder(t, b'CTXT:ns0', limit=8)
    operands = torch.randint(65, 91, (40, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(3))
    one_by_one = torch.cat([bounded.queries(o[None]) for o in operands])
    suite.check(len(bounded.cache) <= 8 and torch.equal(one_by_one, torch.cat([encoder.queries(o[None])
                                                                              for o in operands])),
                'the operand query cache is bounded and eviction changes no query', entries=len(bounded.cache))


def causality(suite, torch):
    """Serving decisions at position t use nothing after t (training runs all positions at once)."""
    from elpis_unified.relational import evolution, fixtures13
    ep = fixtures13.recall_lookup(8, rows=4, length=32)
    cut = 14
    later = ep.x.clone()
    later[:, cut + 1:] = torch.randint(48, 123, later[:, cut + 1:].shape, generator=torch.Generator().manual_seed(2))
    other = dataclasses.replace(ep, x=later, y=ep.y.clone())
    for label, relationships, extra in (('lookups and retention', ALL, ()),
                                        ('stimulation and retention', STIMULATING, ('observe.stimulate',))):
        t = tower(torch, relationships, extra=extra, noise=0.3)
        for decisions in ('soft', 'hard'):
            with torch.no_grad():
                a = evolution.run(t, ep, decisions=decisions)
                b = evolution.run(t, other, decisions=decisions)
                la, lb = evolution.plan_logits(t, a), evolution.plan_logits(t, b)
            same = torch.equal(la[:, :, :cut + 1], lb[:, :, :cut + 1]) and torch.equal(a.p1[:, :cut + 1],
                                                                                      b.p1[:, :cut + 1])
            suite.check(same, f'{label}, {decisions}: changing bytes after position {cut} changes nothing at or '
                              'before it (no future information)')
    suite.expect_raise(lambda: tower(torch, ALL, extra=('observe.stimulate',)), ValueError,
                       'evidence stimulation with operand lookups is rejected (training and serving would differ)')
    t = tower(torch, ALL, noise=0.3)
    # a value reached through the register is never retained again (no self-sustaining loop)
    with torch.no_grad():
        head = t.relational.extension.heads['orient_lookup']
        head.bias.zero_()
        head.bias[-1] = 50.0                              # always the register source
        t.relational.extension.heads['observe_retain_gate'].bias.fill_(5.0)
        trace = evolution.run(t, ep, decisions='hard')
    suite.check(float(trace.retain_e.abs().max()) == 0.0, 'register-sourced lookups feed no retention',
                largest=float(trace.retain_e.abs().max()))


def training(suite, torch):
    from elpis_unified.relational.training import FrozenTrainer, TrainSpec
    arms = {
        'counterfactual': (dict(relationships=None), {'credit': 'counterfactual'}),
        'retention': (dict(relationships=('orient.retain', 'observe.retain', 'state.operand', 'state.copy')), {}),
        'stimulation_both': (dict(relationships=('orient.stimulate',), extra=('observe.stimulate',)), {}),
        'internal': (dict(relationships=('orient.stimulate', 'orient.evolve'), extra=('observe.stimulate',)), {}),
        'operand_lookup': (dict(relationships=('orient.lookup', 'decide.lookup')),
                           {'families': ('operand_lookup', 'local'), 'curriculum': ()}),
    }
    conservation = {}
    for name, (build, spec) in arms.items():
        t = tower(torch, **build)
        buffers = {n: b.clone() for n, b in t.named_buffers()}
        trainer = FrozenTrainer(t, TrainSpec(steps=32, cost=0.02, **spec))
        history = trainer.train(8)
        report = trainer.frozen_conservation()
        conservation[name] = report['unchanged']
        suite.check(report['unchanged'] and all(torch.equal(b, buffers[n]) for n, b in t.named_buffers())
                    and all(h['loss'] == h['loss'] for h in history),
                    f'{name}: finite training with every frozen parameter and buffer unchanged')
        trainer.close()
    suite.metric('frozen_conservation', conservation)
    for name in ('retention', 'internal', 'counterfactual'):
        build, spec = arms[name]
        full = tower(torch, **build)
        a = FrozenTrainer(full, TrainSpec(steps=32, **spec))
        a.train(10)
        half = tower(torch, **build)
        b = FrozenTrainer(half, TrainSpec(steps=32, **spec))
        b.train(5)
        with tempfile.TemporaryDirectory() as tmp:
            b.save(Path(tmp) / 'ck.pt')
            resumed = FrozenTrainer.load(Path(tmp) / 'ck.pt', tower(torch, **build))
        resumed.train(5)
        flat = lambda m: torch.cat([p.detach().flatten() for p in m.relational.parameters()])  # noqa: E731
        suite.check(torch.equal(flat(full), flat(resumed.tower)),
                    f'{name}: a resumed run equals the uninterrupted run bit for bit')


def serving(suite, torch):
    from elpis_unified.relational import evolution, fixtures13
    from elpis_unified.relational.session import RelationalSession
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    cases = {
        'operand lookups': (dict(relationships=ALL, noise=0.3), fixtures13.operand_lookup(7, rows=2, length=24)),
        'recall and retention': (dict(relationships=ALL, noise=0.3, head_seed=5),
                                 fixtures13.recall_lookup(8, rows=2, length=24)),
        'stimulation': (dict(relationships=('orient.stimulate',), extra=('observe.stimulate',), noise=0.3,
                             head_seed=9), fixtures13.mixed(9, rows=2, length=24)),
        'internal transitions': (dict(relationships=('orient.stimulate', 'orient.evolve'),
                                      extra=('observe.stimulate',), noise=0.3, head_seed=9),
                                 fixtures13.mixed(9, rows=2, length=24)),
    }
    worst = {}
    for name, (build, ep) in cases.items():
        t = sealed(tower(torch, **build))
        with torch.no_grad():
            trace = evolution.run(t, ep, decisions='hard')
            logits = evolution.plan_logits(t, trace)
            plan = trace.plan()
            batched = torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0]
        alone, diff, mismatched = [], 0.0, 0
        for r in range(len(ep.x)):
            s = RelationalSession(t)
            s.admit_initial(ep.pages[r], ep.x[r, :1].to(torch.uint8))
            out = []
            for i in range(20):
                ticket, hypothesis, report = s.prepare_relational()
                diff = max(diff, float((hypothesis[0] - batched[r, i]).abs().max()))
                mismatched += int(hypothesis[0].argmax()) != int(batched[r, i].argmax()) \
                    or report['hops'] != int(plan[r, i])
                out.append(hypothesis.clone())
                s.commit(ticket, ep.x[r, i + 1:i + 2].reshape(1, 1))
            alone.append((torch.cat(out), s._s.cells[0].clone(), s.register.value.clone()))
            s.retire()
        worst[name] = diff
        suite.check(diff < 1e-4 and mismatched == 0,
                    f'{name}: serving equals the training arithmetic in hard execution', largest=diff,
                    mismatched=mismatched)
        runtime = RelationalSwarmRuntime(t)
        ids = runtime.create_many([dict(pages=ep.pages[r], prefix=ep.x[r, :1].to(torch.uint8))
                                   for r in range(len(ep.x))])
        outs = [[] for _ in ids]
        for i in range(20):
            if i == 9:                                     # a fork continues as its parent does
                ids.append(runtime.fork(ids[0]))
                outs.append(list(outs[0]))
            requests = [runtime.act(d, 'relational', byte=int(ep.x[r if r < len(ep.x) else 0, i + 1]))
                        for r, d in enumerate(ids)]
            runtime.run(requests)
            for r, q in enumerate(requests):
                outs[r].append(q.result()[1])
        exact = True
        for r, d in enumerate(ids):
            a_logits, cells, register = alone[r if r < len(ep.x) else 0]
            session = runtime.drones[d].session
            exact &= torch.equal(torch.cat(outs[r]), a_logits) and torch.equal(session._s.cells[0], cells) \
                and torch.equal(session.register.value, register)
        suite.check(exact, f'{name}: the swarm (including a fork) equals each drone alone bit for bit')
        runtime.close()
    suite.metric('serving_vs_training_largest_difference', worst)


def specialization(suite, torch):
    """Traced kernels, eager kernels and each row alone agree bit for bit, for every batch size."""
    from elpis_unified.relational import calibration, fixtures13
    from elpis_unified.relational.kernels import RelationalKernels
    from elpis_unified.relational.session import RelationalSession
    cases = {
        'r12 with stimulation': tower(torch, None, extra=('observe.stimulate',), noise=0.3),
        'lookups': tower(torch, ALL, noise=0.3),
        'stimulation and internal transitions': tower(torch, STIMULATING + ('orient.evolve',),
                                                      extra=('observe.stimulate',), noise=0.3, head_seed=9),
    }
    calibrated = tower(torch, ALL, noise=0.3, head_seed=5)
    calibration.calibrate(calibrated)
    cases['calibrated'] = calibrated

    def inputs(t, n, g):
        cfg = t.relational.config
        ext = cfg.extension
        r = lambda *shape: torch.randn(*shape, generator=g)        # noqa: E731
        hs = [r(1, 128) for _ in range(n)]
        orient = hs if ext is None else [(h, r(1, 128 * ext.window),
                                          torch.rand(1, len(ext.spans()), generator=g) > 0.3) for h in hs]
        hop = [(r(1, 128), r(1, 128).tanh(), r(1, 128)) for _ in range(n)]
        holds = ext is not None and {'state.operand', 'state.copy'} & set(ext.relationships)
        act = []
        for _ in range(n):
            item = [r(1, 128), r(1, 64), r(1, 64), r(1, 128), r(1, 2), r(1, 64)]
            act.append(tuple(item + ([r(1, 128), torch.rand(1, 1, generator=g).round(), r(1, 128)] if holds else [])))
        out = {'orient': orient, 'hop': hop, 'act': act}
        if ext is not None and ext.enabled('orient.evolve'):
            out['latent'] = [(r(1, 4, 32, 32) * 0.1, r(1, 3, 128), r(1, 128) * 0.05) for _ in range(n)]
        return out

    def equal(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, tuple):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b if a is None or isinstance(a, bool) else torch.equal(a, b)

    for name, t in cases.items():
        sealed(t)
        eager, traced = RelationalKernels(t), RelationalKernels(t, graph='traced')
        differing = []
        for n in (1, 2, 3, 17, 1):
            for kind, items in inputs(t, n, torch.Generator().manual_seed(100 + n)).items():
                a, b = getattr(eager, kind)(items), getattr(traced, kind)(items)
                alone = [getattr(eager, kind)([x])[0] for x in items]
                if not all(equal(x, y) and equal(x, z) for x, y, z in zip(a, b, alone)):
                    differing.append((kind, n))
        suite.check(not differing, f'{name}: traced kernels equal eager ones, and a batch equals each row alone',
                    differing=differing[:6])
    t = sealed(tower(torch, ALL, noise=0.3, head_seed=11))
    ep = fixtures13.recall_lookup(8, rows=2, length=24)
    runs = []
    for specialized in (False, True):
        s = RelationalSession(t, specialized=specialized)
        s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        out = []
        for i in range(20):
            ticket, logits, _ = s.prepare_relational()
            out.append(logits.clone())
            s.commit(ticket, ep.x[0, i + 1:i + 2].reshape(1, 1))
        runs.append((torch.cat(out), s._s.cells[0].clone(), s.register.value.clone()))
        s.retire()
    suite.check(all(torch.equal(a, b) for a, b in zip(*runs)),
                'a specialized session (traced kernels) equals the eager session bit for bit')


def permutation_and_horizon(suite, torch):
    """Results do not depend on the order or composition of the drones, and specialized, eager and swarm
    execution agree over a long trajectory with internal transitions."""
    from elpis_unified.relational import fixtures13
    from elpis_unified.relational.session import RelationalSession
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    t = sealed(tower(torch, STIMULATING + ('orient.evolve',), extra=('observe.stimulate',), noise=0.3, head_seed=13))
    ep = fixtures13.mixed(21, rows=8, length=48)

    def swarm_run(order, steps):
        runtime = RelationalSwarmRuntime(t)
        ids = runtime.create_many([dict(pages=ep.pages[r], prefix=ep.x[r, :1].to(torch.uint8)) for r in order])
        out = {r: [] for r in order}
        for i in range(steps):
            requests = [runtime.act(d, 'relational', byte=int(ep.x[r, i + 1])) for r, d in zip(order, ids)]
            runtime.run(requests)
            for r, q in zip(order, requests):
                out[r].append(q.result()[1])
        states = {r: runtime.drones[d].session._s.cells[0].clone() for r, d in zip(order, ids)}
        runtime.close()
        return out, states

    base_out, base_states = swarm_run(list(range(8)), 16)
    for label, order in (('a permutation', [5, 2, 7, 0, 3, 6, 1, 4]), ('a subset', [6, 1, 3])):
        out, states = swarm_run(order, 16)
        same = all(torch.equal(torch.cat(out[r]), torch.cat(base_out[r])) and torch.equal(states[r], base_states[r])
                   for r in order)
        suite.check(same, f'{label} of the drones leaves every trajectory bit-identical')
    steps = 512
    xs = torch.randint(48, 123, (1, steps + 1), generator=torch.Generator().manual_seed(5))
    runs = []
    for specialized in (False, True):
        s = RelationalSession(t, specialized=specialized)
        s.admit_initial(ep.pages[0], xs[0, :1].to(torch.uint8))
        out = []
        for i in range(steps):
            ticket, logits, _ = s.prepare_relational()
            out.append(logits.clone())
            if i % 3 == 0:
                s.evolve()
            s.commit(ticket, xs[0, i + 1:i + 2].reshape(1, 1))
        runs.append((torch.cat(out), s._s.cells[0].clone(), s.register.value.clone(),
                     s.relational_counters.get('internal_transitions', 0)))
        s.retire()
    suite.check(all(torch.equal(a, b) if torch.is_tensor(a) else a == b for a, b in zip(*runs))
                and bool(torch.isfinite(runs[0][1]).all()),
                f'{steps} positions with internal transitions: specialized equals eager bit for bit, state finite',
                transitions=runs[0][3])
    suite.metric('long_horizon_positions', steps)


def controls(suite, torch):
    from elpis_unified.relational import fixtures13
    from elpis_unified.relational.session import RelationalSession
    t = sealed(tower(torch, ALL, noise=0.3, random_selection=True))
    ep = fixtures13.operand_lookup(7, rows=1, length=24)
    s = RelationalSession(t)
    s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
    suite.expect_raise(s.prepare_relational, RuntimeError, 'random selection cannot serve')
    s.retire()


def bounded_read(suite, torch):
    from elpis_unified.relational import faculties as ops, fixtures13
    from elpis_unified.relational.session import RelationalSession
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    t = sealed(tower(torch, ('orient.lookup',), candidate_limit=1024))
    ep = fixtures13.operand_lookup(31, rows=1, length=24, distractors=200)
    s = RelationalSession(t)
    s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
    carrier = s.model.resident
    cue = s._cue()
    candidates = carrier.cue_candidates(int(carrier.cue(cue)))
    suite.check(len(candidates) > 64, 'the fixture holds more than 64 pages under one cue', count=len(candidates))
    exact, ties = True, 0
    generator = torch.Generator().manual_seed(4)
    for trial in range(32):
        u = torch.randn(1, 128, generator=generator)
        selected, _ = carrier.read_bounded(t.harp, cue, u, generation=carrier.generation, requested=True,
                                           cursor=24, authority=t.authority, limit=1024)
        q = t.harp.project_query(u)
        scores = ops.page_keys(t, ep.pages)[0] @ q[0]
        best = int(candidates[scores[candidates].argmax()])
        exact &= selected == best
        ties += int((scores[candidates] == scores[candidates].max()).sum()) > 1
    suite.check(exact, f'{len(candidates)} candidates are ranked exactly (brute-force argmax, 32 queries)', ties=ties)
    suite.expect_raise(lambda: carrier.read_bounded(t.harp, cue, torch.randn(1, 128), generation=carrier.generation,
                                                    requested=True, cursor=24, authority=t.authority, limit=64),
                       LookupError, 'the read fails closed above its limit', 'candidate bound')
    suite.expect_raise(lambda: carrier.read(t.harp, cue, torch.randn(1, 128), generation=carrier.generation,
                                            requested=True, cursor=24, authority=t.authority),
                       LookupError, 'the incumbent read still fails closed above 64')
    s.retire()
    # the swarm's segmented carrier ranks the same candidates the same way
    runtime = RelationalSwarmRuntime(t)
    d = runtime.create_many([dict(pages=ep.pages[0], prefix=ep.x[0, :1].to(torch.uint8))])[0]
    session = runtime.drones[d].session
    shared = session.model.resident
    u = torch.randn(1, 128, generator=torch.Generator().manual_seed(8))
    selected, _ = shared.read_bounded(t.harp, session._cue(), u, generation=shared.generation, requested=True,
                                      cursor=24, authority=t.authority, limit=1024)
    q = t.harp.project_query(u)
    scores = ops.page_keys(t, ep.pages)[0] @ q[0]
    positions = shared.candidates(int(shared.cue(session._cue())))
    suite.check(len(positions) == len(candidates) and selected == int(positions[scores[positions].argmax()]),
                'the segmented carrier ranks every candidate exactly', count=len(positions))
    runtime.close()


def bounded_state(suite, torch):
    from elpis_unified.relational import fixtures13
    from elpis_unified.relational.session import RelationalSession
    t = tower(torch, ALL, noise=0.3, head_seed=5)
    with torch.no_grad():                                        # open every publication and retention gate
        for name, p in t.relational.named_parameters():
            if name.endswith(('publish_gate.bias', 'retain_gate.bias')):
                p.fill_(3.0)
    t = sealed(t)
    ep = fixtures13.recall_lookup(8, rows=1, length=161)
    s = RelationalSession(t)
    s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
    shapes, width = set(), t.relational.config.register_width
    for i in range(160):
        ticket, _, _ = s.prepare_relational()
        s.commit(ticket, ep.x[0, i + 1:i + 2].reshape(1, 1))
        r = s.register
        shapes.add((tuple(r.value.shape), r.value.numel() * r.value.element_size(),
                    None if r.operand is None else r.operand.numel() * r.operand.element_size()))
    published, retained = s.register.publications, s.register.retentions
    s.retire()
    sizes = {(value, operand) for _, value, operand in shapes}
    suite.check(published > 16 and retained > 16
                and all(shape == (1, width) for shape, _, _ in shapes)
                and all(value == 4 * width and operand in (None, 16) for value, operand in sizes),
                'the register and the retained operand keep a fixed size through 160 positions of publications and '
                'retentions', publications=published, retentions=retained, sizes=sorted(sizes, key=str))


def main() -> int:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = Suite('q13_extension', 'R13', seed=40001)
    for part in (parity, lookups, causality, training, serving, specialization, permutation_and_horizon,
                 controls, bounded_read, bounded_state):
        part(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
