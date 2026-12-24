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
    for name in ('retention', 'internal'):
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


def main() -> int:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = Suite('q13_extension', 'R13', seed=40001)
    for part in (parity, lookups, causality, training, serving, controls, bounded_read):
        part(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
