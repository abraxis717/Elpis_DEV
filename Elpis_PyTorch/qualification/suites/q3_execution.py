#!/usr/bin/env python3
"""R3: dependency-driven OODA execution over the unified tower.

Instrumented proof that full-context page encoding happens only at admission,
exactly-once commitment, revision/invalidation semantics, dependency-graph
execution with order independence, deterministic replay, agreement with the
training forward path, and the W5C4D4 successor: the conserved W5C4D4-R1
conservation accounting and W5C4D4-R2 execution-fault injectors and independent
auditor, run unmodified against ``TowerSession``. The historical corpus and
HARP weights are not published, so the successor uses fresh weights and a
deterministic synthetic corpus; historical counts are not reproduced.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import ROOT, Suite, run_main  # noqa: E402

import torch  # noqa: E402

SEED = 40001


def corpus(seed, n):
    return bytes(torch.randint(32, 127, (n,), generator=torch.Generator().manual_seed(seed)).tolist())


def pages_of(data):
    return torch.tensor(list(data), dtype=torch.uint8).reshape(-1, 32)


def frozen(config=None, plan=False):
    from elpis_unified.tower import UnifiedTower
    tower = UnifiedTower(config).eval().requires_grad_(False)
    tower.authority.capture()
    if plan:
        tower.install_inference_plan()
    return tower


class EncodeCounter:
    """Counts page rows handed to the two learned page encoders (independent instrumentation)."""

    def __init__(self, tower):
        self.harp_rows = 0
        self.address_rows = 0
        harp_encode = tower.harp.encode_page

        def encode_page(ids, mask):
            self.harp_rows += len(ids)
            return harp_encode(ids, mask)
        tower.harp.encode_page = encode_page
        if tower.evidence is not None:
            address_encode = tower.evidence.addressing.encode_pages

            def encode_pages(archive, table):
                self.address_rows += archive.numel() // 32
                return address_encode(archive, table)
            tower.evidence.addressing.encode_pages = encode_pages

    def rows(self):
        return self.harp_rows, self.address_rows


def scripted_run(config, data, *, reverse=False):
    """A mixed-policy session with a fixed input script; returns every issued logit vector."""
    from elpis_unified.session import TowerSession
    from ooda_dev.scheduler import Job
    tower = frozen(config)
    session = TowerSession(tower)
    session.admit_initial(pages_of(data[:64 * 32]), pages_of(data[:64 * 32])[3, :24])
    policies = ['direct', 'refined', 'adaptive', 'direct'] + (['recurrent'] if tower.evidence is not None else [])
    logits, committed = [], []
    for i in range(12):
        if i == 6:
            session.observe_external(data[-100:])
        policy = policies[i % len(policies)]
        kwargs = {}
        if policy in ('refined', 'adaptive'):
            kwargs['prefix'] = pages_of(data[:64 * 32])[(7 * i) % 64, :24]
        side = (Job('background', (), lambda i=i: i),)
        ticket, out, report = session.hypothesize(policy, side_jobs=side, reverse=reverse, **kwargs)
        logits.append(out)
        committed.append(int(out.argmax()))
        session.commit(ticket, torch.tensor([[committed[-1]]]))
    session.retire()
    return logits, committed


def conserved_runner(filename):
    """Import a conserved UCB W5C4D4 runner; its asset paths are stubbed because the
    successor replaces the corpus and model builders (the files are not modified)."""
    stub = types.ModuleType('roots')
    for name, rel in (('ooda_src', 'OODA/src'), ('ooda_dev_src', 'OODA/Hermes/src'), ('tower_src', 'Tower/src'),
                      ('ooda_root', 'OODA'), ('prefix8', 'unpublished/prefix8.pt'),
                      ('scifact', 'unpublished/scifact.zip')):
        setattr(stub, name, lambda rel=rel: ROOT / rel)
    saved, sys.modules['roots'] = sys.modules.get('roots'), stub
    path_before = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location(filename[:-3].lower(), ROOT / 'UCB' / 'tests' / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = path_before
        if saved is None:
            sys.modules.pop('roots')
        else:
            sys.modules['roots'] = saved
    return module


def plain_ooda_copy(tower):
    from elpis_ooda.runtime import Core
    from ooda_dev.harp import Observe
    from ooda_dev.model import OODAModel
    core, harp = Core(), Observe()
    core.load_state_dict(tower.core.state_dict())
    harp.load_state_dict(tower.harp.state_dict())
    model = OODAModel(core, harp).eval().requires_grad_(False)
    model.authority.capture()
    model.install_inference_plan()
    return model


def main() -> int:
    suite = Suite('q3_execution', 'R3', seed=SEED)
    torch.manual_seed(SEED)
    from elpis_unified.config import TowerConfig
    from elpis_unified.session import TowerSession
    from ooda_dev.scheduler import Job, SchedulerError
    from ooda_dev.session import OODASession

    data = corpus(11, 96 * 32)
    pages = pages_of(data[:64 * 32])
    prefix = pages[5, :24].clone()
    external = corpus(12, 300)

    # -------------------------------------------------- resident context and full-encoding accounting
    tower = frozen(TowerConfig.full())
    counter = EncodeCounter(tower)
    session = TowerSession(tower)
    session.admit_initial(pages, prefix)
    suite.check(counter.rows() == (64, 64), 'initial admission encodes every page once per page encoder',
                rows=counter.rows())
    resident = session.model.resident
    snapshot = (resident.pages, resident.pages.clone(), resident.context_revision, resident.publications)
    reads = resident.reads
    for _ in range(16):
        session.step('direct')
    suite.check(resident.reads == reads, 'direct actions never query resident memory')
    for i in range(16):
        session.step(('refined', 'adaptive', 'recurrent', 'direct')[i % 4],
                     **({'prefix': pages[i, :24]} if i % 4 < 2 else {}))
    suite.check(counter.rows() == (64, 64), 'no page is re-encoded during 32 predictions of any policy',
                rows=counter.rows())
    suite.check(resident.pages is snapshot[0] and torch.equal(resident.pages, snapshot[1])
                and resident.context_revision == snapshot[2] and resident.publications == snapshot[3] == 1,
                'resident context is preserved across repeated predictions')
    suite.check(resident.reads > reads and session.revisions()['evidence_bank_retrievals'] > 0,
                'refined and recurrent actions retrieve from the resident context')
    added = session.observe_external(external)
    suite.check(added == len(external) // 32 and counter.rows() == (64 + added, 64 + added),
                'incremental observation encodes only the new pages (both encoders, at the boundary)',
                added=added, rows=counter.rows())
    session.step('recurrent')
    suite.check(counter.rows() == (64 + added, 64 + added), 'the following action encodes no further pages',
                rows=counter.rows())
    before = counter.rows()
    session.evict_oldest(16)
    session.step('recurrent')
    suite.check(counter.rows() == before and resident.address_epoch == 1,
                'eviction reuses the retained page encodings', rows=counter.rows())
    report = session.revisions()
    suite.check(report['full_context_admissions'] == 1 and report['incremental_observations'] == 1
                and report['commits'] == 34 and report['carrier_publications'] == 1,
                'admission, observation and commitment counters', report=report)
    suite.metric('session_counters_full_config', report)
    session.retire()
    suite.expect_raise(lambda: session.prepare(), RuntimeError, 'retired session rejects preparation',
                       match='retired')

    # -------------------------------------------------- exactly-once commitment
    tower = frozen()
    session = TowerSession(tower)
    session.admit_initial(pages, prefix)
    other = TowerSession(frozen())
    other.admit_initial(pages, prefix)
    ticket, logits = session.prepare()
    suite.expect_raise(lambda: session.prepare(), RuntimeError, 'second preparation while pending rejected')
    foreign, _ = other.prepare()
    one = torch.tensor([[65]])
    suite.expect_raise(lambda: session.commit(foreign, one), RuntimeError, 'foreign ticket rejected', match='stale')
    suite.expect_raise(lambda: session.commit(object(), one), RuntimeError, 'raw object is not a ticket')
    session.commit(ticket, one)
    suite.expect_raise(lambda: session.commit(ticket, one), RuntimeError, 'repeated commit rejected',
                       match='already used')
    suite.expect_raise(lambda: session.discard(ticket), RuntimeError, 'discard after commit rejected')
    ticket, _ = session.prepare()
    session.discard(ticket)
    suite.expect_raise(lambda: session.commit(ticket, one), RuntimeError, 'discarded ticket cannot commit')
    ticket2, _ = session.prepare()
    suite.expect_raise(lambda: session.commit(ticket, one), RuntimeError, 'superseded ticket cannot commit')
    suite.expect_raise(lambda: session.reset_active(), RuntimeError, 'reset refused while an action is pending')
    session.commit(ticket2, one)
    suite.check(session.commits == 2 and session.rejections == 8 and session.position == 26,
                'exactly two commitments; every stale or repeated operation counted',
                commits=session.commits, rejections=session.rejections)
    other.discard(foreign)

    # -------------------------------------------------- revision and invalidation semantics
    session.observe(pages[9, :24])
    ticket, _ = session.prepare_refined()
    session.ingest_resident(external)
    suite.expect_raise(lambda: session.commit(ticket, one), RuntimeError,
                       'evidence-bound ticket rejected after the resident context changed', match='context')
    session.discard(ticket)
    suite.check(session._pending is None, 'a stale evidence-bound ticket can be discarded')
    direct, _ = session.prepare()
    session.ingest_resident(external)
    session.commit(direct, one)
    suite.check(session.commits == 3, 'a direct ticket is independent of resident appends and commits')
    session.observe(pages[9, :24])
    session.ingest_resident(external)
    suite.expect_raise(lambda: session.prepare_refined(), RuntimeError, 'stale evidence rejected', match='stale')
    session.observe(pages[9, :24])
    session.evict_oldest(2)
    suite.expect_raise(lambda: session.prepare_refined(), RuntimeError, 'evidence from an old address epoch rejected',
                       match='stale')
    protected = session._s.cells[0][..., :3].clone()
    session.reset_active()
    suite.check(torch.equal(session._s.cells[0][..., :3], protected)
                and not session._s.cells[0][..., 3:].any(), 'reset zeroes active state and keeps protected storage')
    suite.expect_raise(lambda: session.prepare(), RuntimeError, 'no action before new admission after reset')
    session.observe_external(b'a new request after the reset boundary', resident=False)
    pending, _ = session.prepare()
    tower.load_weights(tower.state_dict())          # controlled weight transition: new generation
    suite.expect_raise(lambda: session.commit(pending, one), RuntimeError,
                       'ticket rejected after a weight-generation change', match='weight generation')
    session.discard(pending)
    suite.expect_raise(lambda: session.observe(pages[9, :24]), RuntimeError,
                       'resident reads rejected after a weight-generation change', match='generation')
    suite.expect_raise(lambda: session.ingest_resident(external), RuntimeError,
                       'resident appends rejected after a weight-generation change')
    session.retire()

    stuck = OODASession(plain_ooda_copy(frozen()))
    stuck.admit_initial(pages, prefix)
    stuck.observe(pages[9, :24])
    old, _ = stuck.prepare_refined()
    stuck.model.resident.append(stuck.model.harp, pages[:1])
    blocked = []
    for op in (lambda: stuck.commit(old, one), lambda: stuck.discard(old)):
        try:
            op()
            blocked.append(False)
        except RuntimeError:
            blocked.append(True)
    suite.metric('predecessor_stale_ticket_rejects_commit_and_discard', all(blocked))
    suite.note('predecessor OODASession rejects commit and discard of a stale evidence-bound ticket, '
               'leaving the session blocked; TowerSession permits discard (never publishes)')

    # -------------------------------------------------- dependency-driven execution
    session = TowerSession(frozen(TowerConfig.full()))
    session.admit_initial(pages, prefix)
    graphs = {}
    for policy in ('direct', 'refined', 'adaptive', 'recurrent'):
        kwargs = {'prefix': pages[3, :24]} if policy in ('refined', 'adaptive') else {}
        ticket, _, report = session.hypothesize(policy, **kwargs)
        graphs[policy] = report['jobs']
        session.discard(ticket)
    suite.metric('dependency_traces', graphs)
    suite.check(graphs['direct'] == ['orientation', 'decide'] and graphs['recurrent'] == ['orientation', 'decide']
                and graphs['refined'] == ['orientation', 'resident', 'decide'],
                'each policy schedules only the products it consumes (no global OODA barrier)')
    published = []
    ticket, first, report = session.hypothesize(
        'direct', side_jobs=(Job('background', (), lambda: 'done'),),
        on_publish=lambda name, value, remaining: published.append((name, remaining)))
    session.discard(ticket)
    suite.check(published[1] == ('decide', 1) and report['side']['background'] == 'done',
                'the decision publishes while independent work is still pending', published=published)
    ticket, second, report = session.hypothesize('direct', side_jobs=(Job('background', (), lambda: 'done'),),
                                                 reverse=True)
    session.discard(ticket)
    suite.check(report['jobs'][0] == 'background' and torch.equal(first, second),
                'reversing the order of independent jobs does not change the decision')
    for reverse in (False, True):
        suite.expect_raise(
            lambda reverse=reverse: session.hypothesize(
                'refined', prefix=pages[3, :24], reverse=reverse,
                side_jobs=(Job('mutate', (), lambda: session.ingest_resident(external)),)),
            SchedulerError, f'a job that changes a decision input invalidates the graph (reverse={reverse})')
        suite.check(session._pending is None, f'no ticket is left pending after invalidation (reverse={reverse})')
    session.step('direct')
    suite.check(True, 'the session continues after an invalidated graph')
    session.retire()

    # -------------------------------------------------- deterministic replay
    for label, config in (('default', TowerConfig()), ('full', TowerConfig.full())):
        a_logits, a_bytes = scripted_run(config, data)
        b_logits, b_bytes = scripted_run(config, data)
        c_logits, c_bytes = scripted_run(config, data, reverse=True)
        suite.check(a_bytes == b_bytes and all(torch.equal(p, q) for p, q in zip(a_logits, b_logits)),
                    f'{label}: replay of a scripted mixed-policy session is bit-exact')
        suite.check(a_bytes == c_bytes and all(torch.equal(p, q) for p, q in zip(a_logits, c_logits)),
                    f'{label}: scheduling order does not change any logit or committed byte')

    # -------------------------------------------------- agreement with the training path
    for label, config in (('default', TowerConfig()), ('full', TowerConfig.full())):
        tower = frozen(config)
        session = TowerSession(tower)
        session.admit_initial(pages, prefix)
        session.observe_external(external[:90], resident=False)
        stream = list(prefix.tolist()) + list(external[:90])
        worst = 0.0
        for _ in range(8):
            ticket, logits = session.prepare()
            with torch.no_grad():
                full = tower(torch.tensor([stream]))[0][:, -1]
            worst = max(worst, float((full - logits).abs().max()))
            byte = int(logits.argmax())
            session.commit(ticket, torch.tensor([[byte]]))
            stream.append(byte)
        suite.metric(f'{label}_session_vs_forward_max_abs', worst)
        suite.check(worst <= 1e-4, f'{label}: session logits match the training forward path', error=worst)
        session.retire()

    # -------------------------------------------------- traced specialization
    canonical_tower, traced_tower = frozen(plan=True), frozen(plan=True)
    canonical = TowerSession(canonical_tower)
    traced = TowerSession(traced_tower, specialized=True)
    for s in (canonical, traced):
        s.admit_initial(pages, prefix)
    worst = 0.0
    same = True
    for _ in range(24):
        a_ticket, a = canonical.prepare()
        b_ticket, b = traced.prepare()
        worst = max(worst, float((a - b).abs().max()))
        same = same and int(a.argmax()) == int(b.argmax())
        byte = torch.tensor([[int(a.argmax())]])
        canonical.commit(a_ticket, byte)
        traced.commit(b_ticket, byte)
    uses = traced_tower.plan.uses
    suite.metric('specialized_vs_canonical_max_abs', worst)
    suite.check(same and worst <= 1e-4 and uses >= 48, 'traced specialization matches canonical decisions',
                error=worst, plan_uses=uses)

    # -------------------------------------------------- W5C4D4 successor
    raw, held = corpus(21, 8192), corpus(22, 512)

    def build_model():
        return frozen(TowerConfig(seed=20261220), plan=True)

    def build_plain():
        return plain_ooda_copy(frozen(TowerConfig(seed=20261220)))

    r1 = conserved_runner('W5C4D4_R1.py')
    r1.load_corpus = lambda: (raw, held)
    r1.OODASession, r1.build_model = TowerSession, build_model
    clean = r1.run_arm('clean', None)
    faults = ['missing_decision', 'duplicated_decision', 'miscounted_comparison',
              'bypassed_required_decision', 'unaccounted_optimized_dispatch', 'miscommitted_action']
    arms = [r1.run_arm(f'fault::{f}', f) for f in faults]
    suite.check(clean['passed'] and not clean['violations'], 'W5C4D4-R1 successor: clean dispatch conserves accounting',
                counts=clean['counts'])
    suite.check(all(a['violations'] for a in arms), 'W5C4D4-R1 successor: all six accounting faults detected')
    r1.OODASession, r1.build_model = OODASession, build_plain
    predecessor = r1.run_arm('clean', None)
    suite.check(predecessor['counts'] == clean['counts'],
                'W5C4D4-R1 accounting of TowerSession equals that of the conserved session',
                successor=clean['counts'], predecessor=predecessor['counts'])
    suite.metric('w5c4d4_r1_clean_counts', clean['counts'])

    r2 = conserved_runner('W5C4D4_R2.py')
    r2.load_corpus = lambda: (raw, held)
    r2.OODASession, r2.build_model = TowerSession, build_model
    results = {f: r2.run_candidate(f) for f in (None, 'missing_decision', 'duplicated_decision', 'wrong_comparison',
                                                'optimized_dispatch_bypass', 'invalid_commitment')}
    suite.check(not results[None]['anomalies'], 'W5C4D4-R2 successor: independent auditor passes the clean dispatch',
                anomalies=results[None]['anomalies'])
    detected = {f: bool(r['anomalies']) for f, r in results.items() if f}
    suite.check(all(detected.values()), 'W5C4D4-R2 successor: all five execution faults detected', detected=detected)
    transfer = r2.d4_live_transfer(build_model(), raw, held)
    suite.check(transfer['transferred'] == transfer['attempted'] == 128 and not transfer['errors'],
                'W5C4D4-R2 successor: held-out commitments complete (mechanical, not utility)')
    suite.metric('w5c4d4_r2_fault_anomalies', {f or 'clean': r['anomalies'][:3] for f, r in results.items()})
    suite.block('w5c4d4_historical_inputs', 'scifact corpus and prefix8 HARP weights are not published; successor '
                'uses fresh weights and a synthetic corpus, so historical counts are not reproduced')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
