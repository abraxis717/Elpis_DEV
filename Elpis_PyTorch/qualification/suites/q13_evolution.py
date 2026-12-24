#!/usr/bin/env python3
"""R13F: independent relational state evolution, mechanically. Learned utilization is measured by the studies.

The substrate has non-zero random interfaces, so the relationships do something; nothing here measures
quality. Writes RELATIONAL_EVENT_TOPOLOGY.json, independent_state_evolution.json and
ooda_relationship_qualification.json from the code that is executed.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()

# evidence stimulation is defined for the learned query only, so lookups are qualified in a second configuration
ALL = ('orient.stimulate', 'orient.retain', 'observe.retain', 'state.operand', 'state.copy', 'orient.evolve')
EXTRA = ('observe.stimulate',)
LOOKUPS = ('orient.lookup', 'decide.lookup', 'orient.retain', 'observe.retain', 'state.operand', 'state.copy')

# Boyd's orientation-centered conception against the engineering extensions of bounded asynchronous execution
OODA = {
    'orient.route': ('boyd', 'orientation shapes observation: whether evidence is needed'),
    'orient.query': ('boyd', 'orientation shapes observation: what to look for'),
    'orient.lookup': ('boyd', 'orientation shapes observation: which operand to look for'),
    'orient.guide': ('boyd', 'implicit guidance and control of action by orientation'),
    'observe.evidence': ('boyd', 'observation feeds the hypothesis under test'),
    'observe.stimulate': ('boyd', 'observation informs orientation'),
    'decide.continue': ('boyd', 'the hypothesis asks for a test'),
    'decide.query': ('boyd', 'decision informs observation: hypothesis-driven evidence'),
    'decide.lookup': ('boyd', 'decision informs observation: which operand tests the hypothesis'),
    'decide.correct': ('boyd', 'decision (tested hypothesis) informs action'),
    'orient.stimulate': ('extension', 'orientation writes into its own recurrence (orientation shaping what is '
                                      'retained); an engineering channel'),
    'orient.evolve': ('extension', 'bounded byte-free transition: internal evolution between commitments'),
    'orient.publish': ('extension', 'publication register'), 'observe.publish': ('extension', 'publication register'),
    'state.recall': ('extension', 'publication register'), 'orient.retain': ('extension', 'operand retention'),
    'observe.retain': ('extension', 'operand retention'), 'state.operand': ('extension', 'operand retention'),
    'state.copy': ('extension', 'operand retention'),
    'geometry.condition': ('extension', 'conditioned geometric state'),
    'temporal.condition': ('extension', 'nonblocking temporal publication'),
}
STATES = {
    'context': 'resident HARP pages; revision (context_revision, address_epoch)',
    'orientation': 'ERSA cells and tail; advanced by byte admission or commitment (position) and by at most one '
                   'internal transition per position (no position advance)',
    'hypothesis': 'APRA latent z of the current position; lives for one pass',
    'register': 'published value and retained operand; tagged (context_revision, address_epoch, weight_generation); '
                'cleared by reset',
    'temporal': 'latest TEMP publication; consumed, never awaited',
    'ticket': 'single-use proposal of the next byte (decision_revision)',
}
# what each operation of one position waits for (the serving executor; the swarm batches ready operations)
DEPENDENCIES = {
    'byte_step': ['commit or ingress', 'internal_transition if pending'],
    'orient': ['byte_step'],
    'retrieve_1': ['orient (route and query or lookup)'],
    'refine_1': ['retrieve_1'],
    'retrieve_2': ['refine_1 (continue and second query or lookup)'],
    'refine_2': ['retrieve_2'],
    'recall': ['register as published before this position'],
    'integrate_act': ['orient', 'refine_* if proposed', 'recall', 'latest temporal publication (not awaited)'],
    'publish_retain': ['recall', 'orient', 'refine_1'],
    'internal_transition': ['refine_1 or orient (the stimulation payload); independent of retrieve_2, integrate_act '
                            'and the next byte'],
    'reflection': ['internal_transition (evolved orientation)'],
    'commit': ['integrate_act', 'a valid ticket'],
}


class Channel:
    def __init__(self, signal):
        self.publication = types.SimpleNamespace(sequence=1, signal=signal)

    def publish(self, signal):
        self.publication = types.SimpleNamespace(sequence=self.publication.sequence + 1, signal=signal)

    def latest(self):
        return self.publication


def build(torch, *, relationships=ALL, extra=EXTRA, bias=None, seed=3):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.extension import ExtensionConfig
    base = RelationalConfig()
    t = UnifiedTower(TowerConfig(relational=RelationalConfig(
        dense_hidden=64, relationships=base.relationships + tuple(extra),
        extension=ExtensionConfig(relationships=relationships))))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in t.relational.named_parameters():
            if 'heads' in n:
                p.add_(torch.randn(p.shape, generator=g) * (0.2 if p.dim() == 2 else 0.05))
        for name, value in (bias or {}).items():
            faculty, head = name.split(':')
            heads = t.relational.extension.heads if faculty == 'extension' else t.relational.faculties[faculty].heads
            if head in heads:                       # a configuration may not have this relationship
                heads[head].bias.fill_(value)
    t.seal_inference()
    return t


OPEN = {'orient:orient_route': 2.0, 'decide:decide_continue': 2.0, 'observe:observe_publish_gate': 2.0,
        'orient:orient_publish_gate': 2.0, 'extension:orient_stimulate_gate': 2.0}


def session(torch, tower, ep, row=0, length=8, temporal=None):
    from elpis_unified.relational.session import RelationalSession
    s = RelationalSession(tower, temporal=temporal)
    s.admit_initial(ep.pages[row], ep.x[row, :length].to(torch.uint8))
    return s


def finish(s, ticket=None):
    """Retire a session (a pending proposal is cancelled first)."""
    if ticket is not None and s._pending is ticket:
        s.discard(ticket)
    s.retire()


def snapshot(s):
    return {'cells': s._s.cells[0].clone(), 'tail': s._s.tails[0].clone(), 'position': s.position,
            'commits': s.commits, 'admissions': s.admissions, 'full': s.full_context_admissions,
            'incremental': s.incremental_observations, 'decisions': s.decision_revision,
            'context': s.resident_context_revision, 'reads': s.model.resident.reads,
            'publications': s.register.publications, 'register': s.register.value.clone(),
            'counters': dict(s.relational_counters)}


def independence(suite, torch, results):
    from elpis_unified.relational import evolution, fixtures13
    tower = build(torch, bias=OPEN)
    ep = fixtures13.mixed(5, rows=4, length=32)
    s = session(torch, tower, ep)
    ticket, logits, report = s.prepare_relational()
    pending = s.core.backbone.pending_latent is not None
    suite.check(pending, 'the policy proposes an internal transition before any next byte is known')
    before = snapshot(s)
    payload = s.core.backbone.pending_latent.clone()
    expected = s._clone()
    evolution.latent_step(tower, expected, payload, torch.ones(1))
    out = s.evolve()
    after = snapshot(s)
    changed = not torch.equal(before['cells'], after['cells'])
    suite.check(out['latent_transitions'] == 1 and changed and after['position'] == before['position'],
                'independent latent evolution: the frozen recurrence takes a byte-free transition (the state '
                'changes, the position does not)')
    suite.check(torch.equal(after['cells'], expected.cells[0]) and torch.equal(after['tail'], expected.tails[0]),
                'the transition is exactly the latent-input step of the frozen block on the proposed payload')
    suite.check(torch.equal(before['cells'][..., :3], after['cells'][..., :3]),
                'protected columns are unchanged by the internal transition')
    unchanged = all(before[k] == after[k] for k in ('commits', 'admissions', 'full', 'incremental', 'decisions',
                                                    'context', 'reads'))
    suite.check(unchanged and s._pending is ticket, 'no byte, admission, retrieval or commitment is made; the '
                'ticket is untouched', before={k: before[k] for k in ('commits', 'admissions', 'reads')})
    suite.check(s.evolve()['latent_transitions'] == 0, 'at most one internal transition per position')
    s.commit(ticket, ep.x[0, 8:9].reshape(1, 1))
    suite.expect_raise(lambda: s.commit(ticket, ep.x[0, 8:9].reshape(1, 1)), RuntimeError,
                       'the ticket commits exactly once after internal evolution')
    s.retire()
    # reflection: independent observation, revision and publication without a byte
    s = session(torch, tower, ep)
    ticket, _, _ = s.prepare_relational()
    before = snapshot(s)
    out = s.evolve(reflect=True)
    after = snapshot(s)
    suite.check(out['reflections'] == 1 and out['hops'] >= 1 and after['reads'] > before['reads'],
                'independent observation: a reflection retrieves resident evidence without a byte', report=out)
    suite.check(after['counters'].get('refinements', 0) > before['counters'].get('refinements', 0),
                'independent hypothesis revision: APRA refines again during the reflection')
    suite.check(out['published'] > 0 and after['publications'] > before['publications'],
                'publication of revised internal state into the register', published=out['published'])
    suite.check(after['commits'] == before['commits'] and after['position'] == before['position']
                and after['admissions'] == before['admissions'] and after['full'] == before['full'],
                'the reflection commits nothing, ingests no byte and admits no context')
    again = s.evolve(reflect=True)
    suite.check(again['reflections'] == 0 and again['latent_transitions'] == 0
                and s.model.resident.reads == after['reads'], 'bounded: one reflection per position')
    s.commit(ticket, ep.x[0, 8:9].reshape(1, 1))
    s.retire()
    # the reflection's computation starts from the evolved orientation
    values = {}
    for label in ('evolved', 'unevolved'):
        x = session(torch, tower, ep)
        ticket, _, _ = x.prepare_relational()
        if label == 'evolved':
            x.evolve(reflect=True)
            values['differs'] = not torch.equal(x.evolved[1], x._h)
        else:
            x.evolve()
            x._drive(x.relational_pass())          # the same pass, on the unevolved orientation
        values[label] = x.register.value.clone()
        finish(x, ticket)
    suite.check(values['differs'] and not torch.equal(values['evolved'], values['unevolved']),
                'orientation-conditioned hypothesis construction: the reflection uses the evolved orientation')
    # no hidden next-byte dependency: the state before commit does not depend on the byte committed afterwards
    states = []
    for byte in (ep.x[0, 8:9], (ep.x[0, 8:9] + 1) % 256):
        s = session(torch, tower, ep)
        ticket, _, _ = s.prepare_relational()
        s.evolve(reflect=True)
        states.append((s._s.cells[0].clone(), s.register.value.clone()))
        s.commit(ticket, byte.reshape(1, 1))
        s.retire()
    suite.check(all(torch.equal(x, y) for x, y in zip(*states)),
                'no hidden next-byte dependency in internal evolution')
    results['independence'] = {'transitions': 1, 'reflection': out}


def guidance_and_joins(suite, torch, results):
    from elpis_unified.relational import fixtures13
    closed = build(torch, bias={**OPEN, 'orient:orient_route': -20.0})
    ep = fixtures13.mixed(6, rows=2, length=32)
    s = session(torch, closed, ep)
    before = s.model.resident.reads
    ticket, logits, report = s.prepare_relational()
    suite.check(report['hops'] == 0 and s.model.resident.reads == before and ticket is not None,
                'implicit guidance: action proceeds from orientation without waiting for unrelated retrieval or '
                'refinement', report=report)
    s.commit(ticket, ep.x[0, 8:9].reshape(1, 1))
    s.retire()
    # true dependencies: a second retrieval happens only after the first refinement (its query), and the
    # act request only after both
    tower = build(torch, bias=OPEN)
    s = session(torch, tower, ep)
    order = []
    original = s.kernels
    wrapped = types.SimpleNamespace(**{kind: (lambda data, kind=kind: (order.append(kind),
                                                                        getattr(original, kind)(data))[1])
                                      for kind in ('orient', 'hop', 'act', 'latent')})
    s.kernels = wrapped
    ticket, _, report = s.prepare_relational()
    logits_kind = original.act          # the act request is issued by prepare_relational after the pass
    s.kernels = original
    suite.check(report['hops'] == 2 and order == ['orient', 'hop', 'hop', 'act'],
                'true dependency joins: orientation, then both refinements in order, then the action', order=order)
    finish(s, ticket)
    results['dependency_order'] = order


def revisions(suite, torch, results):
    from elpis_unified.relational import fixtures13
    tower = build(torch, bias=OPEN)
    ep = fixtures13.mixed(7, rows=2, length=32)
    s = session(torch, tower, ep)
    ticket, _, _ = s.prepare_relational()
    suite.check(s.core.backbone.pending_latent is not None, 'a transition is pending')
    s.discard(ticket)
    s.model.resident.context_revision += 1          # the context the payload was built from is superseded
    s.evolve()
    suite.check(s.relational_counters.get('stale_transitions', 0) == 1
                and s.relational_counters.get('internal_transitions', 0) == 0,
                'stale-result rejection: a transition built from a superseded context is dropped')
    s.register.publish(torch.ones(1, 64), s._register_tags())
    s.model.resident.context_revision += 1
    suite.check(bool((s.register.read(s._register_tags()) == 0).all()),
                'a publication built from a superseded context reads as empty')
    s.retire()
    s = session(torch, tower, ep)
    ticket, _, _ = s.prepare_relational()
    s.discard(ticket)
    suite.expect_raise(lambda: s.commit(ticket, ep.x[0, 8:9].reshape(1, 1)), RuntimeError,
                       'a cancelled proposal cannot commit')
    again, _, _ = s.prepare_relational()
    s.evolve()
    ran = s.relational_counters.get('internal_transitions', 0)
    s.discard(again)
    third, _, _ = s.prepare_relational()
    s.evolve()
    suite.check(ran == 1 and s.relational_counters.get('internal_transitions', 0) == 1,
                'cancel and re-propose never evolves a position twice')
    s.discard(third)
    s.reset_active()
    suite.check(s.core.backbone.pending_latent is None and s.register.publications == 0
                and bool((s.register.value == 0).all()), 'reset discards the relational state')
    s.retire()


def temporal(suite, torch, results):
    from elpis_unified.relational import fixtures13
    tower = build(torch, bias=OPEN)
    ep = fixtures13.mixed(8, rows=2, length=32)
    channel = Channel(0.25)
    s = session(torch, tower, ep, temporal=channel)
    ticket, _, _ = s.prepare_relational()
    consumed = s._consumed_publication
    channel.publish(-0.5)                                    # arrives between the proposal and the transition
    out = s.evolve(reflect=True)
    suite.check(out['latent_transitions'] == 1 and s._consumed_publication == consumed,
                'nonblocking temporal publication: internal evolution neither waits for nor consumes it (the '
                'recurrence is conditioned at byte boundaries only)')
    s.commit(ticket, ep.x[0, 8:9].reshape(1, 1))
    ticket, _, _ = s.prepare_relational()
    suite.check(s._consumed_publication == consumed + 1 and s.signal == -0.5,
                'the next byte boundary conditions on the publication; nothing is lost')
    finish(s, ticket)
    s = session(torch, tower, ep, temporal=types.SimpleNamespace(latest=lambda: None))
    ticket, _, _ = s.prepare_relational()
    suite.check(s.evolve()['latent_transitions'] == 1, 'evolution proceeds with no temporal publication at all')
    s.commit(ticket, ep.x[0, 8:9].reshape(1, 1))
    s.retire()


def swarm(suite, torch, results):
    from elpis_unified.relational import fixtures13
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    tower = build(torch, bias=OPEN)
    ep = fixtures13.mixed(9, rows=6, length=40)

    def alone(row, steps):
        s = session(torch, tower, ep, row=row)
        out = []
        for i in range(steps):
            ticket, logits, _ = s.prepare_relational()
            out.append(logits.clone())
            s.commit(ticket, ep.x[row, 8 + i:9 + i].reshape(1, 1))
        state = s._s.cells[0].clone()
        s.retire()
        return out, state

    runtime = RelationalSwarmRuntime(tower)
    log, step = [], [0]
    execute = runtime._execute

    def traced(key, ops):
        log.append((step[0], key[0], len(ops)))
        return execute(key, ops)
    runtime._execute = traced
    original_step = runtime.step
    ready: list = []

    def counted():
        step[0] += 1
        ready.append({k[0] for k, q in runtime._ready.items() if q and k[0].startswith('relational-')})
        return original_step()
    runtime.step = counted
    ids = runtime.create_many([dict(pages=ep.pages[r], prefix=ep.x[r, :8].to(torch.uint8)) for r in range(6)])
    # drones 0..2 commit 8 bytes; drones 3..5 propose once and then evolve with reflections between commits
    thinkers = []
    for r in range(3, 6):
        thinkers.append(runtime.propose(ids[r], 'relational'))
        thinkers.append(runtime.evolve(ids[r], reflect=True))
    for _ in range(2):                             # start them earlier so different phases are in flight
        runtime.step()
    actors = {r: [runtime.act(ids[r], 'relational', byte=int(ep.x[r, 8 + i])) for i in range(8)] for r in range(3)}
    runtime.run([q for requests in actors.values() for q in requests] + thinkers)
    exact = True
    for r in range(3):
        out, state = alone(r, 8)
        exact &= all(torch.equal(a, q.result()[1]) for a, q in zip(out, actors[r])) \
            and torch.equal(runtime.drones[ids[r]].session._s.cells[0], state)
    suite.check(exact, 'no global phase barrier: committing drones are bit-identical to running alone while '
                       'others evolve internally')
    evolved = [q.result() for q in thinkers[1::2]]
    suite.check(all(r['latent_transitions'] == 1 and r['reflections'] == 1 for r in evolved),
                'the evolving drones evolved and reflected concurrently')
    mixed = [kinds for kinds in ready if len(kinds) >= 2]
    suite.check(bool(mixed) and any({'relational-latent', 'relational-hop'} <= k for k in ready),
                'multiple relationships are ready at once, including internal transitions beside refinements',
                steps=len(mixed))
    suite.check(any(k == 'relational-latent' and n > 1 for _, k, n in log),
                'internal transitions batch across drones')
    cancel = runtime.evolve(ids[0])
    suite.check(runtime.cancel(cancel) and runtime.drones[ids[0]].session.relational_counters.get(
        'internal_transitions', 0) == 8, 'an internal request can be cancelled before it runs')
    runtime.retire(ids[0])
    suite.check(ids[0] not in runtime.drones, 'retirement releases the drone with its pending relational state')
    runtime.close()
    results['swarm'] = {'scheduling_steps': step[0], 'steps_with_several_kinds_ready': len(mixed),
                        'kinds': sorted({k for _, k, _ in log}),
                        'most_kinds_ready': max((len(k) for k in ready), default=0)}


def causal_effects(suite, torch, results):
    """Each relationship changes hard execution alone (mechanical; learned use is measured by the studies)."""
    from elpis_unified.relational import evolution, fixtures13
    from elpis_unified.relational.contracts import RELATIONSHIPS
    from elpis_unified.relational.extension import SPECS
    episodes = [fixtures13.FAMILIES[f](5, rows=4) for f in ('mixed', 'recall_lookup', 'temporal', 'geometric')]
    episodes += [fixtures13.operand_lookup(6, rows=4)]
    names = list(RELATIONSHIPS) + list(SPECS)
    effects = dict.fromkeys(names, 0.0)
    for relationships, extra in ((ALL, EXTRA), (LOOKUPS, ())):
        tower = build(torch, relationships=relationships, extra=extra, bias=OPEN)
        with torch.no_grad():
            tower.geometry.code.copy_(torch.randn(tower.geometry.code.shape,
                                                  generator=torch.Generator().manual_seed(1)))
        tower.authority.capture()

        def run(ablate=(), decisions='hard'):
            with torch.no_grad():
                traces = [evolution.run(tower, ep, decisions=decisions, ablate=frozenset(ablate)) for ep in episodes]
                return [evolution.plan_logits(tower, t) for t in traces]
        for gate in (2.0, -2.0):      # the second setting keeps evidence publications from overwriting others
            with torch.no_grad():
                tower.relational.faculties['observe'].heads['observe_publish_gate'].bias.fill_(gate)
            tower.authority.capture()
            base = {d: run(decisions=d) for d in ('hard', 'soft')}
            for name in names:
                for d in ('hard', 'soft'):
                    changed = run((f'relation:{name}',), d)
                    effects[name] = max(effects[name],
                                        float(max((a - b).abs().max() for a, b in zip(base[d], changed))))
    for name, effect in effects.items():
        suite.check(effect > 1e-4, f'{name}: disabling it alone changes the execution', max_logit_change=effect)
    results['effects'] = effects
    suite.check(set(OODA) == set(names), 'every relationship is classified against the OODA conception',
                missing=sorted(set(names) ^ set(OODA)))


def write(suite, torch, results):
    from elpis_unified.relational import accounting
    from elpis_unified.relational.contracts import RELATIONSHIPS
    from elpis_unified.relational.extension import SPECS
    specs = {**RELATIONSHIPS, **SPECS}
    relationships = {}
    for name, r in specs.items():
        origin, meaning = OODA[name]
        relationships[name] = {
            'source_state': r.source, 'destination': r.destination, 'semantics': r.payload, 'purpose': r.purpose,
            'state_ownership': r.ownership, 'required_revisions': 'context_revision, address_epoch and weight '
            'generation of the producing position; a single-use ticket for commitment',
            'validity': r.validity, 'publication': 'register write' if r.destination == 'state' else
            'consumed within the pass' if name != 'orient.evolve' else 'recurrent state (cells, tail)',
            'integration': 'frozen operator input or a message integrated before Decode (capped)',
            'cost': r.cost, 'termination': 'at most max_hops retrievals per pass; at most one internal transition '
            'and one reflection per position', 'differentiable': r.differentiable, 'ooda': origin,
            'ooda_meaning': meaning}
    out = suite.evidence_dir / 'R13'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'RELATIONAL_EVENT_TOPOLOGY.json').write_text(json.dumps({
        'schema': 'elpis-relational-event-topology/1', 'states': STATES, 'operation_dependencies': DEPENDENCIES,
        'relationships': relationships, 'ooda_note': 'OODA here is a set of relationships around orientation, not '
        'a four-stage pipeline: there is no phase barrier and no all-to-all invocation'}, indent=1) + '\n')
    tower = build(torch)
    macs = accounting.executed_macs(tower)
    (out / 'independent_state_evolution.json').write_text(json.dumps({
        'schema': 'elpis-independent-state-evolution/1',
        'ersa_transition': {'classification': 'existing latent-input transition of the frozen ERSA block (no new '
                            'operator): the block is applied to a latent payload instead of an embedded byte; the '
                            'position does not advance', 'not_used': 'no artificial byte ingestion; no HARP admission',
                            'payload': 'the stimulation the policy proposes (observe.stimulate, orient.stimulate), '
                            'capped against the frozen embedding RMS'},
        'bounds': {'transitions_per_position': 1, 'reflections_per_position': 1, 'retrievals_per_pass': 2},
        'learned_policy': 'the transition; reflection rounds are mechanical only (not trained)',
        'mechanical': results, 'macs_per_position': macs,
        'checks': [c for c in suite.checks if c['ok'] is not None]}, indent=1, default=str) + '\n')
    (out / 'ooda_relationship_qualification.json').write_text(json.dumps({
        'schema': 'elpis-ooda-relationship-qualification/1',
        'mechanical': {n: {'qualified': results['effects'][n] > 1e-4, 'ooda': OODA[n][0],
                           'max_logit_change_when_disabled': results['effects'][n]} for n in specs},
        'learned_utilization': 'measured by the R13 studies; see the phase evidence (not by this suite)'},
        indent=1) + '\n')


def main() -> int:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = Suite('q13_evolution', 'R13', seed=40001)
    results: dict = {}
    for part in (independence, guidance_and_joins, revisions, temporal, swarm, causal_effects):
        part(suite, torch, results)
    write(suite, torch, results)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
