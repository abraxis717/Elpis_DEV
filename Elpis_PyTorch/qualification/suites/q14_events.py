#!/usr/bin/env python3
"""R14H event semantics and R14E refined-hypothesis feedback, measured on real sessions.

Internal work is separated into what it advances: external byte position, internal event sequence, explicit
memory revision, convolution history, orientation revision, context revision. Three forms of byte-free
evolution are exercised: A the R13 latent transition (the frozen recurrence on a payload), B direct explicit
memory operations, C a direct read followed by a separately authorized orientation revision. APRA feedback is
a proposal (orientation revision or memory operation) that the runtime validates; APRA never writes state.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()


def memory_tower(torch, seed=40001, silent: bool = False):
    """A memory tower whose controller operates at random (``silent``: every operation gate closed).""" 
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.memory import MemoryConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64, memory=MemoryConfig())))
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        head = tower.relational.memory.head
        head.weight.copy_(torch.zeros(head.weight.shape) if silent
                          else torch.randn(head.weight.shape, generator=g) * 0.6)
        head.bias.fill_(-4.0 if silent else 0.0)
    tower.seal_inference()
    return tower


def latent_tower(torch, seed=40001):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.extension import ExtensionConfig
    base = RelationalConfig()
    config = RelationalConfig(dense_hidden=64, relationships=base.relationships + ('observe.stimulate',),
                              extension=ExtensionConfig(relationships=('orient.stimulate', 'orient.evolve')))
    tower = UnifiedTower(TowerConfig(seed=seed, relational=config))
    g = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for name, p in tower.relational.named_parameters():
            if 'heads' in name:
                p.add_(torch.randn(p.shape, generator=g) * (0.3 if p.dim() == 2 else 0.1))
    tower.seal_inference()
    return tower


def counters(torch, session, blocks: list) -> dict:
    state = session._s
    return {'external_position': state.position, 'commits': session.commits,
            'internal_sequence': getattr(session, 'memory_sequence', 0),
            'memory_revision': getattr(session, 'memory_revision', 0),
            'orientation_revision': session.orientation_revision,
            'context_revision': session.resident_context_revision, 'address_epoch': session.model.resident.address_epoch,
            'weight_generation': session.model.authority.generation, 'recent_bytes': bytes(session.recent).hex(),
            'tails': [t.clone() for t in state.tails], 'cells': state.cells[0].clone(), 'block_runs': len(blocks)}


def changes(torch, before: dict, after: dict) -> dict:
    cells = (before['cells'] != after['cells']).any(2).any(1)[0] if before['cells'].shape == after['cells'].shape else None
    out = {k: after[k] - before[k] for k in ('external_position', 'commits', 'internal_sequence', 'memory_revision',
                                              'orientation_revision', 'context_revision', 'block_runs')}
    out['conv_history_changed'] = not all(torch.equal(a, b) for a, b in zip(before['tails'], after['tails']))
    out['recent_bytes_changed'] = before['recent_bytes'] != after['recent_bytes']
    out['columns_changed'] = [] if cells is None else torch.nonzero(cells)[:, 0].tolist()
    return out


def events(suite, torch):
    from elpis_unified.relational import fixtures14 as f14
    from elpis_unified.relational.memory import MemoryOp
    from elpis_unified.relational.memory_session import MemorySession, OrientationProposal
    from elpis_unified.relational.session import RelationalSession
    ep = f14.heldout('memory_mixed', 40001)[0]
    table = {}

    # A: the R13 latent transition
    tower = latent_tower(torch)
    session = RelationalSession(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :12])
    blocks: list = []
    hook = tower.core.backbone.blocks[0].norm.register_forward_hook(lambda *_: blocks.append(1))
    ran = 0
    for i in range(12, 40):
        ticket, _, _ = session.prepare_relational()
        session.discard(ticket)
        if session.core.backbone.pending_latent is not None:
            before = counters(torch, session, blocks)
            report = session.evolve()
            ran = report['latent_transitions']
            table['A_latent_transition'] = changes(torch, before, counters(torch, session, blocks))
            break
        session.observe_external(bytes([int(ep.x[0, i])]), resident=False)
    hook.remove()
    a = table.get('A_latent_transition', {})
    suite.check(ran == 1 and a['external_position'] == 0 and a['commits'] == 0 and not a['recent_bytes_changed'],
                'A: a latent transition advances no external position and commits no byte', report=a)
    suite.check(a.get('conv_history_changed') and a.get('block_runs') == 1,
                'A: a latent transition runs the frozen block once and advances the convolution history', report=a)

    # B: direct explicit memory operations
    tower = memory_tower(torch)
    session = MemorySession(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :12])
    config = tower.relational.config.memory
    key = torch.zeros(4, config.width())
    key[:, 7] = 1.0
    value = torch.full((4, 32), 0.5)
    blocks = []
    hook = tower.core.backbone.blocks[0].norm.register_forward_hook(lambda *_: blocks.append(1))

    def op(kind, **fields):
        return MemoryOp(kind, session.memory_revisions(), session.memory_sequence + 1, **fields)

    for label, operation in (('B_write', lambda: op('overwrite', key=key, value=value, coefficient=torch.ones(4))),
                             ('B_read', lambda: op('read', key=key)),
                             ('B_retain_half', lambda: op('retain', coefficient=torch.full((4,), 0.5))),
                             ('B_erase', lambda: op('erase', key=key, coefficient=torch.ones(4))),
                             ('B_noop', lambda: op('noop'))):
        before = counters(torch, session, blocks)
        accepted, _ = session.apply_memory(operation())
        table[label] = {'accepted': accepted, **changes(torch, before, counters(torch, session, blocks))}
    explicit = list(range(config.start(), 32))
    writes = [table[k] for k in ('B_write', 'B_retain_half', 'B_erase')]
    suite.check(all(w['accepted'] and w['block_runs'] == 0 and w['external_position'] == 0
                    and not w['conv_history_changed'] and not w['recent_bytes_changed'] for w in writes),
                'B: direct memory operations run no frozen block and change no position, history or recent bytes',
                table={k: table[k] for k in ('B_write', 'B_retain_half', 'B_erase')})
    suite.check(all(set(w['columns_changed']) <= set(explicit) for w in writes),
                'B: direct operations change explicit columns only')
    suite.check(table['B_read']['columns_changed'] == [] and table['B_read']['memory_revision'] == 0
                and table['B_noop']['columns_changed'] == [] and table['B_noop']['memory_revision'] == 0,
                'B: reads and no-ops change nothing')

    # C: a read, then a separately authorized orientation revision
    session.apply_memory(op('overwrite', key=key, value=value, coefficient=torch.ones(4)))
    before = counters(torch, session, blocks)
    accepted, read = session.apply_memory(op('read', key=key))
    estimate = read.reshape(1, -1) / config.value_gain
    stale = OrientationProposal('decide', session.memory_revisions(), session.memory_sequence + 1, estimate)
    h_before = session._h.clone()
    applied, _ = session.apply_orientation(stale)
    table['C_read_then_revision'] = {'accepted': accepted and applied,
                                     **changes(torch, before, counters(torch, session, blocks))}
    c = table['C_read_then_revision']
    moved = float((session._h - h_before).pow(2).mean().sqrt() / h_before.pow(2).mean().sqrt())
    suite.check(c['accepted'] and c['orientation_revision'] == 1 and c['external_position'] == 0 and c['commits'] == 0
                and c['block_runs'] == 0 and c['columns_changed'] == [] and not c['recent_bytes_changed'],
                'C: publishing a revised orientation is not byte commitment', report=c)
    suite.check(0 < moved <= 0.125 + 1e-5, 'the revision is bounded (at most 0.125 of the orientation RMS)', moved=moved)
    table['revision_relative_size'] = moved

    # exactly once, staleness, cancellation
    again, reason = session.apply_orientation(stale)
    suite.check(not again and ('duplicate' in reason or 'stale' in reason), 'a revision proposal applies exactly once',
                reason=reason)
    far = lambda: dataclasses.replace(op('overwrite', key=key, value=value, coefficient=torch.ones(4)),  # noqa: E731
                                      sequence=session.memory_sequence + 1000)     # only staleness can refuse it
    built = far()
    session.observe_external(bytes([int(ep.x[0, 13])]), resident=False)
    ok, reason = session.apply_memory(built)
    suite.check(not ok and 'stale' in reason, 'a proposal built before a byte boundary is stale after it',
                reason=reason)
    built = far()
    session.ingest_resident(bytes(32))
    ok, reason = session.apply_memory(built)
    suite.check(not ok and 'stale' in reason, 'a proposal built before the resident context changed is stale',
                reason=reason)
    before = counters(torch, session, blocks)
    op('overwrite', key=key, value=value, coefficient=torch.ones(4))          # built and never applied
    suite.check(changes(torch, before, counters(torch, session, blocks))['columns_changed'] == [],
                'an unapplied (cancelled) proposal has no effect')
    ticket, _, _ = session.prepare_relational()
    refused = []
    for attempt in (lambda: session.apply_memory(op('noop')),
                    lambda: session.apply_orientation(OrientationProposal(
                        'decide', session.memory_revisions(), session.memory_sequence + 1, estimate))):
        try:
            attempt()
            refused.append(False)
        except RuntimeError:
            refused.append(True)
    suite.check(all(refused), 'no internal operation while an action is pending')
    session.discard(ticket)

    # interleaving with a silent controller: an internal write, then observation, a hypothesis revision and a
    # byte commitment; the written value is still there bit for bit and only the two bytes advanced the position
    quiet = memory_tower(torch, silent=True)
    session = MemorySession(quiet)
    session.admit_initial(ep.pages[0], ep.x[0, :12])
    position, commits = session.position, session.commits
    session.apply_memory(op('overwrite', key=key, value=value, coefficient=torch.ones(4)))
    session.observe_external(bytes([int(ep.x[0, 12])]), resident=False)
    revised, _ = session.apply_orientation(OrientationProposal(
        'decide', session.memory_revisions(), session.memory_sequence + 1, 0.05 * session._h))
    ticket, _, _ = session.prepare_relational()
    session.commit(ticket, torch.tensor([[int(ep.x[0, 13])]]))
    accepted, later = session.apply_memory(op('read', key=key))
    ran = session.memory_counters['overwrite'] + session.memory_counters['erase']
    table['internal_write_observe_revise_commit'] = {
        'value_preserved': bool(torch.equal(later, value)), 'revision_applied': revised,
        'positions_advanced': session.position - position, 'commits': session.commits - commits,
        'controller_mutations': ran - 1}
    suite.check(accepted and revised and torch.equal(later, value) and session.position - position == 2
                and session.commits - commits == 1 and ran == 1,
                'interleaved internal write, observation, revision and commitment keep the written value',
                table=table['internal_write_observe_revise_commit'])
    hook.remove()
    suite.metric('internal_event_semantics', table)


def feedback(suite, torch):
    """R14E: APRA proposes; the runtime validates and applies."""
    from elpis_unified.relational import faculties as ops
    from elpis_unified.relational import fixtures14 as f14
    from elpis_unified.relational.memory import MemoryOp
    from elpis_unified.relational.memory_session import MemorySession, OrientationProposal
    ep = f14.heldout('memory_mixed', 40001)[0]
    tower = memory_tower(torch)
    session = MemorySession(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :12])
    h = session._h
    codes = ops.byte_codes(tower)
    page_value = int(ep.pages[0, 0, 24])
    evidence = codes[page_value][None]
    with torch.no_grad():
        z, d = ops.refine(tower, h, ops.capped(evidence, h, 1.0))     # APRA's own refinement of the evidence
    state_before = session._s.cells[0].clone()
    proposal = OrientationProposal('decide', session.memory_revisions(), session.memory_sequence + 1, d)
    accepted, _ = session.apply_orientation(proposal)
    suite.check(accepted and torch.equal(session._s.cells[0], state_before),
                'APRA revises the orientation through a validated proposal; recurrent state is untouched')
    config = tower.relational.config.memory
    key = torch.zeros(4, config.width())
    key[:, 9] = 1.0
    value = (config.value_gain * tower.core.backbone.embed.weight[page_value]).reshape(4, 32)
    proposed = MemoryOp('overwrite', session.memory_revisions(), session.memory_sequence + 1, key, value,
                        torch.ones(4))
    contradiction = dataclasses.replace(proposed, value=value * -1, sequence=session.memory_sequence + 2)
    first, _ = session.apply_memory(proposed)
    second, reason = session.apply_memory(contradiction)
    suite.check(first and not second and 'stale' in reason,
                'of two contradictory proposals built from the same revision only the first applies', reason=reason)
    suite.check(session.apply_orientation(dataclasses.replace(proposal, source='act',
                                                              sequence=session.memory_sequence + 1,
                                                              revisions=session.memory_revisions()))[0] is False,
                'only the proposing faculties may revise the orientation')
    bad = OrientationProposal('decide', session.memory_revisions(), session.memory_sequence + 1,
                              d * float('nan'))
    suite.check(session.apply_orientation(bad)[0] is False, 'a non-finite revision is refused')
    suite.metric('feedback', {'orientation_revisions': int(session.memory_counters['orientation_revisions']),
                              'rejected': int(session.memory_counters['rejected'])})


def horizon(suite, torch):
    """A long context: explicit content, protected columns, and where the context is encoded."""
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational import fixtures14 as f14
    from elpis_unified.relational.memory import MemoryConfig, MemoryOp
    from elpis_unified.relational.memory_session import MemorySession
    ep = f14.heldout('memory_mixed', 40001)[0]
    tower = UnifiedTower(TowerConfig(seed=40001, relational=RelationalConfig(dense_hidden=64, memory=MemoryConfig())))
    tower.seal_inference()                                    # untrained: the controller performs no operation
    session = MemorySession(tower)
    encodes: list = []
    published, appended = tower.publish_resident, getattr(session, 'ingest_resident')
    tower.publish_resident = lambda *a, **k: (encodes.append('publish'), published(*a, **k))[1]
    session.ingest_resident = lambda *a, **k: (encodes.append('append'), appended(*a, **k))[1]
    session.admit_initial(ep.pages[0], ep.x[0, :12])
    config = tower.relational.config.memory
    key = torch.zeros(4, config.width())
    key[:, 7] = 1.0
    value = (config.value_gain * tower.core.backbone.embed.weight[ord('q')]).reshape(4, 32)
    written, _ = session.apply_memory(MemoryOp('overwrite', session.memory_revisions(), session.memory_sequence + 1,
                                               key, value, torch.ones(4)))
    data = bytes(int(v) for v in ep.x.reshape(-1).tolist())
    stream = (data * (4096 // len(data) + 1))[:4096]
    for byte in stream:
        session.observe_external(bytes([byte]), resident=False)
    _, later = session.apply_memory(MemoryOp('read', session.memory_revisions(), session.memory_sequence + 1, key))
    cells = session._s.cells[0]
    suite.check(written and torch.equal(later, value) and bool(torch.isfinite(cells).all())
                and bool((cells[..., :3] == 0).all()),
                'long horizon: after 4096 byte steps an explicit association reads back exactly, the state is finite '
                'and the protected columns are untouched', steps=len(stream), position=session._s.position)
    suite.check(encodes == ['publish'] and session.full_context_admissions == 1,
                'the context is encoded once at initial admission; byte steps and internal operations encode none',
                encodes=encodes, full_context_admissions=session.full_context_admissions)
    suite.metric('long_horizon', {'byte_steps': len(stream), 'full_context_admissions': session.full_context_admissions,
                                  'context_encodes_after_admission': len(encodes) - 1})


def main() -> int:
    import torch
    torch.set_num_threads(1)
    suite = Suite('q14_events', 'R14', seed=40001)
    events(suite, torch)
    feedback(suite, torch)
    horizon(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
