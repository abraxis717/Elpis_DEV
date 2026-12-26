"""One action as a dependency-driven sequence of typed events: the live form of ``core``.

A generator: it yields ``(kernel, payload)`` requests (a single session answers them one at a time, a swarm
batches them) and performs, for its own session only, legality, budgets, the resident read, the staged
publications and the orientation revision. It never chooses an answer or a route: every choice is the argmax
of a trained head over the technically legal operations.
"""
from __future__ import annotations

import dataclasses

import torch

from . import core
from .adapters import FACTS, INTEGRATE, NEXT, SOURCES
from .events import Budget, Revisions

DIRECT, LOCAL, RECALL, RECALLED, IDLE = range(5)
FINISH, CONTINUE, REFINE, REVISE, UNRESOLVED = range(5)
RESOLVED, UNRESOLVED_OP, EXHAUSTED, INVALID = range(4)


@dataclasses.dataclass
class Staged:
    """One action's result before commitment: nothing here is visible to the next byte until it commits."""
    logits: torch.Tensor | None
    finite: bool
    reads: int
    report: dict
    publications: list                 # [(value [1, w], tags)] applied at commit
    h_before: torch.Tensor             # restored on discard


def _argmax(logits: torch.Tensor, legal: list) -> int:
    best, at = None, None
    for i, (v, ok) in enumerate(zip(logits[0].tolist(), legal)):
        if ok and (best is None or v > best):
            best, at = v, i
    return DIRECT if at is None else at


def _facts(h: torch.Tensor, **values) -> torch.Tensor:
    return core.facts(1, h, **values)


def control_pass(s, *, deliberate: bool = False):
    tower = s.model
    ctl = tower.relational.control.config
    h = s._h
    s._consume_publication_signal()
    message, gate, direction = s._read_inputs()
    state = s.read_state
    current = state is not None and state.position == s.position
    wanted = float(state.read) if current else 0.0
    found_mem = current and bool(state.estimate.abs().sum() > 0)
    h_before = h
    report = {'ops': [], 'pages': [], 'read_ids': [], 'source': None, 'status': 'resolved'}
    reads = transitions = local = revisions = events = 0

    def revisions_now() -> Revisions:
        r = s._relational_revisions()
        return Revisions(r.position, r.context_revision, r.address_epoch, r.weight_generation,
                         s.orientation_revision, s.memory_revision, s.decision_revision)

    def budget() -> Budget:
        return Budget(ctl.max_reads - reads, ctl.max_reads - 1 - transitions, ctl.max_local - local,
                      ctl.max_revisions - revisions, ctl.max_events - events)

    def submit(owner: str, op: str, payload=None) -> bool:
        p = s.control_ledger.propose(owner, op, revisions_now(), budget(), payload)
        return s.control_ledger.submit(p, revisions_now()) is None

    oriented = yield 'control_orient', (h, message, _facts(h, read_present=wanted, found=float(found_mem)))
    legal = [True, bool(oriented['a_local'].abs().sum() > 0), True, bool(oriented['a_mem'].abs().sum() > 0),
             deliberate]
    source = _argmax(oriented['source'], legal)
    submit('orient', SOURCES[source])
    report['source'] = SOURCES[source]
    z = None
    correct = h.new_zeros(1, tower.relational.config.width)
    obs = h.new_zeros(1, len(FACTS))
    first_code = None
    status = RESOLVED
    h_cur = h
    if source in (LOCAL, RECALLED):
        a = oriented['a_local'] if source == LOCAL else oriented['a_mem']
        u = (yield 'control_query', a)['u']
        z = (yield 'control_initial', h_cur)['z']
        need_read = True
        e = z_new = d = value = stats = delta = None
        while True:
            if need_read:
                if reads >= ctl.max_reads:
                    status = EXHAUSTED
                    z = z if z_new is None else z_new
                    break
                result = s.reads.request('query', u, s.reads.revisions())
                if result is None:                      # a rejected request costs an attempt
                    status = INVALID
                    break
                reads += 1
                report['pages'].append(result.page)
                report['read_ids'].append(result.read_id)
                if first_code is None:
                    first_code = result.field
                value = tower.core.backbone.embed.weight[result.value_byte if result.found else 0][None]
                tie = float(result.margin < 1e-6)
                stats = (float(result.found), tie, result.top, result.margin)
                out = yield 'control_evidence', (result.field, h_cur, z)
                e, z_new, d, delta = out['e'], out['z'], out['d'], float(out['delta'][0])
                s.control_counters['apra_applications'] += 1
                need_read = False
            facts = _facts(h_cur, read_present=1.0, found=stats[0], tie=stats[1], top_score=stats[2],
                           margin=stats[3], delta_rms=delta, reads_done=float(reads))
            dec = yield 'control_decide', (h_cur, z_new, d, a, value, facts)
            legal = [True, reads < ctl.max_reads and transitions < ctl.max_reads - 1, local < ctl.max_local,
                     revisions < ctl.max_revisions, True]
            op = _argmax(dec['next'], legal)
            events += 1
            report['ops'].append(NEXT[op])
            if events >= ctl.max_events and op not in (FINISH, UNRESOLVED):
                status, z, obs, correct = EXHAUSTED, z_new, facts, dec['correct']
                break
            submit('decide', NEXT[op], dec['a_next'] if op == CONTINUE else None)
            obs, correct = facts, dec['correct']
            if op in (FINISH, UNRESOLVED):
                status, z = (RESOLVED if op == FINISH else UNRESOLVED_OP), z_new
                break
            if op == CONTINUE:
                a = dec['a_next']
                u = (yield 'control_query', a)['u']
                z = z_new
                transitions += 1
                need_read = True
            elif op == REFINE:
                out = yield 'control_refine', (z_new, e, h_cur)
                z = z_new
                z_new, d, delta = out['z'], out['d'], float(out['delta'][0])
                local += 1
                s.control_counters['apra_applications'] += 1
            else:                                          # revise the orientation, then re-orient
                raw = (yield 'control_revision', (h_cur, a))['delta']
                raw = s.revision_hook(raw) if s.revision_hook is not None else raw
                h_cur = s._revise(raw)
                revisions += 1
                again = yield 'control_orient', (h_cur, message, _facts(h_cur, revised=1.0,
                                                                        reads_done=float(reads)))
                legal = [True, bool(again['a_local'].abs().sum() > 0), True,
                         bool(again['a_mem'].abs().sum() > 0), False]
                choice = _argmax(again['source'], legal)
                submit('orient', SOURCES[choice])
                report['ops'].append(f'orient:{SOURCES[choice]}')
                if choice in (DIRECT, RECALL):
                    status, z = RESOLVED, None
                    obs, correct = h.new_zeros(1, len(FACTS)), h.new_zeros(1, tower.relational.config.width)
                    h_direct = h_cur
                    z = (yield 'control_neutral', h_direct)['z']
                    break
                a = again['a_local'] if choice == LOCAL else again['a_mem']
                u = (yield 'control_query', a)['u']
                z = (yield 'control_initial', h_cur)['z']
                z_new = None
                need_read = True
    if z is None:
        z = (yield 'control_neutral', h)['z']

    # the messages of this position: recall what was published before it, then stage its publications
    tags = s._register_tags()
    recalled = s.register.read(tags).clone()
    geometry = s.core.backbone.geometry_readout
    geometry = h.new_zeros(1, 128) if geometry is None else geometry
    signal = s.signal if s.publish_temporal else None
    publication = torch.tensor([[0.0 if signal is None else signal, 0.0 if signal is None else 1.0]],
                               dtype=h.dtype, device=h.device)
    logits, finite, choice = None, True, None
    if not deliberate:
        acted = yield 'control_act', (z, h, recalled, message, gate, direction, publication, geometry, correct,
                                      obs)
        logits, finite = acted['logits'], bool(torch.isfinite(acted['logits']).all())
        choice = int(acted['integrate'][0].argmax())
        submit('act', INTEGRATE[choice])
        s.control_counters['decodes'] += 1
        report['integrate'] = INTEGRATE[choice]
    code = first_code if first_code is not None else h.new_zeros(1, 128)
    published = yield 'control_publish', (h, code)
    staged = []
    if tower.relational.config.enabled('orient.publish') and bool(published['orient_gate'][0, 0] > 0):
        staged.append((published['orient_value'], tags))
    if reads and tower.relational.config.enabled('observe.publish') and bool(published['observe_gate'][0, 0] > 0):
        staged.append((published['observe_value'], tags))
    report.update(status=('resolved', 'unresolved', 'exhausted', 'invalid')[status], reads=reads,
                  transitions=transitions, local_refinements=local, revisions=revisions, events=events)
    s.control_counters.update({'actions': 1, 'address_transitions': transitions, 'local_refinements': local,
                               'orientation_revisions': revisions, 'events': events,
                               f'status_{report["status"]}': 1})
    return Staged(logits, finite, reads, report, staged, h_before)
