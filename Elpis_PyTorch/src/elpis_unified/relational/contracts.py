"""The qualified computational relationships between faculties, and the typed proposals that use them.

A relationship is a directed, typed channel with a purpose, not a call into an
arbitrary component: only the pairs listed in ``RELATIONSHIPS`` exist, so the
graph is not all-to-all. A learned router may propose one; the deterministic
executor accepts it only when its source, destination, revisions, payload shape
and remaining budget are valid, and otherwise falls back to direct action. A
proposal can never change address validity, protected coordinates, resident
ownership, termination bounds or commitment.

``differentiable`` states how a gradient reaches the interface that builds the
payload:

    'continuous'   through frozen differentiable operations
    'relaxed'      a discrete operation (selection, routing) relaxed during training
    'none'         the operation is discrete and learning does not pass through it
"""
from __future__ import annotations

import dataclasses

FACULTIES = {
    'orient': 'ERSA recurrent orientation (frozen recurrence)',
    'observe': 'HARP resident retrieval (frozen page keys, query projection and byte codes)',
    'decide': 'APRA anchored refinement (frozen operator, capped displacement)',
    'act': 'Decode readout (frozen, tied)',
    'geometry': 'Sophontic protected conditioning (frozen operator)',
    'temporal': 'TEMP publication (nonblocking, read only)',
    'state': "the drone's published intermediate results",
}


@dataclasses.dataclass(frozen=True)
class Relationship:
    name: str
    source: str
    destination: str
    purpose: str
    payload: str                  # what the source sends, and its shape
    ownership: str                # who owns the state the relationship reads or writes
    differentiable: str
    validity: str                 # what the executor checks before and after
    cost: str                     # bounded execution cost
    test: str                     # the independently testable result


def _r(name, source, destination, purpose, payload, ownership, differentiable, validity, cost, test):
    return Relationship(name, source, destination, purpose, payload, ownership, differentiable, validity, cost, test)


RELATIONSHIPS = {r.name: r for r in (
    _r('orient.route', 'orient', 'observe',
       'propose whether this position needs resident evidence', 'one logit from the orientation h', 'none (router)',
       'relaxed', 'retrieve iff logit > 0 (serving); context present; budget left', '1 router pass',
       'retrieval frequency on positions that need it against positions that do not'),
    _r('orient.query', 'orient', 'observe',
       'construct the retrieval query from the orientation (implicit guidance of observation)',
       'u = h + head(h), 128-d, ranked by the frozen query projection among cue matches', 'resident context: the drone',
       'relaxed', 'cue candidates 1..64; context revision and address epoch current; u finite',
       '1 cue lookup and ranking', 'gold-page selection accuracy of the constructed query'),
    _r('orient.guide', 'orient', 'act',
       'implicit guidance of action from the orientation, without retrieval', 'message (width w)', 'none',
       'continuous', 'orientation present', '1 message', 'direct-position accuracy'),
    _r('orient.publish', 'orient', 'state',
       'publish an orientation-derived result for later use', 'value (register width) and write gate',
       'register: the drone', 'relaxed', 'write iff logit > 0; tagged with revisions', '1 write',
       'delayed-recall accuracy'),
    _r('observe.evidence', 'observe', 'decide',
       'interpret the retrieved byte code into the evidence APRA refines with', 'e, 128-d', 'evidence: the hypothesis',
       'continuous', 'evidence from the current context revision', '1 anchored refinement',
       'evidence-conditioned correction changes the answer'),
    _r('observe.publish', 'observe', 'state',
       'publish a retrieved result so it can be used at a later position', 'value (register width) and write gate',
       'register: the drone', 'relaxed', 'write iff a retrieval ran and logit > 0; tagged with revisions', '1 write',
       'delayed-utility accuracy'),
    _r('observe.stimulate', 'observe', 'orient',
       'evidence-conditioned orientation: stimulate the next recurrent step', 's, 128-d, added to the next input embedding',
       'ERSA state: the drone', 'continuous', 'applied at the next boundary; protected columns unchanged',
       '1 stimulated step', 'gradient through the frozen recurrence; orientation carries evidence'),
    _r('decide.correct', 'decide', 'act',
       'interpret the refinement correction', 'message (width w) from the correction d and hypothesis z', 'hypothesis',
       'continuous', 'a refinement ran', '1 message', 'answers depend on the correction'),
    _r('decide.continue', 'decide', 'decide',
       'propose another refinement hop', 'one logit from the correction and orientation', 'none (router)', 'relaxed',
       'continue iff logit > 0 and hops < max_hops', '1 router pass', 'second hops on pointer queries only'),
    _r('decide.query', 'decide', 'observe',
       'hypothesis-driven additional evidence: query from the current hypothesis', 'u2 = h + head(d, h), 128-d',
       'resident context: the drone', 'relaxed', 'as orient.query; only after a continuation', '1 cue lookup and ranking',
       'second-hop gold-page accuracy'),
    _r('geometry.condition', 'geometry', 'act',
       'interpret the conditioned geometric state', 'message from the addressed column S k at the conditioning boundary',
       'ERSA state: the drone (read only)', 'continuous', 'read only; protected columns never written', '1 message',
       'accuracy depends on the conditioned state'),
    _r('temporal.condition', 'temporal', 'act',
       'interpret the latest temporal publication', 'message from the published signal', 'publication: temporal lane',
       'continuous', 'latest consumed publication; never waits', '1 message', 'accuracy depends on the publication'),
    _r('state.recall', 'state', 'act',
       "use results published earlier in this drone's trajectory", 'message from the register', 'register: the drone',
       'continuous', 'register tags match the current revisions, else empty', '1 message',
       'delayed answers need the register'),
)}

ROUTED = ('orient.route', 'decide.continue', 'orient.publish', 'observe.publish')


@dataclasses.dataclass(frozen=True)
class Revisions:
    """What a proposal was built from; consumption requires them unchanged."""
    position: int
    context_revision: int
    address_epoch: int
    weight_generation: int


@dataclasses.dataclass(frozen=True)
class Proposal:
    relation: str
    source: str
    destination: str
    payload: object                  # a tensor, or None for routing proposals
    revisions: Revisions
    hop: int = 0
    cue: bytes | None = None


class ContractViolation(RuntimeError):
    pass


def validate(p: Proposal, current: Revisions, *, max_hops: int, enabled=None) -> str | None:
    """Reason the proposal is rejected, or None when the executor may run it."""
    spec = RELATIONSHIPS.get(p.relation)
    if spec is None:
        return 'unknown relationship'
    if enabled is not None and p.relation not in enabled:
        return 'relationship disabled'
    if (p.source, p.destination) != (spec.source, spec.destination):
        return 'source or destination does not match the relationship'
    if p.revisions.weight_generation != current.weight_generation:
        return 'stale weight generation'
    if p.revisions.context_revision != current.context_revision:
        return 'stale context revision'
    if p.revisions.address_epoch != current.address_epoch:
        return 'stale address epoch'
    if p.revisions.position != current.position:
        return 'stale position'
    if not 0 <= p.hop < max_hops:
        return 'hop budget exhausted'
    if p.relation in ('orient.query', 'decide.query'):
        u = p.payload
        if u is None or tuple(u.shape) != (1, 128):
            return 'query geometry'
        if not bool(u.isfinite().all()):
            return 'non-finite query'
        if p.cue is None or len(p.cue) != 8:
            return 'cue geometry'
    return None
