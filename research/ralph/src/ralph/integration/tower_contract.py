"""Read-only observation contract between a Tower runtime Session and RALPH (R9E).

Ownership. This contract is owned by RALPH. ``research/pytorch`` is publication-pinned (its
``SOURCE_SHA256.json`` lists every source file and is itself pinned), so no module is added
to the Tower package; the optional Tower-side interface module was deliberately not created.
This module imports neither torch nor ``elpis_tower``.

What is read (MECHANISM_LEDGER.md sections 2.2, 2.4, 2.6, 2.10, 2.12), only after a Session
cycle has returned and only as attribute reads:

* ``session.trace``: dict(path, steps, termination, proof_status, commitment);
* ``session.pred``: the next-token prediction or None;
* ``session.rev``: the model revision tuple the Session took at construction
  (``runtime/revision.py``); its SHA-256 binds a record to that model identity. The tuple holds
  object ids and storage pointers, so the binding is an identity within one process only. A hash
  establishes identity, not correctness;
* the clock: ``session.raw.position``, ``session.raw.oldest``, ``session.s.position``,
  ``session.evidence_end``, ``session.roles``;
* ``session.closed`` and ``session._in_cycle`` (to refuse observation of a closed session or
  from inside a cycle).

What is never done: calling a Session method (even ``check``, which counts revision checks),
touching ``session.query`` (it is part of the reuse authority), passing anything as the APRA
``control`` callback, or keeping a reference to a tensor. Tensors are copied with
``detach().cpu().tolist()`` into tuples.

Neural scores (``support_logits``, ``stop_logits``) are copied with the status
UNCERTIFIED_NEURAL_SCORE. They are not calibrated probabilities and not statistical evidence.
``proof_status`` and ``commitment`` are copied as text; they describe the Tower's own
proof-kernel commitment. A BunnyNet certificate is a different object and no mapping between
the two exists.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

NEURAL_SCORE_STATUS = "UNCERTIFIED_NEURAL_SCORE"
CONTRACT_VERSION = "ralph-tower-observation/1"
MAX_DEPTH = 8


class ContractViolation(RuntimeError):
    """An observation that the contract does not allow (closed session, inside a cycle, clock moved)."""


def _is_tensor(x) -> bool:
    return hasattr(x, "detach") and hasattr(x, "tolist") and hasattr(x, "dtype")


def _freeze(x):
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


def plain(x, depth: int = 0):
    """Copy into immutable plain Python. Tensors become (nested) tuples; dicts become sorted pairs."""
    if depth > MAX_DEPTH:
        raise ContractViolation("trace nesting deeper than the contract allows")
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if _is_tensor(x):
        return _freeze(x.detach().cpu().tolist())
    if isinstance(x, dict):
        return tuple(sorted((str(k), plain(v, depth + 1)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return tuple(plain(v, depth + 1) for v in x)
    return f"<{type(x).__name__}>"


@dataclass(frozen=True)
class ClockStamp:
    raw_position: int
    raw_oldest: int
    recurrent_position: int
    evidence_end: int
    roles: tuple


@dataclass(frozen=True)
class StepRecord:
    selected: int
    candidate_ids: tuple
    support_logits: tuple
    stop_logits: tuple
    score_status: str = NEURAL_SCORE_STATUS


@dataclass(frozen=True)
class TraceRecord:
    path: tuple
    termination: str
    proof_status: str
    commitment: tuple
    steps: tuple
    prediction: int | None
    clock: ClockStamp
    model_binding: str
    contract: str = CONTRACT_VERSION

    def canonical(self) -> str:
        return repr((self.contract, self.model_binding, self.path, self.termination, self.proof_status,
                     self.commitment, self.steps, self.prediction, self.clock))

    def nbytes(self) -> int:
        return len(self.canonical().encode())


def _usable(session) -> None:
    if getattr(session, "closed", True):
        raise ContractViolation("session is closed")
    if getattr(session, "_in_cycle", False):
        raise ContractViolation("observation inside a Session cycle is not allowed")


def clock_of(session) -> ClockStamp:
    _usable(session)
    return ClockStamp(int(session.raw.position), int(session.raw.oldest), int(session.s.position),
                      int(session.evidence_end), tuple(tuple(r) for r in session.roles))


def model_binding(session) -> str:
    _usable(session)
    return hashlib.sha256(repr(session.rev).encode()).hexdigest()


def copy_trace(session) -> TraceRecord:
    _usable(session)
    trace = session.trace
    if trace is None:
        raise ContractViolation("no trace: the last cycle was invalidated (for example by a scroll)")
    steps = tuple(StepRecord(int(s["selected"]), plain(s["candidate_ids"]), plain(s["support_logits"]),
                             plain(s["stop_logits"])) for s in trace["steps"])
    pred = session.pred
    return TraceRecord(tuple(int(a) for a in trace["path"]), str(trace["termination"]), str(trace["proof_status"]),
                       plain(trace.get("commitment")), steps, None if pred is None else int(pred), clock_of(session),
                       model_binding(session))
