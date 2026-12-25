"""R14 serving: explicit memory operations of one drone, typed, validated and committed with its boundaries.

Every admitted byte runs the memory step inside the boundary that admits it: the byte step under the
authority policy, the controller's hard proposals from that orientation, and the operations, each a
``MemoryOp`` validated against the current revisions and executed on the explicit columns of the drone's own
ERSA state (no second matrix). The staged revision, sequence, read and counters are published only if the
boundary succeeds, so a failed admission or commitment leaves nothing behind.

A relational action adds the read of the current position to the integration (message) and to the decision
latent (copy). ``apply_memory`` executes an operation proposed from outside the controller (revision-bound,
validated); it needs no byte, never advances the external position and never runs a frozen block.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses

import torch

from elpis_ooda.runtime import need

from ..checkpoint import state_digest
from . import memory_forward as mf
from .memory import HEADS, PROTECTED, VALUE, MemoryOp, MemoryRevisions, execute, finish, operator, prepare, validate
from .session import RelationalCore, RelationalSession, _RelationalBackbone

WINDOW = 4                       # bytes of history an address can use (the operand and the byte before it)
OPERATION_BUDGET = 3             # per position: a retention, one write or erase, one read


@dataclasses.dataclass
class ReadState:
    """The read of one position, consumed by an action at that position."""
    position: int
    estimate: torch.Tensor       # [1, 128]
    read: float
    copy: float


ORIENTATION_CAP = 0.125           # a revision moves the orientation by at most this share of its RMS (APRA's cap)
PROPOSERS = ('decide', 'observe')


@dataclasses.dataclass(frozen=True)
class OrientationProposal:
    """A revised-orientation proposal from a faculty (APRA: ``decide``). The runtime validates and applies it; the
    proposer never writes recurrent state. ``delta`` ``[1, 128]``."""
    source: str
    revisions: MemoryRevisions
    sequence: int
    delta: torch.Tensor


def exact_keys(config, window: list, device=None) -> torch.Tensor:
    """``mf.key_table`` of the newest byte under exact addressing, written directly (one-hot cells of the bytes
    at t, t-1, t-2 that exist, then the two constant cells); inference only, equal to the table bit for bit."""
    keys = torch.zeros(len(mf.OFFSETS) + 2, config.width(), device=device)
    for source, back in enumerate(mf.OFFSETS):
        if len(window) > back:
            keys[source, config.constants + window[-1 - back] % config.addresses] = 1
    keys[len(mf.OFFSETS), 0] = keys[len(mf.OFFSETS) + 1, 1] = 1
    return keys


class _Staging:
    def __init__(self, session, committed: int = 0):
        """``committed`` bytes are already in the session's position and recent bytes (the batched path)."""
        end = len(session.recent) - committed
        self.position = session.position - committed
        self.bytes = list(session.recent[max(0, end - (WINDOW - 1)):end])
        self.orientations = list(session.orientation_window)
        self.traces = [list(t) for t in session.trace_window]
        self.revision, self.sequence = session.memory_revision, session.memory_sequence
        self.protect = session.protect
        self.read = session.read_state
        self.counters = collections.Counter()


class _MemoryBackbone(_RelationalBackbone):
    def __init__(self, tower, specialized, session):
        super().__init__(tower, specialized)
        self.session = session

    def encode(self, x, state):
        session = self.session
        config = self.tower.relational.config.memory
        if session._staging is None:
            raise RuntimeError('a byte step outside a memory boundary')
        if config.policy == 'partition':
            h = super().encode(x, state)                  # explicit columns never touch the byte columns
            for t in range(x.shape[1]):
                session._memory_position(state, h[:, t:t + 1], int(x[0, t]))
            return h
        outputs = []                                     # shared columns: byte by byte
        for t in range(x.shape[1]):
            state.protect = session._staging.protect
            h = super().encode(x[:, t:t + 1], state)
            session._memory_position(state, h, int(x[0, t]))
            outputs.append(h)
        state.protect = None
        return torch.cat(outputs, 1)

    def reset_active(self, state):
        super().reset_active(state)
        state.protect = None


class _MemoryCore(RelationalCore):
    def __init__(self, tower, specialized, session):
        super().__init__(tower, specialized)
        self.backbone = _MemoryBackbone(tower, specialized, session)


class MemoryControl:
    """The memory behaviour of a relational session (a single session or a swarm drone)."""

    def _memory_setup(self, tower, specialized: bool, rates) -> None:
        config = None if tower.relational is None else tower.relational.config.memory
        need(config is not None, 'the tower has no memory configuration')
        need(config.controller in ('learned', 'fixed', 'random'), 'oracle operations are never served')
        need(config.controller != 'random' or rates is not None, 'random operations need their rates')
        self.core = _MemoryCore(tower, specialized, self)
        self.rates = rates
        self._memory_init()

    def _memory_init(self) -> None:
        self.memory_revision = 0                  # committed explicit transitions of this drone
        self.memory_sequence = 0                  # operation identity, never reused
        self.protect = None                       # override: heads the next byte step leaves unchanged
        self.read_state: ReadState | None = None
        self.orientation_window: list = []
        self.trace_window: list = [[], []]
        self.memory_counters = collections.Counter()
        self.memory_log = collections.deque(maxlen=64)
        self._staging: _Staging | None = None
        self._random = torch.Generator().manual_seed(0)

    # ------------------------------------------------------------- boundaries
    @contextlib.contextmanager
    def _memory_boundary(self, committed: int = 0):
        if self._staging is not None:             # nested boundaries publish once
            yield
            return
        self._staging = _Staging(self, committed)
        try:
            yield
        except BaseException:
            self._staging = None
            raise
        staged, self._staging = self._staging, None
        self.memory_revision, self.memory_sequence = staged.revision, staged.sequence
        self.protect, self.read_state = staged.protect, staged.read
        self.orientation_window, self.trace_window = staged.orientations, staged.traces
        self.memory_counters.update(staged.counters)

    def admit(self, packet_id, x, code=None):
        with self._memory_boundary():
            super().admit(packet_id, x, code)

    def admit_initial(self, pages, prefix):
        with self._memory_boundary():
            return super().admit_initial(pages, prefix)

    def commit(self, ticket, b):
        with self._memory_boundary():
            return super().commit(ticket, b)

    # ------------------------------------------------------------- the memory step
    def _revisions_at(self, position: int, revision: int) -> MemoryRevisions:
        return MemoryRevisions(position, self.resident_context_revision, self.model.resident.address_epoch,
                               self.model.authority.generation, revision)

    def _controller(self, h, window: list):
        tower = self.model
        embed = tower.core.backbone.embed.weight
        current = embed[window[-1]][None, None]
        previous = embed[window[-2]][None, None] if len(window) > 1 else torch.zeros_like(current)
        return tower.relational.memory(tower.relational.faculties['orient'], h, current, previous)

    def _keys(self, config, window: list, staging: _Staging, h: torch.Tensor) -> torch.Tensor:
        """``[5, E]``: the key each source gives at this position, from the bounded history."""
        if config.addressing == 'exact':
            return exact_keys(config, window, h.device)
        tower = self.model
        x = torch.tensor([window], dtype=torch.long, device=h.device)
        emb = tower.core.backbone.embed(x)
        history = [torch.stack(t[-len(window):], 1) for t in staging.traces] \
            if config.temporal == 'multiscale' else None
        previous = staging.orientations[-(len(window) - 1):] if len(window) > 1 else []
        padding = [torch.zeros_like(h)] * (len(window) - 1 - len(previous))
        orientations = torch.cat(padding + previous + [h], 1)
        return mf.key_table(config, tower.relational.memory, x, emb, orientations, history)[0, -1]

    def _operate(self, config, cells, kind: str, staging: _Staging, position: int, key=None, value=None,
                 coefficient=None):
        """One operation on staged state, returning ``(cells, read)``: validate it, yield the operator call
        (answered by this session, or by a swarm in a batch), then commit its result."""
        staging.sequence += 1
        op = MemoryOp(kind, self._revisions_at(position, staging.revision), staging.sequence, key, value,
                      coefficient)
        reason = validate(op, config, self._revisions_at(position, staging.revision), staging.sequence - 1,
                          OPERATION_BUDGET)
        if reason is not None:
            staging.counters['rejected'] += 1
            self.memory_log.append((kind, reason))
            return cells, None
        request = prepare(cells, op, config)
        result = None if request is None else (yield request)
        cells, out = finish(cells, op, config, result)
        if kind != 'read':
            staging.revision += 1
        staging.counters[kind] += 1
        return cells, out

    def _memory_position(self, state, h: torch.Tensor, byte: int, out: dict | None = None) -> None:
        """The memory step of one admitted byte, with this session evaluating its operator calls."""
        steps = self._memory_steps(state, h, byte, out)
        result = None
        try:
            while True:
                result = operator(*steps.send(result))
        except StopIteration:
            pass

    def _memory_steps(self, state, h: torch.Tensor, byte: int, out: dict | None = None):
        tower = self.model
        config = tower.relational.config.memory
        staging = self._staging
        embed = tower.core.backbone.embed.weight
        window = staging.bytes[-(WINDOW - 1):] + [byte]
        position = staging.position
        if config.temporal == 'multiscale':
            for trace, a in zip(staging.traces, config.traces):
                previous = trace[-1] if trace else embed.new_zeros(1, 128)
                trace.append(a * previous + (1 - a) * embed[byte][None])
                del trace[:-WINDOW]
        if out is None:
            out = self._controller(h, window)
        rates = self.rates
        props = mf.proposals(config, tower.relational.memory, out, 'hard', self._random, 0.0, 1.0, (1, 1), None,
                             rates)
        keys = self._keys(config, window, staging, h)
        e = config.width()
        write, erase, wanted = (bool(t[0, 0] > 0.5) for t in (props.write, props.erase, props.read))
        write_key = props.write_key[0, 0] @ keys
        read_key = props.read_key[0, 0] @ keys
        cells = state.cells[0]
        value = None
        if write:
            value = self._value(config, int(props.write_value[0, 0].argmax()), window, h, staging)
        if props.retain is not None:              # the operator retains before it erases and writes
            cells, _ = yield from self._operate(config, cells, 'retain', staging, position,
                                                coefficient=props.retain[0, 0].clamp(0, 1))
        if write and value is not None and bool(write_key.any()):
            cells, _ = yield from self._operate(config, cells, 'overwrite', staging, position,
                                                write_key.expand(HEADS, e), value.reshape(HEADS, VALUE),
                                                torch.ones(HEADS, device=cells.device))
        elif erase and bool(write_key.any()):
            cells, _ = yield from self._operate(config, cells, 'erase', staging, position,
                                                write_key.expand(HEADS, e), None, torch.ones(HEADS, device=cells.device))
        estimate = embed.new_zeros(1, 128)
        if wanted and bool(read_key.any()) and config.read_access:
            cells, read = yield from self._operate(config, cells, 'read', staging, position,
                                                   read_key.expand(HEADS, e))
            if read is not None:
                estimate = read.reshape(1, -1) / config.value_gain
        state.cells = [cells]
        staging.read = ReadState(position + 1, estimate, float(wanted), float(props.copy[0, 0]))
        if props.protect is not None:
            staging.protect = props.protect[:, 0]
        staging.bytes = window[-(WINDOW - 1):]
        if config.temporal == 'orientation':       # only orientation-composed addresses keep past orientations
            staging.orientations = (staging.orientations + [h])[-(WINDOW - 1):]
        staging.position = position + 1

    def _value(self, config, source: int, window: list, h: torch.Tensor, staging: _Staging):
        """The gain-scaled value of a source, or None when it does not exist."""
        embed = self.model.core.backbone.embed.weight
        if source == 0:
            return embed[window[-1]] * config.value_gain
        if source == 1:
            return embed[window[-2]] * config.value_gain if len(window) > 1 else None
        if not config.value_retrieval:
            return None
        cfg = self.model.relational.config
        u = h[:, 0]
        if cfg.enabled('orient.query'):
            u = u + self.model.relational.emit('orient.query', h=u)
        found = self._retrieve('orient.query', u, 0)
        if found is None:
            return None
        staging.counters['value_retrievals'] += 1
        matches = (self.model.resident.codes == found[1]).all(-1)      # the read's byte-table code
        if int(matches.sum()) != 1:
            return None
        return embed[int(matches.nonzero()[0, 0])] * config.value_gain

    # ------------------------------------------------------------- the action
    def _read_inputs(self) -> tuple:
        """``(message, copy gate, copy direction)`` of the current position's read (zeros without one)."""
        tower = self.model
        state = self.read_state
        width = tower.relational.config.width
        h = self._h
        if state is None or state.position != self.position:
            return h.new_zeros(1, width), h.new_zeros(1, 1), h.new_zeros(1, 128)
        read = h.new_full((1, 1), state.read)
        message, gate, direction = mf.readout(tower.relational.memory, state.estimate[:, None], read,
                                              h.new_full((1, 1), state.copy))
        return message[:, 0], gate, direction[:, 0]

    def relational_pass(self, orientation=None):
        plan = yield from super().relational_pass(orientation)
        plan['inputs'] = (*plan['inputs'], *self._read_inputs())
        return plan

    # ------------------------------------------------------------- proposals from outside the controller
    def memory_revisions(self) -> MemoryRevisions:
        """What an operation proposed now is built from."""
        return self._revisions_at(self.position, self.memory_revision)

    def apply_memory(self, op: MemoryOp):
        """Execute a proposed operation at an action boundary: ``(accepted, read or reason)``. Nothing else of the
        session changes; no byte, no frozen block, no external position."""
        self._live()
        need(self._pending is None, 'a pending action blocks memory operations')
        config = self.model.relational.config.memory
        reason = validate(op, config, self.memory_revisions(), self.memory_sequence, 1)
        if reason is not None:
            self.memory_counters['rejected'] += 1
            self.memory_log.append((op.kind, reason))
            return False, reason
        cells, out = execute(self._s.cells[0], op, config)
        state = self._clone()
        state.cells = [cells]
        self._s = state
        self.memory_sequence = op.sequence
        if op.kind not in ('read', 'noop'):
            self.memory_revision += 1
            self.decision_revision += 1
        self.memory_counters[op.kind] += 1
        self.memory_counters['external'] += 1
        return True, out

    def apply_orientation(self, proposal: OrientationProposal):
        """Apply a revised-orientation proposal at an action boundary: ``(accepted, reason)``. The orientation
        moves by the capped delta; no byte is committed, the external position and the recurrent state are
        unchanged, and pending or older proposals become stale."""
        self._live()
        need(self._pending is None, 'a pending action blocks revisions')
        h = self._h
        reason = None
        if proposal.source not in PROPOSERS:
            reason = 'unknown proposer'
        elif proposal.sequence <= self.memory_sequence:
            reason = 'duplicate or out-of-order proposal'
        elif proposal.revisions != self.memory_revisions():
            reason = 'stale revision'
        elif h is None or proposal.delta.shape != h.shape or proposal.delta.dtype != h.dtype \
                or not bool(torch.isfinite(proposal.delta).all()):
            reason = 'delta'
        if reason is not None:
            self.memory_counters['rejected'] += 1
            self.memory_log.append(('orientation', reason))
            return False, reason
        limit = ORIENTATION_CAP * h.pow(2).mean(-1, keepdim=True).sqrt()
        size = proposal.delta.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
        self._h = h + proposal.delta * (limit / size).clamp(max=1.0)
        self.memory_sequence = proposal.sequence
        self.memory_revision += 1                     # anything proposed from the old orientation is now stale
        self.orientation_revision += 1
        self.decision_revision += 1
        self.memory_counters['orientation_revisions'] += 1
        return True, None

    # ------------------------------------------------------------- persistence
    def _weights_digest(self) -> str:
        generation = self.model.authority.generation
        cached = getattr(self, '_digest', None)
        if cached is None or cached[0] != generation:
            cached = (generation, state_digest({n: v.detach().cpu() for n, v in self.model.state_dict().items()}))
            self._digest = cached
        return cached[1]

    def memory_snapshot(self) -> dict:
        """The drone's recurrent and memory state at an action boundary (the resident context has its own)."""
        self._live()
        need(self._pending is None and self._staging is None, 'snapshots are taken at action boundaries')
        state = self._s
        read = self.read_state
        return {'version': 1, 'config': dataclasses.asdict(self.model.relational.config.memory),
                'weights': self._weights_digest(), 'position': state.position,
                'cells': [c.clone() for c in state.cells], 'tails': [t.clone() for t in state.tails],
                'h': None if self._h is None else self._h.clone(), 'recent': bytes(self.recent),
                'memory_revision': self.memory_revision, 'memory_sequence': self.memory_sequence,
                'protect': None if self.protect is None else self.protect.clone(),
                'read': None if read is None else dataclasses.asdict(read),
                'orientations': [o.clone() for o in self.orientation_window],
                'traces': [[t.clone() for t in trace] for trace in self.trace_window]}

    def memory_restore(self, snapshot: dict) -> None:
        """Continue from a snapshot taken under the same weights and memory configuration."""
        self._live()
        need(self._pending is None and self._staging is None, 'restore at an action boundary')
        need(snapshot.get('version') == 1, 'unknown memory snapshot version')
        need(snapshot['config'] == dataclasses.asdict(self.model.relational.config.memory),
             'snapshot of another memory configuration')
        need(snapshot['weights'] == self._weights_digest(), 'snapshot belongs to different weights')
        cells = snapshot['cells']
        current = self._s.cells
        need(len(cells) == len(current) and all(a.shape == b.shape and a.dtype == b.dtype
                                                and bool(torch.isfinite(a).all()) for a, b in zip(cells, current)),
             'snapshot state geometry')
        state = self._clone()
        state.cells = [c.clone() for c in cells]
        state.tails = [t.clone() for t in snapshot['tails']]
        state.position = snapshot['position']
        self._s = state
        self._h = None if snapshot['h'] is None else snapshot['h'].clone()
        self.recent = bytearray(snapshot['recent'])
        self.memory_revision, self.memory_sequence = snapshot['memory_revision'], snapshot['memory_sequence']
        self.protect = None if snapshot['protect'] is None else snapshot['protect'].clone()
        self.read_state = None if snapshot['read'] is None else ReadState(**snapshot['read'])
        self.orientation_window = [o.clone() for o in snapshot['orientations']]
        self.trace_window = [[t.clone() for t in trace] for trace in snapshot['traces']]
        self.decision_revision += 1

    # ------------------------------------------------------------- lifecycle and accounting
    def reset_active(self):
        super().reset_active()
        kept = (self.memory_sequence, self.memory_revision, self.memory_counters, self.memory_log)
        self._memory_init()                         # explicit content went with the recurrent state
        self.memory_sequence, self.memory_counters, self.memory_log = kept[0], kept[2], kept[3]
        self.memory_revision = kept[1] + 1

    def relational_report(self) -> dict:
        report = super().relational_report()
        report.update({f'memory_{k}': v for k, v in sorted(self.memory_counters.items())})
        report.update(memory_revision=self.memory_revision)
        return report


class MemorySession(MemoryControl, RelationalSession):
    """A ``RelationalSession`` with explicit ERSA memory control (``RelationalConfig.memory``)."""

    def __init__(self, tower, *, temporal=None, publish_temporal: bool = True, profile: str = 'one',
                 specialized: bool = False, rates: tuple | None = None):
        RelationalSession.__init__(self, tower, temporal=temporal, publish_temporal=publish_temporal,
                                   profile=profile, specialized=specialized)
        self._memory_setup(tower, specialized, rates)
        self.core.backbone.kernels = self.kernels
