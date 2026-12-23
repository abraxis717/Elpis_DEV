"""Dependency-driven multi-drone runtime over one shared tower.

Every request (propose, commit, act, observe, reset, discard) is a small program
that yields the kernel operations it needs, in order, and performs that drone's
bookkeeping between them. Ready operations of different drones with the same
compatibility key execute as one batch; drones progress independently, with no
phase barrier. One drone runs one request at a time, so its session semantics
stay serialized; an exception fails only that request.

Policies: ``immediate`` (one operation per dispatch), ``opportunistic`` (every
ready operation of one key, the default), ``bounded`` (dispatch a key only when
its batch is full or its oldest operation has waited ``max_delay_us``).
Keys are served in rotation (``order='rotate'``, the default), by the age of
their oldest operation (``order='oldest'``) or by the earliest deadline of their
head request (``order='deadline'``). Bulk operations (observation ingest and
recurrence hops) never run back to back while an interactive operation
(decision, commit step, read) is ready, so direct requests are not queued behind
all pending observations; while interactive work waits, at most
``interactive_per_bulk`` interactive dispatches go by before bulk work gets one.
A recurrence hop is two operations (``split_hops``: retrieval, then
interpretation, in one first-come queue), so an interactive operation waits for
at most one of them. With a latency budget the batch size of a key adapts so that
one dispatch stays near it, unless the key is backlogged.
"""
from __future__ import annotations

import collections
import dataclasses
import gc
import threading
import time

import torch

from elpis_ooda.runtime import need
from ooda_dev.carrier import KEY_BYTES
from ooda_dev.decode import DEFAULT_TAU

from ..evidence import ByteView, EncodingCache, accelerated_hops
from ..session import POLICIES
from .context import ContextPool
from .drone import AuthorityBoundary, DroneSession, DroneView, Recurrence
from .ops import Kernels, all_finite, compact
from .segmented import SegmentPool


BULK = ('ingest', 'hop')                # long, mostly unbatched operations
SERIAL = ('hop',)                       # one drone per dispatch


class Backpressure(RuntimeError):
    """A bounded request queue is full."""


@dataclasses.dataclass(frozen=True)
class RuntimeConfig:
    capacity: int = 4096            # live drones
    max_batch: int = 256
    policy: str = 'opportunistic'   # 'immediate' | 'opportunistic' | 'bounded'
    order: str = 'rotate'           # key order: 'rotate' | 'oldest' | 'deadline'
    split_hops: bool = True         # a recurrence hop is a retrieval and an interpretation operation
    interactive_per_bulk: int = 2   # interactive dispatches between bulk ones while both are ready
    latency_budget_us: float = 0.0  # > 0: batch sizes adapt to keep one dispatch near this duration
    max_delay_us: float = 500.0     # 'bounded': longest a ready operation waits for company
    queue_limit: int = 64           # queued requests per drone
    max_pending: int = 65536        # queued requests in total
    exact: bool = True              # row-exact batched kernels
    graph: str = 'auto'             # kernel graphs: 'auto' (traced, core only), 'eager', 'traced', 'compiled'
    share_context: bool = True
    context: str = 'segmented'      # 'segmented' (shared blocks, private appends) | 'contiguous' (the
                                    # corrected contiguous carrier, kept as the reference)
    postings: str = 'wide'          # segmented trigram postings: 'wide' (uint64, the R11 reference) |
                                    # 'compact' (4 or 6 bytes a posting, the same ranking exactly)
    encoding_cache_bytes: int = 32 << 20    # candidate-page encodings reused by recurrence hops (0: none)
    fused_hops: bool = True         # exact fused frozen hop (False: the Tower's hop, the reference)
    prefix_cache: int = 64          # admitted-prefix states kept for later creations (0: none)
    freeze_heap: bool = False       # process-wide: move today's objects out of cyclic GC's sight, so
                                    # collections scan only what drones allocate (no long pauses)

    def __post_init__(self):
        need(self.policy in ('immediate', 'opportunistic', 'bounded'), 'unknown dispatch policy')
        need(self.order in ('rotate', 'oldest', 'deadline') and self.prefix_cache >= 0,
             'dispatch order or prefix cache')
        need(self.latency_budget_us >= 0 and self.interactive_per_bulk >= 1, 'latency budget or bulk share')
        need(self.context in ('segmented', 'contiguous'), 'context storage')
        need(self.postings in ('wide', 'compact'), 'posting layout')
        need(self.encoding_cache_bytes >= 0, 'encoding cache bound')
        need(self.capacity > 0 and self.max_batch > 0 and self.queue_limit > 0 and self.max_pending > 0
             and self.max_delay_us >= 0, 'runtime bounds')


class Request:
    """A submitted request; ``result()`` returns its value or raises its error."""

    __slots__ = ('kind', 'drone', 'args', 'state', 'value', 'error', 'submitted', 'finished', 'waited', 'deadline')

    def __init__(self, kind, drone, args, deadline_us=None):
        self.kind, self.drone, self.args = kind, drone, args
        self.state, self.value, self.error = 'queued', None, None
        self.submitted, self.finished, self.waited = time.perf_counter(), None, 0.0
        self.deadline = None if deadline_us is None else self.submitted + deadline_us * 1e-6

    def done(self) -> bool:
        return self.state in ('done', 'failed', 'cancelled')

    def result(self):
        need(self.done(), 'request still running')
        if self.state == 'failed':
            raise self.error
        need(self.state != 'cancelled', 'request cancelled')
        return self.value

    @property
    def latency(self) -> float | None:
        return None if self.finished is None else self.finished - self.submitted


class Op:
    __slots__ = ('key', 'data', 'ready')

    def __init__(self, key, data):
        self.key, self.data, self.ready = key, data, 0.0


class Drone:
    __slots__ = ('id', 'session', 'queue', 'request', 'program', 'op', 'suspended', 'committed')

    def __init__(self, ident, session):
        self.id, self.session = ident, session
        self.queue: collections.deque = collections.deque()
        self.request = self.program = self.op = None
        self.suspended, self.committed = False, 0


class _Failure:
    __slots__ = ('error',)

    def __init__(self, error):
        self.error = error


class SwarmRuntime:
    session_class = DroneSession                  # a successor runtime may serve richer sessions

    def __init__(self, tower, config: RuntimeConfig | None = None):
        config = config or RuntimeConfig()
        need(not tower.training and all(not p.requires_grad for p in tower.parameters()), 'frozen eval tower')
        need(tower.evidence is None or not tower.evidence.training, 'evidence component in eval mode')
        self.tower, self.config = tower, config
        if config.freeze_heap:
            gc.collect()
            gc.freeze()
        self.kernels = Kernels(tower, exact=config.exact, graph=config.graph)
        self.encodings = None
        if tower.evidence is not None and config.encoding_cache_bytes:
            self.encodings = EncodingCache(lambda: tower.authority.generation, config.encoding_cache_bytes)
        if config.context == 'segmented':
            self.pool = SegmentPool(tower, share=config.share_context, compact_postings=config.postings == 'compact')
        else:
            self.pool = ContextPool(tower, share=config.share_context)
        self.boundary = AuthorityBoundary(tower)
        self.drones: dict[int, Drone] = {}
        self._next_id = 0
        self._ready: dict = {}                       # key -> deque of drone ids, oldest first
        self._rotation: collections.deque = collections.deque()
        self._since_bulk = 0                         # interactive dispatches that passed over ready bulk work
        self._limits: dict = {}                      # key -> adaptive batch limit (latency budget)
        self._prefixes: collections.OrderedDict = collections.OrderedDict()
        self._startable: collections.deque = collections.deque()
        self._lock = threading.RLock()
        self.pending = 0
        self.counters = collections.Counter()
        self.batches: collections.deque = collections.deque(maxlen=8192)  # recent (kind, size, seconds, wait, apply)

    # ------------------------------------------------------------- lifecycle
    def create(self, pages: torch.Tensor, prefix: torch.Tensor, *, temporal=None, profile: str = 'one') -> int:
        return self.create_many([dict(pages=pages, prefix=prefix, temporal=temporal, profile=profile)])[0]

    def create_many(self, specs: list) -> list:
        """Admit several drones in one authority boundary. Identical content is encoded once and
        identical prefixes (with identical publications) are computed once, byte by byte as canonical."""
        with self._lock:
            need(len(self.drones) + len(specs) <= self.config.capacity, 'drone capacity')
            sessions = []
            try:
                with self.boundary:
                    for spec in specs:
                        view = DroneView(self.tower, self.pool.carrier(), self.boundary)
                        session = self.session_class(view, self.pool, temporal=spec.get('temporal'),
                                                     profile=spec.get('profile', 'one'))
                        session.publish_initial(spec['pages'])
                        sessions.append((session, spec['prefix']))
                    self._admit_prefixes(sessions)
            except BaseException:
                for session, _ in sessions:
                    session.model.resident.retire()
                raise
            out = []
            for session, _ in sessions:
                drone = Drone(self._next_id, session)
                self.drones[drone.id] = drone
                self._next_id += 1
                out.append(drone.id)
            self.counters['created'] += len(out)
            return out

    def _admit_prefixes(self, sessions: list) -> None:
        groups: dict = {}                             # (length, bytes, signal) -> [(session, prefix, publication)]
        for session, prefix in sessions:
            need(isinstance(prefix, torch.Tensor) and prefix.device.type == 'cpu', 'byte packet')
            values = prefix.long().reshape(-1)
            need(not len(values) or (0 <= int(values.min()) and int(values.max()) < 256), 'byte packet')
            publication = session.publication()
            signal = None if publication is None else publication.signal
            groups.setdefault((len(values), bytes(values.tolist()), signal), []).append((session, values, publication))
        computation = self._computation()
        results = {}
        for key in groups:
            cached = self._prefixes.get((computation, key))
            if cached is not None:                     # the same bytes from the same start: the same state
                self._prefixes.move_to_end((computation, key))
                results[key] = cached
        by_length: dict = collections.defaultdict(list)
        for key in groups:
            if key not in results:
                by_length[key[0]].append(key)
        for length, keys in by_length.items():
            if not length:
                results.update({key: (None, None, None, None) for key in keys})
                continue
            state = self.tower.new_state(len(keys))
            cells, tails, history = state.cells[0], state.tails[0], getattr(state, 'history', None)
            data = torch.tensor([list(key[1]) for key in keys], dtype=torch.long, device=cells.device)
            none = [None] * len(keys)
            for t in range(length):                   # one canonical step per byte, batched across rows
                signals = [key[2] for key in keys] if t == 0 else none
                h, cells, tails, history = self.kernels.step(cells, tails, history, data[:, t:t + 1], signals)
                need(all_finite(h).all() and all_finite(cells).all(), 'admission state')
            for i, key in enumerate(keys):
                results[key] = (h[i:i + 1].clone(), cells[i:i + 1].clone(), tails[i:i + 1].clone(),
                                None if history is None else history[i:i + 1].clone())
                if self.config.prefix_cache:
                    self._prefixes[(computation, key)] = results[key]
                    while len(self._prefixes) > self.config.prefix_cache:
                        self._prefixes.popitem(last=False)
        for key, members in groups.items():
            h, cells, tails, history = results[key]
            for session, values, publication in members:
                session.adopt_initial(values, h, cells, tails, history, publication)

    def _computation(self) -> tuple:
        """What, besides the input, determines a computed state: the weight generation and the
        runtime switches that change arithmetic without one."""
        experts, lexical = self.tower.experts, self.tower.lexical
        return (self.tower.authority.generation,
                None if experts is None else frozenset(experts.disabled),
                None if lexical is None else bool(lexical.enabled))

    def fork(self, drone_id: int) -> int:
        """A new drone continuing from an idle drone's current state: same recurrent state, counters and
        resident context; the context blocks become shared and each side appends to its own."""
        with self._lock:
            need(self.config.context == 'segmented', 'forking needs the segmented context')
            drone = self._drone(drone_id)
            need(drone.request is None and not drone.queue, 'fork at an idle boundary')
            need(len(self.drones) < self.config.capacity, 'drone capacity')
            child = Drone(self._next_id, drone.session.fork())
            child.committed = drone.committed
            self.drones[child.id] = child
            self._next_id += 1
            self.counters['forked'] += 1
            return child.id

    def retire(self, drone_id: int) -> None:
        """Cancel the drone's requests, release a pending action and retire its session."""
        with self._lock:
            drone = self._drone(drone_id)
            for request in list(drone.queue):
                self.cancel(request)
            if drone.request is not None:
                self.cancel(drone.request)
            session = drone.session
            if session._pending is not None:
                session.discard(session._pending)
            session.retire()
            del self.drones[drone_id]
            self.counters['retired'] += 1

    def suspend(self, drone_id: int) -> None:
        """Stop scheduling the drone at its next operation boundary (all state is kept)."""
        with self._lock:
            drone = self._drone(drone_id)
            if drone.suspended:
                return
            drone.suspended = True
            if drone.op is not None:
                self._dequeue(drone)

    def resume(self, drone_id: int) -> None:
        with self._lock:
            drone = self._drone(drone_id)
            if not drone.suspended:
                return
            drone.suspended = False
            if drone.op is not None:
                self._enqueue(drone, drone.op)
            elif drone.queue and drone.program is None:
                self._startable.append(drone_id)

    def _dequeue(self, drone: Drone) -> None:
        key = drone.op.key
        queue = self._ready[key]
        queue.remove(drone.id)
        if not queue:
            del self._ready[key]
            self._rotation.remove(key)

    def _drone(self, drone_id) -> Drone:
        drone = self.drones.get(drone_id)
        need(drone is not None, 'unknown or retired drone')
        return drone

    # ------------------------------------------------------------- submission
    def _submit(self, drone_id: int, kind: str, *args, deadline_us=None) -> Request:
        with self._lock:
            drone = self._drone(drone_id)
            if len(drone.queue) >= self.config.queue_limit or self.pending >= self.config.max_pending:
                self.counters['backpressure'] += 1
                raise Backpressure(f'queue full (drone {drone_id}: {len(drone.queue)}, total {self.pending})')
            request = Request(kind, drone_id, args, deadline_us)
            drone.queue.append(request)
            self.pending += 1
            if drone.program is None and len(drone.queue) == 1 and not drone.suspended:
                self._startable.append(drone_id)
            return request

    def propose(self, drone_id: int, policy: str = 'direct', *, prefix=None, cursor: int = 24,
                tau: float = DEFAULT_TAU, hops=None, deadline_us=None) -> Request:
        """``TowerSession.hypothesize``: the value is ``(ticket, logits, route)``."""
        return self._submit(drone_id, 'propose', policy, prefix, cursor, tau, hops, deadline_us=deadline_us)

    def commit(self, drone_id: int, ticket, byte: int, *, deadline_us=None) -> Request:
        return self._submit(drone_id, 'commit', ticket, int(byte), deadline_us=deadline_us)

    def act(self, drone_id: int, policy: str = 'direct', *, byte=None, prefix=None, cursor: int = 24,
            tau: float = DEFAULT_TAU, hops=None, deadline_us=None) -> Request:
        """Propose and commit (``byte`` or the argmax): the value is ``(byte, logits, route)``."""
        return self._submit(drone_id, 'act', policy, prefix, cursor, tau, hops, byte, deadline_us=deadline_us)

    def observe(self, drone_id: int, data: bytes, *, resident: bool = True, deadline_us=None) -> Request:
        """``TowerSession.observe_external``: the value is the number of resident pages added."""
        return self._submit(drone_id, 'observe', data, resident, deadline_us=deadline_us)

    def discard(self, drone_id: int, ticket) -> Request:
        return self._submit(drone_id, 'discard', ticket)

    def reset(self, drone_id: int) -> Request:
        return self._submit(drone_id, 'reset')

    def cancel(self, request: Request) -> bool:
        with self._lock:
            if request.done():
                return False
            drone = self.drones.get(request.drone)
            if drone is None:
                return False
            if request in drone.queue:
                drone.queue.remove(request)
                self.pending -= 1
            else:
                if drone.op is not None and not drone.suspended:
                    self._dequeue(drone)
                drone.program.close()                   # releases an uncommitted ticket
                drone.op = drone.program = drone.request = None
                if drone.queue and not drone.suspended:
                    self._startable.append(drone.id)
            request.state, request.finished = 'cancelled', time.perf_counter()
            self.counters['cancelled'] += 1
            return True

    # ------------------------------------------------------------- programs
    def _program(self, drone: Drone, request: Request):
        s = drone.session
        if request.kind == 'propose':
            return (yield from self._propose(drone, *request.args))
        if request.kind == 'commit':
            ticket, byte = request.args
            yield from self._commit(drone, ticket, byte)
            return byte
        if request.kind == 'act':
            policy, prefix, cursor, tau, hops, byte = request.args
            if policy == 'direct' and prefix is None:
                s._live()
                need(s._pending is None and s._h is not None, 'prepare boundary')
                ticket, logits, best = yield from self._direct(drone)
                route = 'direct'
            else:
                (ticket, logits, route), best = (yield from self._propose(drone, policy, prefix, cursor, tau, hops)), None
            chosen = int(byte) if byte is not None else best if best is not None else int(logits[0].argmax())
            try:
                yield from self._commit(drone, ticket, chosen)
            finally:
                if s._pending is ticket and not ticket.used:
                    s.discard(ticket)                   # cancelled or failed before commitment
            return chosen, logits, route
        if request.kind == 'observe':
            return (yield from self._observe_external(drone, *request.args))
        if request.kind == 'discard':
            s.discard(request.args[0])
            return None
        need(request.kind == 'reset', 'unknown request')
        s.reset_active()
        return None

    def _propose(self, drone, policy, prefix, cursor, tau, hops):
        s = drone.session
        need(policy in POLICIES, 'unknown policy')
        s._live()
        need(s._pending is None and s._h is not None, 'prepare boundary')
        if policy in ('refined', 'adaptive') and prefix is None:
            need(len(s.recent) >= KEY_BYTES, 'resident query needs a 24-byte prefix')
            prefix = torch.tensor(list(s.recent[-KEY_BYTES:]), dtype=torch.uint8)
        if policy == 'direct':
            ticket, logits, _ = yield from self._direct(drone)
            return ticket, logits, 'direct'
        if policy == 'refined':
            if (yield from self._resident_read(drone, prefix, cursor)):
                ticket, logits = yield from self._refined(drone)
                return ticket, logits, 'refined'
            ticket, logits, _ = yield from self._direct(drone)
            return ticket, logits, 'direct-fallback'
        if policy == 'adaptive':
            if not s.can_prepare():
                ticket, logits = s.prepare()
                return ticket, logits, 'adaptive-direct'
            logits, finite, _ = yield Op(('decide', s.profile), s._h)
            top = logits.topk(2, -1).values
            margin = float((top[:, 0] - top[:, 1]).min())
            if margin < tau and (yield from self._resident_read(drone, prefix, cursor)):
                refined, refined_finite = yield Op(('refined',), (s._h, s.evidence.code))
                if not torch.equal(refined.argmax(-1), logits.argmax(-1)):
                    ticket = s.lean_prepare_refined(refined_finite)
                    return ticket, refined, 'adaptive-refined'
            ticket = s.lean_prepare(finite)
            return ticket, logits, 'adaptive-direct'
        ticket, logits = yield from self._recurrent(drone, hops)
        return ticket, logits, 'recurrent'

    def _direct(self, drone):
        """``(ticket, logits, argmax or None)``."""
        s = drone.session
        if not s.can_prepare():
            ticket, logits = s.prepare()                # raises and accounts, or serves a code-carrying session
            return ticket, logits, None
        logits, finite, best = yield Op(('decide', s.profile), s._h)
        return s.lean_prepare(finite), logits, best

    def _resident_read(self, drone, prefix, cursor):
        s = drone.session
        q = yield Op(('project',), s._h)
        try:
            s.observe_projected(prefix, cursor, q)
        except LookupError:                             # absent cue: no resident evidence exists
            s.absent_cues += 1
            s.evidence = None
            return False
        return True

    def _refined(self, drone):
        s = drone.session
        if not s.can_refine():
            return s.prepare_refined()
        logits, finite = yield Op(('refined',), (s._h, s.evidence.code))
        return s.lean_prepare_refined(finite), logits

    def _recurrent(self, drone, hops):
        s = drone.session
        if not (s.live() and s._pending is None and s._h is not None and len(s._h) == 1 and len(s.recent) > 0
                and s.has_evidence):
            return s.prepare_recurrent(hops)
        try:
            bank = s._evidence_bank()
        except RuntimeError:
            return s.prepare_recurrent(hops)            # raises again and accounts the rejection
        bank.query = torch.tensor([list(s.recent)], dtype=torch.long)
        recurrence = Recurrence(self.tower.evidence, s._h, bank, hops, self.tower.hop_transform())
        while not recurrence.done:
            if self.config.split_hops and not (yield Op(('hop',), recurrence)):       # retrieval
                break
            yield Op(('hop',), recurrence)                                             # interpretation
        logits, finite = yield Op(('finish',), (s._h, recurrence.latent))
        return s.lean_prepare_recurrent(finite, recurrence.path), logits

    def _commit(self, drone, ticket, byte):
        s = drone.session
        if not s.can_commit(ticket, byte):
            s.commit(ticket, torch.tensor([[byte]], dtype=torch.long))   # raises and accounts
            drone.committed += 1
            return
        publication = s.publication()
        result = yield Op(('advance', 1), (s._s, (byte,), None if publication is None else publication.signal))
        s.lean_commit(ticket, byte, *result, publication)
        drone.committed += 1

    def _observe_external(self, drone, data, resident):
        s = drone.session
        experts = self.tower.experts is not None and self.tower.experts.active()
        if experts or not (isinstance(data, (bytes, bytearray)) and len(data) > 0 and s.live()
                           and s._pending is None):
            return s.observe_external(data, resident=resident)   # reference path (serial)
        data = bytes(data)
        publication = s.publication()
        result = yield Op(('ingest', len(data)), (s._s, tuple(data), None if publication is None
                                                   else publication.signal))
        s.lean_admit(data, *result[:5], publication)
        added = s.ingest_resident(data) if resident else 0
        s.incremental_observations += 1
        return added

    # ------------------------------------------------------------- execution
    def _execute(self, key, ops: list) -> list:
        kind = key[0]
        k = self.kernels
        try:
            if kind == 'decide':
                logits, finite = k.decide([op.data for op in ops], key[1])
                if len(ops) == 1:                           # a fresh tensor: handed over, not copied
                    return [(logits, finite[0], int(logits.argmax(-1)))]
                best = logits.argmax(-1).tolist()
                return [(logits[i:i + 1].clone(), finite[i], best[i]) for i in range(len(ops))]
            if kind in ('advance', 'ingest'):
                states = [op.data[0] for op in ops]
                histories = None if self.tower.lexical is None else [s.history for s in states]
                if kind == 'ingest':
                    self.tower.authority.revalidate()         # external ingress boundary, once per batch
                h, cells, tails, history, finite, protected = k.advance(
                    [s.cells[0] for s in states], [s.tails[0] for s in states], histories,
                    [list(op.data[1]) for op in ops], [op.data[2] for op in ops])
                if len(ops) == 1:                           # this row's own tensors, copied only if views
                    return [(compact(h), compact(cells), compact(tails), compact(history), finite[0], protected[0])]
                return [(h[i:i + 1].clone(), cells[i:i + 1].clone(), tails[i:i + 1].clone(),
                         None if history is None else history[i:i + 1].clone(), finite[i], protected[i])
                        for i in range(len(ops))]
            if kind == 'refined':
                logits, finite = k.refined([op.data[0] for op in ops], [op.data[1] for op in ops])
                return [(logits[i:i + 1].clone(), finite[i]) for i in range(len(ops))]
            if kind == 'finish':
                logits, finite = k.finish([op.data[0] for op in ops], [op.data[1] for op in ops])
                return [(logits[i:i + 1].clone(), finite[i]) for i in range(len(ops))]
            if kind == 'project':
                q = k.project([op.data for op in ops])
                return [q[i:i + 1].clone() for i in range(len(ops))]
            need(kind in SERIAL and len(ops) == 1, 'unknown operation')
            recurrence = ops[0].data
            if self.config.split_hops and not recurrence.retrieved:
                return [recurrence.retrieve()]
            run = recurrence.interpret if self.config.split_hops else recurrence.step
            if self.config.fused_hops:
                with accelerated_hops(self.encodings):
                    run()
            else:
                run()
            return [None]
        except Exception as exc:
            if len(ops) == 1:
                return [_Failure(exc)]
            self.counters['batch_isolation'] += 1          # isolate the faulty drone
            return [self._execute(key, [op])[0] for op in ops]

    def _enqueue(self, drone, op) -> None:
        # a recurrence's next operation goes to the head of its (unbatched) queue: recurrences
        # then finish first-come-first-served while the other keys keep rotating
        continuing = op.key[0] in SERIAL and drone.op is not None and drone.op is not op and drone.op.data is op.data
        drone.op = op
        op.ready = time.perf_counter()
        queue = self._ready.get(op.key)
        if queue is None:
            queue = self._ready[op.key] = collections.deque()
            self._rotation.append(op.key)
        if continuing:
            queue.appendleft(drone.id)
        else:
            queue.append(drone.id)

    def _resume(self, drone: Drone, value, start: bool = False) -> None:
        request = drone.request
        try:
            if isinstance(value, _Failure):
                op = drone.program.throw(value.error)
            else:
                op = next(drone.program) if start else drone.program.send(value)
        except StopIteration as stop:
            self._finish(drone, request, 'done', value=stop.value)
        except Exception as exc:
            self._finish(drone, request, 'failed', error=exc)
        else:
            self._enqueue(drone, op)

    def _finish(self, drone, request, state, *, value=None, error=None) -> None:
        request.state, request.value, request.error = state, value, error
        request.finished = time.perf_counter()
        self.counters[state] += 1
        if request.deadline is not None and request.finished > request.deadline:
            self.counters['deadline_missed'] += 1
        drone.program = drone.request = drone.op = None
        if drone.queue and not drone.suspended:
            self._startable.append(drone.id)

    def _start(self) -> None:
        while self._startable:
            drone = self.drones.get(self._startable.popleft())
            if drone is None or drone.program is not None or not drone.queue or drone.suspended:
                continue
            request = drone.queue.popleft()
            self.pending -= 1
            request.state = 'running'
            drone.request, drone.program = request, self._program(drone, request)
            self._resume(drone, None, start=True)

    def _select(self):
        """``(key, limit)`` of the next dispatch, or None."""
        config = self.config
        keys = [k for k in self._rotation if self._ready[k]]
        if config.order == 'oldest':
            keys.sort(key=lambda k: self.drones[self._ready[k][0]].op.ready)
        elif config.order == 'deadline':                      # earliest head deadline first; none last
            def head(k):
                drone = self.drones[self._ready[k][0]]
                deadline = drone.request.deadline
                return (deadline is None, deadline or 0.0, drone.op.ready)
            keys.sort(key=head)
        if any(k[0] in BULK for k in keys):
            # interactive keys first until their share is used, then bulk first (stable: order kept)
            owed = self._since_bulk >= config.interactive_per_bulk
            keys.sort(key=lambda k: (k[0] in BULK) != owed)
        now = time.perf_counter()
        for key in keys:
            limit = 1 if config.policy == 'immediate' or key[0] in SERIAL else config.max_batch
            if limit > 1 and config.latency_budget_us:
                bounded = self._limits.get(key, limit)
                if len(self._ready[key]) <= 2 * bounded:     # a backlog needs large batches to drain
                    limit = min(limit, bounded)
            if config.policy == 'bounded' and len(self._ready[key]) < limit \
                    and (now - self.drones[self._ready[key][0]].op.ready) * 1e6 < config.max_delay_us:
                continue                                 # this key waits for company
            return key, limit
        return None

    def step(self) -> int:
        """One dispatch decision; returns the number of operations executed."""
        with self._lock:
            self._start()
            selected = self._select()
            if selected is None:
                return 0
            key, limit = selected
            passed_over = key[0] not in BULK and any(k[0] in BULK and q for k, q in self._ready.items())
            self._since_bulk = self._since_bulk + 1 if passed_over else 0
            queue = self._ready[key]
            ids = [queue.popleft() for _ in range(min(limit, len(queue)))]
            self._rotation.remove(key)
            if queue:
                self._rotation.append(key)
            else:
                del self._ready[key]
            drones = [self.drones[i] for i in ids]
            ops = [d.op for d in drones]
            started = time.perf_counter()
            waits = [started - op.ready for op in ops]
            results = self._execute(key, ops)
            executed = time.perf_counter()
            if self.config.latency_budget_us and key[0] not in SERIAL:
                self._adapt(key, len(ops), (executed - started) * 1e6)
            for drone, result, wait in zip(drones, results, waits):
                drone.request.waited += wait
                self._resume(drone, result)
            self.batches.append((key[0], len(ops), executed - started, sum(waits) / len(waits),
                                 time.perf_counter() - executed))
            return len(ops)

    def _adapt(self, key, size: int, spent_us: float) -> None:
        """Scale a key's batch limit down when a dispatch overruns the budget, up when a full batch
        uses less than half of it."""
        budget, limit = self.config.latency_budget_us, self._limits.get(key, self.config.max_batch)
        if spent_us > budget and size > 1:
            self._limits[key] = max(1, int(size * budget / spent_us))
        elif spent_us < budget / 2 and size >= limit:
            self._limits[key] = min(self.config.max_batch, 2 * limit)

    def busy(self) -> bool:
        with self._lock:
            return bool(self._startable) or any(self._ready.values())

    def run(self, requests=None) -> None:
        """Dispatch until ``requests`` are done (or nothing is runnable)."""
        requests = None if requests is None else list(requests)
        while True:
            with self._lock:            # judged together: another thread may finish these requests
                if requests is not None and all(r.done() for r in requests):
                    return
                if not self.busy():
                    need(requests is None, 'requests cannot progress (suspended drone?)')
                    return
                self.step()

    def warm_up(self) -> None:
        """Run the one-time calibrations for the current thread count now instead of on first use."""
        with self._lock:
            device = torch.device(self.tower.device)
            threads = torch.get_num_threads() if device.type == 'cpu' else 1
            if self.encodings is not None:
                refiner = self.tower.evidence
                view = ByteView(self.tower.core.backbone.embed.weight, refiner.special)
                self.encodings.exact_sizes(refiner.interpretation, view, threads, device)
            if self.config.context == 'segmented' and self.tower.evidence is not None:
                self.pool.product.mode(threads, device)

    def settle(self) -> None:
        """Move every object alive now out of the cyclic collector's sight (call after creating drones), so
        later collections scan only what execution allocates. Retired drones are still reclaimed by
        reference counting."""
        with self._lock:
            gc.collect()
            gc.freeze()

    def synchronize(self) -> None:
        """Tally deferred expert accounting (between requests, off the byte path)."""
        if self.tower.experts is not None:
            self.tower.experts.flush()

    def close(self) -> None:
        with self._lock:
            for drone_id in list(self.drones):
                self.retire(drone_id)

    def note(self) -> dict:
        return {'drones': len(self.drones), 'pending': self.pending, 'counters': dict(self.counters),
                'context': self.pool.note(), 'encodings': None if self.encodings is None else self.encodings.note()}


def measure_ownership(config, drones: int, pages: int, seed: int = 40001, *, identical: bool = True,
                      recurrence: bool = False) -> dict:
    """Storage ownership of ``drones`` drones on one shared tower after a few actions (R10A), with identical
    or distinct contexts, optionally after one evidence recurrence each (which builds the banks)."""
    from ..tower import UnifiedTower
    from .ownership import analyse
    tower = UnifiedTower(config).eval().requires_grad_(False)
    tower.authority.capture()
    runtime = SwarmRuntime(tower)
    g = torch.Generator().manual_seed(seed)
    contexts = [torch.randint(32, 127, (pages, 32), dtype=torch.uint8, generator=g)
                for _ in range(1 if identical else drones)]
    ids = runtime.create_many([dict(pages=c, prefix=c.reshape(-1)[:64])
                               for c in (contexts * drones if identical else contexts)])
    del contexts
    for _ in range(4):
        runtime.run([runtime.act(i) for i in ids])
    if recurrence:
        runtime.run([runtime.act(i, 'recurrent') for i in ids])
    roots = {f'drone{i}': [runtime.drones[i].session, runtime.drones[i].session.model.resident] for i in ids}
    return analyse([tower], roots)
