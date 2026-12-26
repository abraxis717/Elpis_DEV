"""The one resident read path: revision-bound, counted, with a source and an ID for every result.

Ranking is the carrier's (first maximum of ``keys . project_query(u)`` over the cue's candidates, the same
bound), plus the top score and margin it does not return. A cache hit charges a logical request and keeps its
origin's ID; physical reads and ranked pages are counted separately.
"""
from __future__ import annotations

import bisect
import collections
import dataclasses

import torch

from ooda_dev.carrier import CANDIDATE_CAP, KEY_BYTES, PAGE

CACHE = 64


@dataclasses.dataclass(frozen=True)
class ReadResult:
    read_id: int
    consumer: str
    revisions: tuple                     # (context, address epoch, weight generation)
    page: int                            # -1: no candidates
    field: torch.Tensor                  # [1, 128] ordered value field (byte 24, plus rotated byte 25)
    value_byte: int
    found: bool
    top: float
    margin: float
    bytes24_32: bytes


class ResidentReadService:
    def __init__(self, session):
        self.session = session
        self.counters = collections.Counter()
        self.ledger = collections.deque(maxlen=256)
        self._serial = 0
        self._cache: collections.OrderedDict = collections.OrderedDict()
        self._cache_revisions = None

    def revisions(self) -> tuple:
        model = self.session.model
        return (self.session.resident_context_revision, model.resident.address_epoch, model.authority.generation)

    def request(self, consumer: str, u: torch.Tensor, revisions: tuple) -> ReadResult | None:
        """A validated read for ``consumer``; None (counted) when the request is stale or malformed."""
        current = self.revisions()
        why = None
        if revisions != current:
            why = 'stale'
        elif not isinstance(u, torch.Tensor) or u.shape != (1, 128) or not bool(torch.isfinite(u).all()):
            why = 'malformed'
        elif not bool(u.abs().sum() > 0):
            why = 'zero address'
        if why is not None:
            self.counters[f'rejected_{why.replace(" ", "_")}'] += 1
            self.ledger.append((consumer, None, why))
            return None
        self.counters['logical'] += 1
        self.counters[f'logical_{consumer}'] += 1
        if current != self._cache_revisions:
            self._cache.clear()
            self._cache_revisions = current
        key = u.numpy().tobytes()
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.counters['cache_hits'] += 1
            self.ledger.append((consumer, hit.read_id, 'hit'))
            return dataclasses.replace(hit, consumer=consumer)
        result = self._physical(consumer, u, current)
        self._cache[key] = result
        while len(self._cache) > CACHE:
            self._cache.popitem(last=False)
        self.ledger.append((consumer, result.read_id, 'read'))
        return result

    @torch.no_grad()
    def _physical(self, consumer: str, u: torch.Tensor, current: tuple) -> ReadResult:
        session = self.session
        model = session.model
        config = model.relational.config
        carrier = model.resident
        prefix = session._cue()
        carrier.check_read(model.harp, prefix, u, carrier.generation, True, config.cursor, model.authority)
        cue = int(carrier.cue(prefix))
        segmented = hasattr(carrier, 'gather')              # swarm drones read shared context blocks
        candidates = carrier.candidates(cue) if segmented else carrier.cue_candidates(cue)
        limit = CANDIDATE_CAP if config.extension is None else config.extension.candidate_limit
        self._serial += 1
        self.counters['physical'] += 1
        self.counters['ranked_pages'] += int(len(candidates))
        if not 0 < len(candidates) <= limit:
            self.counters['absent_or_over_bound'] += 1
            return ReadResult(self._serial, consumer, current, -1, u.new_zeros(1, 128), 0, False, 0.0, 0.0, b'')
        q = model.harp.project_query(u)
        keys = carrier.gather('keys', candidates) if segmented else carrier.keys[candidates]
        scores = keys @ q[0]
        at = int(scores.argmax())
        top = float(scores[at])
        second = float(scores.topk(2).values[1]) if len(scores) > 1 else 0.0
        page = int(candidates[at])
        if segmented:
            absolute = page + carrier.origin
            block = bisect.bisect_right(carrier.starts, absolute) - 1
            row = carrier.blocks[block].pages[absolute - carrier.starts[block]]
        else:
            row = carrier.pages[page]
        b0, b1 = int(row[config.cursor]), int(row[config.cursor + 1])
        field = carrier.codes[b0]
        if b1 != b0:
            field = field + torch.roll(carrier.codes[b1], 64, -1)
        carrier.reads += 1
        return ReadResult(self._serial, consumer, current, page, field[None].clone(), b0, True, top, top - second,
                          bytes(row[KEY_BYTES:PAGE].tolist()))

    def copy(self, session) -> 'ResidentReadService':
        out = ResidentReadService(session)
        out.counters, out._serial = self.counters.copy(), self._serial
        out.ledger = collections.deque(self.ledger, maxlen=self.ledger.maxlen)
        out._cache, out._cache_revisions = collections.OrderedDict(self._cache), self._cache_revisions
        return out
