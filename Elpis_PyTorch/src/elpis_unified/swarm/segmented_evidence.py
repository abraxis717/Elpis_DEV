"""APRA evidence over a segmented context: the contiguous provider's results, bit for bit, from
address-bank and posting segments that drones share.

The unchanged ``AddressProvider`` runs over two stand-ins: a bank that scores
``bank @ q`` piece by piece (``ExactProduct``) and a trigram index that ranks
over the pieces' posting arrays with the contiguous index's arithmetic. A segment
is one encoding batch run of the contiguous reference (its admission chunks, then
one batch per ingest), so every bank row is the reference's row.

Admitted segments are shared by content. The rows an admission must encode go
into one tensor per group of ``GROUP_SEGMENTS`` chunks, so adjacent segments are
scored as one piece, and their postings are one array per group, shared by
identical groups; both bound what a context holds beyond its shared prefix by
the group size, not the context length.
"""
from __future__ import annotations

import copy
import hashlib
import threading

import numpy as np
import torch
from torch.nn import functional as F

from elpis_tower.components.addressing import CHUNK
from elpis_tower.components.exact_selection import gather_pages
from elpis_tower.components.lexical_base import LIMIT, PAGE, grams, need, posting_shift
from elpis_tower.config import CONTEXT_CAPACITIES
from elpis_tower.interfaces.candidates import OVERLAP

from ..evidence import ByteView, IncrementalAddressProvider, ResidentEvidence, _AddressModel
from .context import Rows
from .segmented import feed

SHIFT = np.uint64(posting_shift(CONTEXT_CAPACITIES[-1]))       # the contiguous Index's posting layout
MASK = np.uint64((1 << posting_shift(CONTEXT_CAPACITIES[-1])) - 1)
ROWS_PER_THREAD = 64                                           # threaded when rows > 64 per thread
GROUP_SEGMENTS = 8                                             # admitted chunks sharing tensors and postings


def postings(pages: np.ndarray, prev2: np.ndarray, first: int) -> np.ndarray:
    """Sorted ``trigram << SHIFT | page`` of ``pages [m, 32]`` numbered from ``first``. A trigram belongs
    to the page holding its last byte; ``prev2`` are the two bytes before the pages (or none)."""
    a = pages.reshape(-1).astype(np.uint32)
    g = grams(np.concatenate((prev2, a))).astype(np.uint64)
    ids = (np.arange(2 - len(prev2), len(a)) // PAGE + first).astype(np.uint64)
    need(len(g) == len(ids), 'posting geometry')
    return np.unique((g << SHIFT) | ids)


def trigram24(gram: np.ndarray) -> np.ndarray:
    """``grams``' base-259 code as the three bytes packed in 24 bits (the same order)."""
    b2 = gram % 259
    rest = gram // 259
    return ((rest // 259) << 16 | (rest % 259) << 8 | b2).astype(np.uint32)


class Posts:
    """``postings`` in a compact layout, the same (trigram, page) pairs in the same order, exactly:

    * pages spanning fewer than 256: one uint32 ``trigram24 << 8 | page - base`` (4 bytes a posting);
    * otherwise trigrams as uint32 with pages as uint16 or uint32 offsets (6 or 8 bytes).

    The wide layout is 8 bytes a posting."""

    __slots__ = ('base', 'packed', 'keys', 'offsets')

    def __init__(self, wide: np.ndarray):
        grams_, page = wide >> SHIFT, (wide & MASK).astype(np.int64)
        trigrams = trigram24(grams_)
        self.base = int(page.min()) if len(page) else 0
        offset = page - self.base
        span = int(offset.max()) if len(offset) else 0
        if span < 256:
            self.packed, self.keys, self.offsets = (trigrams << 8) | offset.astype(np.uint32), None, None
        else:
            self.packed, self.keys = None, trigrams
            self.offsets = offset.astype(np.uint16 if span < 1 << 16 else np.uint32)

    def __len__(self) -> int:
        return len(self.keys if self.packed is None else self.packed)

    @property
    def nbytes(self) -> int:
        if self.packed is not None:
            return self.packed.nbytes
        return self.keys.nbytes + self.offsets.nbytes

    def wide(self) -> np.ndarray:
        t = (self.packed >> 8) if self.packed is not None else self.keys
        t = t.astype(np.uint64)
        gram = ((t >> np.uint64(16)) * 259 + ((t >> np.uint64(8)) & np.uint64(255))) * 259 + (t & np.uint64(255))
        offset = (self.packed & 255) if self.packed is not None else self.offsets
        return (gram << SHIFT) | (offset.astype(np.uint64) + np.uint64(self.base))

    def ranges(self, trigrams: np.ndarray):
        """``[lo, hi)`` of each query trigram (24-bit codes)."""
        if self.packed is not None:
            low = trigrams << 8
            return np.searchsorted(self.packed, low), np.searchsorted(self.packed, low | 255, side='right')
        return np.searchsorted(self.keys, trigrams), np.searchsorted(self.keys, trigrams, side='right')

    def pages_at(self, positions: np.ndarray) -> np.ndarray:
        offset = (self.packed[positions] & 255) if self.packed is not None else self.offsets[positions]
        return offset.astype(np.int64) + self.base


def compacted(arrays: list) -> list:
    """Merge sorted posting arrays while the newest is at least half its predecessor (never in place)."""
    while len(arrays) >= 2 and 2 * len(arrays[-1]) >= len(arrays[-2]):
        newer, older = arrays.pop(), arrays.pop()
        compact = isinstance(older, Posts)
        merged = np.concatenate((older.wide(), newer.wide())) if compact else np.concatenate((older, newer))
        merged.sort()
        arrays.append(Posts(merged) if compact else merged)
    return arrays


# ------------------------------------------------------------- the exact product
def partition(rows: int, threads: int):
    size, extra = divmod(rows, threads)
    at = 0
    for k in range(threads):
        end = at + size + (k < extra)
        yield at, end
        at = end


def window(parts: list, lo: int, hi: int) -> torch.Tensor:
    """Rows ``[lo, hi)`` of the flattened concatenation of ``parts``, gathered."""
    out, at = [], 0
    for part in parts:
        flat = part.reshape(-1, part.shape[-1])
        a, b = max(lo - at, 0), min(hi - at, len(flat))
        if a < b:
            out.append(flat[a:b])
        at += len(flat)
    return torch.cat(out)


def piecewise(parts: list, q: torch.Tensor, threads: int, partitioned: bool) -> torch.Tensor:
    """``torch.cat(parts) @ q`` computed piece by piece (``[sum m_i, 4]``).

    With ``partitioned`` every row is first computed by the path the product takes for complete
    groups of four rows (pieces split so that no thread's range ends inside a group); then the rows
    that the contiguous product computes with its remainder path (the last ``size % 4`` rows of each
    thread's range) are recomputed that way from a gathered window."""
    anchors, width = parts[0].shape[1:]
    total = sum(len(p) for p in parts)
    rows = total * anchors
    flat = parts[0].new_empty(rows)
    at = 0
    for part in parts:
        matrix = part.reshape(-1, width)
        m = len(part)
        head = m - m % threads if partitioned else m
        if head:
            torch.mv(matrix[:head * anchors], q, out=flat[at * anchors:(at + head) * anchors])
        if head < m:
            torch.mv(matrix[head * anchors:], q, out=flat[(at + head) * anchors:(at + m) * anchors])
        at += m
    if partitioned and rows > ROWS_PER_THREAD * threads:
        for a, b in partition(rows, threads):
            r = (b - a) % 4
            if r:
                flat[b - r:b] = torch.mv(window(parts, b - r - 4, b), q)[-r:]
    return flat.view(total, anchors)


class ExactProduct:
    """``bank @ q`` for a bank held in pieces, equal bit for bit to the product over the contiguous bank.

    The rule (``piecewise``) is checked against the real product for the running thread count and device
    before its first use; where it does not hold, the product is taken over a temporary contiguous copy
    of the pieces instead (exact by construction, and counted in ``materializations``)."""

    def __init__(self):
        self.modes: dict = {}
        self.materializations = 0
        self._lock = threading.Lock()

    def __call__(self, parts: list, q: torch.Tensor) -> torch.Tensor:
        if len(parts) == 1:
            return parts[0] @ q
        device = parts[0].device
        threads = torch.get_num_threads() if device.type == 'cpu' else 1
        mode = self.mode(threads, device, parts[0].shape[1:])
        if mode == 'contiguous':
            self.materializations += 1
            return torch.cat(parts) @ q
        return piecewise(parts, q, threads, mode == 'partitioned')

    def mode(self, threads: int, device: torch.device, shape=(4, 64)) -> str:
        key = (threads, device.type, tuple(shape))
        mode = self.modes.get(key)
        if mode is None:
            with self._lock:
                mode = self.modes.get(key) or self._calibrate(threads, device, tuple(shape))
                self.modes[key] = mode
        return mode

    @torch.no_grad()
    def _calibrate(self, threads: int, device: torch.device, shape) -> str:
        g = torch.Generator().manual_seed(1707)
        edge = ROWS_PER_THREAD * threads // shape[0]
        sizes = sorted({max(2, n) for n in (2, 3, 7, edge - 1, edge, edge + 1, edge + 2, edge + 3, 3 * edge + 1,
                                            257, 1000, 1023, 2050, 4099)})
        bank = F.normalize(torch.randn(sizes[-1], *shape, generator=g), dim=-1).to(device)
        queries = F.normalize(torch.randn(3, shape[-1], generator=g), dim=-1).to(device)
        for partitioned in ((False, True) if threads > 1 else (False,)):
            def holds(n):
                cuts = sorted({n // 3, n // 2, (5 * n) // 7} - {0, n})
                parts = [bank[a:b] for a, b in zip([0, *cuts], [*cuts, n])]
                return all(torch.equal(piecewise(parts, q, threads, partitioned), bank[:n] @ q) for q in queries)
            if all(holds(n) for n in sizes):
                return 'partitioned' if partitioned else 'pieces'
        return 'contiguous'


# ------------------------------------------------------------- segments
class Segment:
    """Address-bank rows of a run of pages: one reference encoding run. Appended segments own their
    postings; an admitted segment views its admission's tensor and its postings are the group's."""

    __slots__ = ('bank', 'bank_rows', 'group', 'offset', 'posts', 'start', 'admitted', 'owners', 'key', 'hasher',
                 'last2', '__weakref__')

    def __init__(self, bank, posts, start, last2, key, *, admitted: bool, hasher=None, group=None, offset=0):
        self.bank, self.group, self.offset, self.posts = bank, group, offset, posts
        self.bank_rows = None if admitted else Rows.wrap(bank)
        self.start, self.last2, self.key, self.hasher = start, last2, key, hasher
        self.admitted, self.owners = admitted, 0

    @property
    def length(self) -> int:
        return len(self.bank)

    def extend(self, rows, posts, last2, key, hasher) -> None:
        self.bank_rows, self.bank = Rows.extend(self.bank_rows, self.bank, rows)
        self.posts = compacted(self.posts + [posts])
        self.last2, self.key, self.hasher = last2, key, hasher

    def nbytes(self) -> int:
        return self.bank.numel() * self.bank.element_size() + sum(a.nbytes for a in self.posts)


class PostingGroup:
    """The postings of one group of admitted pages."""

    __slots__ = ('posts', 'start', 'length', 'owners', 'key', '__weakref__')

    def __init__(self, posts: np.ndarray, start: int, length: int, key: bytes):
        self.posts, self.start, self.length, self.key, self.owners = posts, start, length, key, 0


def _last2(pages: torch.Tensor) -> np.ndarray:
    return pages.reshape(-1)[-2:].numpy().astype(np.uint32)


class SegmentedBank:
    """What ``AddressProvider`` reads of its bank, over the evidence segments."""

    __slots__ = ('evidence', '_version')

    def __init__(self, evidence):
        self.evidence, self._version = evidence, 0

    def __len__(self) -> int:
        return self.evidence.count

    @property
    def device(self):
        return self.evidence.segments[0].bank.device

    def new_empty(self, shape):
        return self.evidence.segments[0].bank.new_empty(shape)

    def data_ptr(self) -> int:
        return id(self)

    def __matmul__(self, q: torch.Tensor) -> torch.Tensor:
        parts = self.evidence.parts()
        if not parts:
            return self.new_empty((0, self.evidence.segments[0].bank.shape[1]))
        return self.evidence.pool.product(parts, q)


class SegmentedIndex:
    """``Index.select`` over the segments' posting arrays, numbering the retained pages from zero.

    After an eviction the contiguous index is rebuilt from the retained pages, so trigrams reaching
    back across the eviction boundary disappear: the first retained page's own trigrams replace its
    postings."""

    __slots__ = ('evidence', '_head')

    def __init__(self, evidence):
        self.evidence, self._head = evidence, None

    def _first_page_grams(self) -> np.ndarray:
        origin = self.evidence.origin
        if self._head is None or self._head[0] != origin:
            page = self.evidence.carrier.gather_pages(0, 1).numpy().reshape(-1)
            self._head = origin, np.unique(grams(page.astype(np.uint32))).astype(np.uint64)
        return self._head[1]

    def arrays(self) -> list:
        e = self.evidence
        return [g.posts for g in e.groups] + [a for s in e.segments for a in s.posts]

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.arrays())

    def select(self, query: torch.Tensor, tail: torch.Tensor):
        need(query.dtype == torch.long and query.ndim == 2 and query.shape[0] == 1 and not tail.numel(),
             'query geometry')
        e = self.evidence
        live, origin = e.count, e.origin
        if not live:
            return torch.empty(0, dtype=torch.long), 0
        keys = np.unique(grams(query[0].numpy())).astype(np.uint64)
        lows, highs = keys << SHIFT, (keys + np.uint64(1)) << SHIFT
        trigrams = trigram24(keys) if e.pool.compact_postings else None
        index = np.arange(len(keys))
        pages, terms = [], []                      # one (page, key) pair per posting hit, per array
        counts = np.zeros(len(keys), np.int64)
        visits = 0
        for a in self.arrays():                    # disjoint pages; within one, a page's hits are in key order
            compact = isinstance(a, Posts)
            if compact:
                lo, hi = a.ranges(trigrams)
            else:
                lo, hi = np.searchsorted(a, lows), np.searchsorted(a, highs)
            lengths = hi - lo
            total = int(lengths.sum())
            if not total:
                continue
            visits += total
            positions = np.arange(total) + np.repeat(lo - (np.cumsum(lengths) - lengths), lengths)
            p = a.pages_at(positions) if compact else (a[positions] & MASK).astype(np.int64)
            k = np.repeat(index, lengths)
            if origin:
                keep = p > origin
                p, k = p[keep] - origin, k[keep]
            counts += np.bincount(k, minlength=len(keys))
            pages.append(p)
            terms.append(k)
        if origin:
            head = np.flatnonzero(np.isin(keys, self._first_page_grams()))
            counts[head] += 1
            visits += len(head)
            pages.append(np.zeros(len(head), np.int64))
            terms.append(head)
        if not pages:
            return torch.empty(0, dtype=torch.long), visits
        # The contiguous index adds log1p(live/n) to each page hit, key by key in key order; a page's hits
        # here are in key order too, and bincount adds them in sequence.
        present = np.flatnonzero(counts)
        weights = np.zeros(len(keys))
        weights[present] = [np.log1p(live / n) for n in counts[present].tolist()]
        p, k = np.concatenate(pages), np.concatenate(terms)
        scores = np.bincount(p, weights=weights[k], minlength=live)
        ids = np.flatnonzero(scores > 0)
        ids = ids[np.lexsort((ids, -scores[ids]))[:LIMIT]]
        return torch.from_numpy(np.sort(ids) * PAGE), visits


class SegmentedEvidence(ResidentEvidence):
    """``ResidentEvidence`` for a segmented context, computing what the contiguous one computes."""

    def __init__(self, pool, refiner, byte_weight, carrier, count: int):
        self.pool, self.refiner, self.carrier = pool, refiner, carrier
        self.pages = carrier.pages
        self.query = torch.zeros(1, 1, dtype=torch.long)
        self.view = ByteView(byte_weight, refiner.special)
        self.table = pool.address_table(refiner, byte_weight)
        self.segments: list = []
        self.groups: list = []             # postings of the admitted pages
        self.origin = 0                    # evicted pages before the first retained one
        self.count = 0
        self.index = SegmentedIndex(self)
        with torch.no_grad():
            prev2 = np.empty(0, np.uint32)
            for at in range(0, count, CHUNK * GROUP_SEGMENTS):
                pages = carrier.gather_pages(at, min(at + CHUNK * GROUP_SEGMENTS, count))
                prev2 = self._admit_group(pages, at, prev2)
        self.count = self.pages_encoded = count
        provider = IncrementalAddressProvider.__new__(IncrementalAddressProvider)
        provider.model = _AddressModel(refiner.addressing, self.view)
        provider.query, provider.read, provider.lexical = self._query, self._read, self._lexical
        provider.read_many = self._read_many
        provider.origin, provider.pinned_end, provider.end = 0, 0, count * PAGE
        provider.table, provider.bank = self.table, SegmentedBank(self)
        provider.ids = pool.ids(count, self.segments[0].bank.device)
        provider.builds, provider.calls = 1, 0
        provider.stamp = provider._stamp()
        self.provider = provider

    # ------------------------------------------------------------- provider callbacks
    def _query(self):
        return self.query

    def _read_many(self, ids: torch.Tensor):
        def read(pos):
            # each row of pos is one page's window: the last bytes of the page before it (clamped to the
            # first page, and masked by the caller), then the page
            positions = pos.numpy()
            before = self.carrier.page_rows(positions[:, 0] // PAGE)
            page = self.carrier.page_rows(positions[:, OVERLAP] // PAGE)
            found = np.concatenate((before[:, PAGE - OVERLAP:], page), 1)
            if ids.numel() and ids[0] == 0:
                found[0, :OVERLAP] = page[0, 0]          # the clamped position itself
            return torch.from_numpy(found.astype(np.int64))
        return gather_pages(ids, self.provider.end, read)

    def parts(self) -> list:
        """The retained bank rows as contiguous pieces (adjacent views of one tensor joined)."""
        runs: list = []                               # [tensor, first row, end]
        for segment in self.segments:
            lo = max(0, self.origin - segment.start)
            if lo >= segment.length:
                continue
            if segment.group is None:
                runs.append([segment.bank, lo, segment.length])
                continue
            first, end = segment.offset + lo, segment.offset + segment.length
            if runs and runs[-1][0] is segment.group and runs[-1][2] == first:
                runs[-1][2] = end
            else:
                runs.append([segment.group, first, end])
        return [t if (a == 0 and b == len(t)) else t[a:b] for t, a, b in runs]

    # ------------------------------------------------------------- segments
    @staticmethod
    def _hold(segment):
        segment.owners += 1
        return segment

    def _encode(self, pages: torch.Tensor) -> torch.Tensor:
        return self.refiner.addressing.encode_pages(pages.reshape(1, -1).long(), self.table)

    def _admit_group(self, pages: torch.Tensor, start: int, prev2: np.ndarray) -> np.ndarray:
        """The reference's build of one group of admitted pages (chunk by chunk, so every row is computed
        in the reference's own batch): chunks no context holds yet are encoded into one tensor."""
        pool, weights = self.pool, self.pool._weights()
        key = hashlib.sha256(repr((b'postings', *weights, start, prev2.tolist())).encode())
        feed(key, pages)
        key = key.digest()
        group = pool._lookup(pool.group_store, key, lambda: PostingGroup(pool.posts(pages.numpy(), prev2, start),
                                                                          start, len(pages), key))
        self.groups.append(self._hold(group))
        chunks = []                       # (pages, first page, prev2, key, shared segment or None)
        for at in range(0, len(pages), CHUNK):
            part = pages[at:at + CHUNK]
            digest = hashlib.sha256(repr((b'admitted', *weights, start + at, prev2.tolist())).encode())
            feed(digest, part)
            chunks.append((part, start + at, prev2, digest.digest(),
                           pool.peek(pool.segment_store, digest.digest())))
            prev2 = _last2(part)
        missing = [c for c in chunks if c[4] is None]
        rows = None
        if missing:                        # full chunks (the admission's last may be partial): same batches
            rows = self._encode(torch.cat([c[0] for c in missing]))
        offset = 0
        for part, first, _, key, shared in chunks:
            if shared is None:
                shared = Segment(rows[offset:offset + len(part)], [], first, _last2(part), key, admitted=True,
                                 group=rows, offset=offset)
                offset += len(part)
                pool.register(pool.segment_store, key, shared)
                pool.misses += 1
            else:
                pool.hits += 1
            self.segments.append(self._hold(shared))
        return prev2

    def _segment(self, pages: torch.Tensor, start: int, prev2: np.ndarray) -> Segment:
        hasher = hashlib.sha256(repr((b'segment', *self.pool._weights(), start, prev2.tolist())).encode())
        feed(hasher, pages)
        key = hasher.digest()

        def build():
            return Segment(self._encode(pages), [self.pool.posts(pages.numpy(), prev2, start)], start,
                           _last2(pages), key, admitted=False, hasher=hasher)
        return self.pool._lookup(self.pool.segment_store, key, build)

    def _append(self, pages: torch.Tensor) -> None:
        """Encode one appended batch: into the owned tip segment, or as a segment of its own."""
        tip = self.segments[-1]
        if not tip.admitted:
            hasher = tip.hasher.copy()
            feed(hasher, pages)
            found = self.pool.peek(self.pool.segment_store, hasher.digest())
            if found is not None and found is not tip:
                tip.owners -= 1
                self.segments[-1] = self._hold(found)
                return
            if tip.owners == 1:
                self.pool.forget(self.pool.segment_store, tip.key, tip)
                posts = self.pool.posts(pages.numpy(), tip.last2, tip.start + tip.length)
                tip.extend(self._encode(pages), posts, _last2(pages), hasher.digest(), hasher)
                self.pool.register(self.pool.segment_store, tip.key, tip)
                return
        self.segments.append(self._hold(self._segment(pages, tip.start + tip.length, tip.last2)))

    def _compact(self) -> None:
        """As the carrier's appended blocks: merge the last two appended segments while geometric."""
        while len(self.segments) >= 2 and not self.segments[-2].admitted and not self.segments[-1].admitted \
                and 2 * self.segments[-1].length >= self.segments[-2].length:
            older, newer = self.segments[-2], self.segments[-1]
            key = hashlib.sha256(b'merge' + older.key + newer.key).digest()

            def build(older=older, newer=newer, key=key):
                return Segment(torch.cat((older.bank, newer.bank)), compacted(older.posts + newer.posts),
                               older.start, newer.last2, key, admitted=False, hasher=hashlib.sha256(key))
            merged = self.pool._lookup(self.pool.segment_store, key, build)
            older.owners -= 1
            newer.owners -= 1
            self.segments[-2:] = [self._hold(merged)]

    def _refresh(self) -> None:
        provider = self.provider
        provider.ids = self.pool.ids(self.count, self.segments[0].bank.device)
        provider.end = self.count * PAGE
        provider.bank._version += 1
        provider.stamp = provider._stamp()

    # ------------------------------------------------------------- the session's operations
    def extend(self, pages) -> int:
        """``pages`` is the carrier's page view; only rows past ``count`` are encoded (as one batch)."""
        new = pages[self.count:]
        self.pages = pages
        if len(new):
            with torch.no_grad():
                self._append(new)
                self._compact()
            self.count += len(new)
            self.pages_encoded += len(new)
            self._refresh()
        return len(new)

    def evict(self, pages, count: int) -> None:
        self.pages = pages
        self.origin += count
        self.count = len(pages)
        while len(self.segments) > 1 and self.segments[0].start + self.segments[0].length <= self.origin:
            self.segments.pop(0).owners -= 1
        while self.groups and self.groups[0].start + self.groups[0].length <= self.origin:
            self.groups.pop(0).owners -= 1
        self._refresh()

    def fork(self, carrier) -> 'SegmentedEvidence':
        """The same evidence over a forked context: shared segments, its own query, index and provider."""
        child = SegmentedEvidence.__new__(SegmentedEvidence)
        child.__dict__.update(self.__dict__)
        child.carrier, child.pages = carrier, carrier.pages
        child.query = self.query.clone()
        child.segments = [child._hold(s) for s in self.segments]
        child.groups = [child._hold(g) for g in self.groups]
        child.index = SegmentedIndex(child)
        provider = copy.copy(self.provider)
        provider.query, provider.read, provider.lexical = child._query, child._read, child._lexical
        provider.read_many, provider.bank = child._read_many, SegmentedBank(child)
        provider.stamp = provider._stamp()
        child.provider = provider
        return child

    def close(self) -> None:
        for held in (*self.segments, *self.groups):
            held.owners -= 1
        self.segments, self.groups = [], []
        # break the back-references (index and provider to the evidence, pages view to the carrier), so
        # reference counting reclaims everything at once
        self.provider = self.carrier = self.index = self.pages = None
