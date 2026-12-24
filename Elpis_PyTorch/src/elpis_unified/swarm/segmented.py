"""Persistent segmented resident context: drones share immutable blocks and own only what they add.

A context is a chain of ``Block`` objects. Admission splits the pages into blocks
of ``BLOCK_PAGES`` pages; identical admissions share all of them, and different
admissions share every block whose bytes and page keys are equal. The keys of a
new admission are encoded in the batch the contiguous carrier uses (a page's key
can differ in its last bits with the batch it is encoded in, depending on the
thread count), so a shared block is taken only when its rows are exactly the
admission's own. Cue lookup over the admitted pages uses one directory per
``GROUP_BLOCKS`` blocks, shared by content, so a context never holds a private
directory that grows with its admitted prefix. Appends extend a block owned by
the appending drone; a block referenced by more than one context is never
modified. Eviction advances an origin (nothing is copied) and releases fully
evicted blocks.

Read semantics are the corrected contiguous carrier's exactly: the candidates of
a cue come in the order its directory gives (the admission sort, then appended
pages in page order; after an eviction, the re-sort of the retained pages), and
the same candidate matrix goes into the same product. An order is stored only
for cues that occur more than once; otherwise it is implied.
"""
from __future__ import annotations

import bisect
import hashlib
import weakref

import numpy as np
import torch
from torch import nn

from ooda_dev.carrier import CANDIDATE_CAP, CAPACITY, KEY_BYTES, PAGE, PENDING_SEAL_LIMIT, CarrierError

from ..carrier import CorrectedCarrier, harp_digest
from .context import ContextPool, Rows, digest

BLOCK_PAGES = 512          # sharing granularity of admitted pages and keys
GROUP_BLOCKS = 8           # admitted blocks covered by one cue directory
ADMISSIONS_KEPT = 256      # admissions remembered for reuse (as weak references to their blocks)


class Block:
    """Pages and page keys. Admitted blocks are immutable; appended blocks also keep their cues (in page
    order) and grow in place while a single context owns them."""

    __slots__ = ('pages', 'page_rows', 'keys', 'key_rows', 'cues', 'cue_rows', 'admitted', 'owners', 'key',
                 'hasher', '__weakref__')

    def __init__(self, pages: torch.Tensor, keys: torch.Tensor, key: bytes, *, admitted: bool, hasher=None):
        self.pages, self.keys, self.key = pages, keys, key
        self.page_rows, self.key_rows = Rows.wrap(pages), Rows.wrap(keys)
        self.admitted, self.owners, self.hasher = admitted, 0, hasher
        self.cues = self.cue_rows = None
        if not admitted:
            cues = CorrectedCarrier.cue(pages)
            self.cues, self.cue_rows = cues, Rows.wrap(cues)

    @property
    def length(self) -> int:
        return len(self.pages)

    def extend(self, pages: torch.Tensor, keys: torch.Tensor, key: bytes, hasher) -> None:
        self.page_rows, self.pages = Rows.extend(self.page_rows, self.pages, pages)
        self.key_rows, self.keys = Rows.extend(self.key_rows, self.keys, keys)
        self.cue_rows, self.cues = Rows.extend(self.cue_rows, self.cues, CorrectedCarrier.cue(pages))
        self.key, self.hasher = key, hasher

    def matches(self, cue: int) -> np.ndarray:
        """Local ids of appended pages with this cue, in page order."""
        return np.flatnonzero(self.cues.numpy() == cue)

    def tensors(self) -> list:
        return [t for t in (self.pages, self.keys, self.cues) if t is not None]


class Directory:
    """Sorted cues of a group of admitted blocks (as the contiguous carrier's ``cues`` and ``order``)."""

    __slots__ = ('cues', 'ids', 'key', '__weakref__')

    def __init__(self, blocks: list, key: bytes):
        cues = torch.cat([CorrectedCarrier.cue(b.pages) for b in blocks]).numpy()
        order = np.argsort(cues, kind='stable')
        self.cues, self.ids, self.key = cues[order], order, key

    def matches(self, cue: int) -> np.ndarray:
        lo, hi = np.searchsorted(self.cues, cue, 'left'), np.searchsorted(self.cues, cue, 'right')
        return self.ids[lo:hi]


class SegmentPool(ContextPool):
    """Content-addressed blocks, directories and evidence segments of one tower's drones."""

    def __init__(self, tower, *, share: bool = True, block_pages: int = BLOCK_PAGES,
                 group_blocks: int = GROUP_BLOCKS, compact_postings: bool = False):
        super().__init__(tower, share=share)
        self.compact_postings = compact_postings
        if block_pages <= 0 or group_blocks <= 0:
            raise ValueError('block geometry')
        self.block_pages, self.group_blocks = block_pages, group_blocks
        from .segmented_evidence import ExactProduct
        self.product = ExactProduct()
        self.blocks_store = weakref.WeakValueDictionary()
        self.directory_store = weakref.WeakValueDictionary()
        self.segment_store = weakref.WeakValueDictionary()      # evidence segments (segmented_evidence)
        self.group_store = weakref.WeakValueDictionary()        # evidence posting groups
        self._admissions: dict = {}                             # admission digest -> (block refs, overlay)

    def peek(self, store, key):
        with self._lock:
            return store.get(key) if self.share else None

    def register(self, store, key, value) -> None:
        if self.share:
            with self._lock:
                store.setdefault(key, value)

    def forget(self, store, key, value) -> None:
        """``value`` is about to change: it must no longer be found under its old content."""
        with self._lock:
            if store.get(key) is value:
                del store[key]

    def appended_hasher(self):
        return hashlib.sha256(repr((b'appended', *self._weights())).encode())

    def admission(self, carrier, harp, pages: torch.Tensor):
        """``(blocks, overlay)`` of an admission: ``overlay`` maps the cues admitted more than once to
        their page ids in the reference's sort order."""
        weights = self._weights()
        key = digest(b'admission', weights, pages)
        with self._lock:
            entry = self._admissions.get(key) if self.share else None
            if entry is not None:
                blocks = [ref() for ref in entry[0]]
                if all(b is not None for b in blocks):
                    self.hits += 1
                    return blocks, entry[1]
            self.misses += 1
            device, dtype = harp.embed.weight.device, harp.embed.weight.dtype
            rows = carrier._encode_keys(harp, pages.to(device), dtype)        # the reference's batch
            blocks = []
            for at in range(0, len(pages), self.block_pages):
                part, part_rows = pages[at:at + self.block_pages], rows[at:at + self.block_pages]
                block_key = digest(b'block', weights, part)
                block = self.blocks_store.get(block_key) if self.share else None
                if block is None or not torch.equal(block.keys, part_rows):
                    known = block is not None
                    block = Block(part.clone(), part_rows.clone(), block_key, admitted=True)
                    if self.share and not known:
                        self.blocks_store[block_key] = block
                blocks.append(block)
            cues, order = CorrectedCarrier.cue(pages).sort()
            overlay = duplicates(cues.numpy(), order.numpy())
            if self.share:
                if len(self._admissions) >= ADMISSIONS_KEPT:
                    self._admissions.pop(next(iter(self._admissions)))
                self._admissions[key] = tuple(weakref.ref(b) for b in blocks), overlay
            return blocks, overlay

    def carrier(self):
        return SegmentedCarrier(self)

    def directories(self, blocks: list, pages: int) -> list:
        """``(directory, first page, end)`` per group of blocks."""
        size, group = self.block_pages, self.group_blocks
        out = []
        for g in range(0, len(blocks), group):
            members = blocks[g:g + group]
            key = digest(b'directory', self._weights(), *[b.key for b in members])
            directory = self._lookup(self.directory_store, key, lambda m=members, k=key: Directory(m, k))
            out.append((directory, g * size, min((g + group) * size, pages)))
        return out

    def evidence(self, refiner, byte_weight, source):
        from .segmented_evidence import SegmentedEvidence
        count, carrier = source
        return SegmentedEvidence(self, refiner, byte_weight, carrier, count)

    def posts(self, pages, prev2, first: int):
        """Postings of ``pages`` in this pool's layout."""
        from .segmented_evidence import Posts, postings
        wide = postings(pages, prev2, first)
        return Posts(wide) if self.compact_postings else wide

    def note(self) -> dict:
        report = super().note()
        report.update({'blocks': len(self.blocks_store), 'directories': len(self.directory_store),
                       'evidence_segments': len(self.segment_store), 'posting_groups': len(self.group_store)})
        return report


class PagesView:
    """``carrier.pages`` of a segmented context: its length without materializing, page slices on demand."""

    __slots__ = ('carrier',)

    def __init__(self, carrier):
        self.carrier = carrier

    def __len__(self) -> int:
        return self.carrier.length

    def numel(self) -> int:
        return self.carrier.length * PAGE

    def __getitem__(self, item) -> torch.Tensor:
        if not (isinstance(item, slice) and item.step in (None, 1)):
            raise TypeError('a segmented context yields contiguous page ranges only')
        lo, hi, _ = item.indices(self.carrier.length)
        return self.carrier.gather_pages(lo, hi)

    @property
    def device(self):
        return torch.device('cpu')


class SegmentedCarrier(CorrectedCarrier):
    """The corrected carrier over shared blocks; checks and counters are the contiguous carrier's."""

    def __init__(self, pool: SegmentPool):
        nn.Module.__init__(self)                  # no contiguous buffers
        self.pool = pool
        self.pages = self.codes = None
        self.blocks: list = []
        self.starts: list = []                    # absolute page id of each block's first page
        self.directories: list = []               # (directory, first page, end) over admitted pages
        self.origin = 0                           # absolute id of the first retained page
        self.length = 0                           # retained pages
        self.pending = 0                          # appended pages not yet sealed
        self.admission_order = None               # {cue: absolute ids} for cues admitted more than once
        self.eviction_order = None                # ({cue: absolute ids}, covered) after an eviction
        self.generation = self.publications = self.reads = self.context_revision = 0
        self.address_epoch = self.appends = self.seals = self.evictions = 0
        self._tail = bytearray()
        self._stamp, self._authority_generation = None, -1
        self._first_ref = self._last_ref = self._first_expect = self._last_expect = None

    # ------------------------------------------------------------- structure
    @property
    def _pending_pages(self):
        return range(self.length - self.pending, self.length)

    @property
    def _pending_cues(self):
        return self.cue(self.gather_pages(self.length - self.pending, self.length)).tolist()

    def _hold(self, value):
        value.owners += 1
        return value

    def _release_all(self) -> None:
        for block in self.blocks:
            block.owners -= 1

    def _appended(self):
        return [(b, s) for b, s in zip(self.blocks, self.starts) if not b.admitted]

    def views(self, field: str) -> list:
        """Retained rows of ``pages`` or ``keys``, block by block in logical order."""
        out = []
        for block, start in zip(self.blocks, self.starts):
            lo = max(0, self.origin - start)
            if lo < block.length:
                out.append(getattr(block, field)[lo:])
        return out

    def gather_pages(self, lo: int, hi: int) -> torch.Tensor:
        """Logical pages ``[lo, hi)`` as one tensor (a copy)."""
        parts, at = [], 0
        for view in self.views('pages'):
            a, b = max(lo - at, 0), min(hi - at, len(view))
            if a < b:
                parts.append(view[a:b])
            at += len(view)
        return torch.cat(parts) if parts else torch.empty((0, PAGE), dtype=torch.uint8)

    def page_rows(self, logical: np.ndarray) -> np.ndarray:
        """Page bytes ``[n, 32]`` of logical page ids (at most a few dozen at a time)."""
        out = np.empty((len(logical), PAGE), np.uint8)
        starts, arrays = self.starts, {}
        for i, at in enumerate((logical + self.origin).tolist()):
            block = bisect.bisect_right(starts, at) - 1
            rows = arrays.get(block)
            if rows is None:
                rows = arrays[block] = self.blocks[block].pages.numpy()
            out[i] = rows[at - starts[block]]
        return out

    def gather(self, field: str, logical: np.ndarray) -> torch.Tensor:
        """Rows of ``pages`` or ``keys`` for logical page ids, in the order given."""
        absolute = np.asarray(logical, dtype=np.int64) + self.origin
        which = np.searchsorted(np.asarray(self.starts, dtype=np.int64), absolute, 'right') - 1
        blocks = np.unique(which).tolist()
        sample = getattr(self.blocks[blocks[0]], field)
        if len(blocks) == 1:
            return sample.index_select(0, torch.from_numpy(absolute - self.starts[blocks[0]]).to(sample.device))
        out = sample.new_empty((len(absolute), *sample.shape[1:]))
        for b in blocks:
            view = getattr(self.blocks[b], field)
            here = np.flatnonzero(which == b)
            local = torch.from_numpy(absolute[here] - self.starts[b]).to(view.device)
            out[torch.from_numpy(here).to(view.device)] = view.index_select(0, local)
        return out

    def candidates(self, cue: int) -> np.ndarray:
        """Logical ids matching ``cue``, in the reference directory's candidate order."""
        appended = [block.matches(cue) + start for block, start in self._appended()]
        if self.eviction_order is not None and cue in self.eviction_order[0]:
            order, covered = self.eviction_order
            parts = [order[cue], *(p[p >= covered] for p in appended)]
        elif self.admission_order is not None and cue in self.admission_order:
            parts = [self.admission_order[cue], *appended]
        else:
            parts = [d.matches(cue) + first for d, first, _ in self.directories] + appended
        absolute = np.concatenate(parts) if parts else np.empty(0, np.int64)
        return absolute[absolute >= self.origin] - self.origin

    # ------------------------------------------------------------- admission
    @torch.no_grad()
    def admit(self, harp, pages, *, authority=None):
        if self.pages is not None:
            raise CarrierError('explicit retirement required')
        if pages.dtype != torch.uint8 or pages.ndim != 2 or pages.shape[1] != PAGE or not 0 < pages.numel() <= CAPACITY:
            raise ValueError('capacity/shape')
        if harp.training:
            raise CarrierError('eval only')
        pool, stamp = self.pool, self.stamp(harp)
        blocks, overlay = pool.admission(self, harp, pages)
        directories = pool.directories(blocks, len(pages))
        if stamp != self.stamp(harp):
            raise CarrierError('weight change during admission')
        self.blocks = [self._hold(b) for b in blocks]
        self.starts = list(range(0, len(pages), pool.block_pages))
        self.directories = directories
        self.origin, self.length, self.pending = 0, len(pages), 0
        self.admission_order, self.eviction_order = overlay, None
        self._publish(harp, stamp, authority)
        self.publications += 1
        self.context_revision += 1
        return self.generation

    def _publish(self, harp, stamp, authority) -> None:
        self.pages = PagesView(self)
        self.codes = self.pool.codes(harp)
        self._tail = bytearray()
        self._stamp = stamp
        self._authority_generation = authority.generation if authority is not None else 0
        self._pin_spot(harp)
        self.generation += 1

    # ------------------------------------------------------------- append
    @torch.no_grad()
    def append(self, harp, pages):
        if self.pages is None:
            raise CarrierError('no resident context; admit first')
        if pages.dtype != torch.uint8 or pages.ndim != 2 or pages.shape[1] != PAGE or pages.numel() == 0:
            raise ValueError('append geometry')
        if self.length + self.pending + pages.shape[0] > CAPACITY // PAGE:
            raise CarrierError('capacity exceeded')
        if self.pending + pages.shape[0] > PENDING_SEAL_LIMIT:
            raise CarrierError(f'pending directory bounded at {PENDING_SEAL_LIMIT} pages; seal explicitly')
        if harp.training:
            raise CarrierError('eval only')
        pages = pages.clone()
        tip = self.blocks[-1]
        if not tip.admitted:
            hasher = tip.hasher.copy()
            feed(hasher, pages)
            found = self.pool.peek(self.pool.blocks_store, hasher.digest())
            if found is not None and found is not tip:          # another context already holds tip+pages
                tip.owners -= 1
                self.blocks[-1] = self._hold(found)
            elif tip.owners == 1:
                self.pool.forget(self.pool.blocks_store, tip.key, tip)
                keys = self._encode_keys(harp, pages.to(tip.keys.device), tip.keys.dtype)
                tip.extend(pages, keys, hasher.digest(), hasher)
                self.pool.register(self.pool.blocks_store, tip.key, tip)
            else:
                self._append_block(harp, pages)
        else:
            self._append_block(harp, pages)
        self.length += len(pages)
        self.pending += len(pages)
        self.appends += 1
        self.context_revision += 1
        self._compact()
        return self.length

    def _append_block(self, harp, pages: torch.Tensor) -> None:
        tip = self.blocks[-1]
        hasher = self.pool.appended_hasher()
        feed(hasher, pages)
        key = hasher.digest()

        def build():
            keys = self._encode_keys(harp, pages.to(tip.keys.device), tip.keys.dtype)
            return Block(pages, keys, key, admitted=False, hasher=hasher)
        start = self.starts[-1] + tip.length
        self.blocks.append(self._hold(self.pool._lookup(self.pool.blocks_store, key, build)))
        self.starts.append(start)

    def _compact(self) -> None:
        """Keep the appended blocks geometric: merge the last two while the newer is at least half the older.
        Each merge copies at most three times the newer block, so copying stays proportional to what the
        context appended since the older block was made; admitted blocks are never merged."""
        while len(self.blocks) >= 2 and not self.blocks[-2].admitted and not self.blocks[-1].admitted \
                and 2 * self.blocks[-1].length >= self.blocks[-2].length:
            older, newer = self.blocks[-2], self.blocks[-1]
            key = hashlib.sha256(b'merge' + older.key + newer.key).digest()
            hasher = hashlib.sha256(key)

            def build(older=older, newer=newer, key=key, hasher=hasher):
                return Block(torch.cat((older.pages, newer.pages)), torch.cat((older.keys, newer.keys)), key,
                             admitted=False, hasher=hasher)
            merged = self.pool._lookup(self.pool.blocks_store, key, build)
            older.owners -= 1
            newer.owners -= 1
            self.blocks[-2:] = [self._hold(merged)]
            self.starts.pop()

    # ------------------------------------------------------------- seal / evict
    @torch.no_grad()
    def seal(self, harp=None):
        """Appended pages already follow the admitted ones in candidate order, as after a corrected seal."""
        if self.pages is None:
            raise CarrierError('no resident context')
        if not self.pending:
            return 0
        self.pending = 0
        self.seals += 1
        self.context_revision += 1
        return self.length

    @torch.no_grad()
    def evict_oldest(self, count):
        if self.pages is None:
            raise CarrierError('no resident context')
        if type(count) is not int or count < 0:
            raise ValueError('eviction count')
        if count == 0:
            return 0
        if self.pending:
            raise CarrierError('seal pending appends before eviction')
        if count > self.length:
            raise CarrierError('eviction exceeds context')
        self.origin += count
        self.length -= count
        self.eviction_order = self._resorted()
        while len(self.blocks) > 1 and self.starts[0] + self.blocks[0].length <= self.origin:
            self.blocks.pop(0).owners -= 1
            self.starts.pop(0)
        self.directories = [d for d in self.directories if d[2] > self.origin]
        self.evictions += 1
        self.context_revision += 1
        self.address_epoch += 1
        return self.length

    def _resorted(self):
        """The contiguous carrier re-sorts the retained pages; keep its order only for the cues where it
        differs from the order the chain already implies."""
        cues = torch.cat([CorrectedCarrier.cue(b.pages) for b in self.blocks])[self.origin - self.starts[0]:]
        if not len(cues):
            return None
        values, order = cues.sort()                          # the reference's own call on the same values
        reference = duplicates(values.numpy(), order.numpy())
        if reference is None:
            return None
        self.eviction_order = None
        keep = {cue: ids + self.origin for cue, ids in reference.items()
                if not np.array_equal(self.candidates(cue), ids)}
        return (keep, self.origin + len(cues)) if keep else None

    # ------------------------------------------------------------- readout
    @torch.no_grad()
    def read(self, harp, prefix, pooled, *, generation, requested, cursor=24, authority=None):
        if requested is not True:
            raise CarrierError('unrequested Observe')
        if self.pages is None:
            raise CarrierError('no resident context')
        if generation != self.generation:
            raise CarrierError('stale generation')
        if authority is not None and authority.generation != self._authority_generation:
            raise CarrierError('carrier stale: weight generation advanced; re-admit')
        self._spot_check(harp)
        if harp.training:
            raise CarrierError('eval only')
        if prefix.shape != (KEY_BYTES,) or prefix.dtype != torch.uint8 or pooled.shape != (1, 128) \
                or not KEY_BYTES <= cursor < PAGE:
            raise ValueError('request geometry')
        cue = int(self.cue(prefix))
        q = harp.project_query(pooled)
        cand = self.candidates(cue)
        if not 0 < len(cand) <= CANDIDATE_CAP:
            raise LookupError('candidate bound')
        # one candidate needs no scoring: the argmax over it is that page
        sel = int(cand[0] if len(cand) == 1 else cand[int((self.gather('keys', cand) @ q[0]).argmax())])
        absolute = sel + self.origin
        block = bisect.bisect_right(self.starts, absolute) - 1
        code = self.codes[self.blocks[block].pages[absolute - self.starts[block], cursor].long()][None]
        self.reads += 1
        return sel, code.clone()

    @torch.no_grad()
    def read_bounded(self, harp, prefix, pooled, *, generation, requested, cursor=24, authority=None, limit: int):
        """The contiguous ``read_bounded`` over shared blocks."""
        self.check_read(harp, prefix, pooled, generation, requested, cursor, authority)
        cand = self.candidates(int(self.cue(prefix)))
        if not 0 < len(cand) <= limit:
            raise LookupError('candidate bound')
        q = harp.project_query(pooled)
        sel = int(cand[0] if len(cand) == 1 else cand[int((self.gather('keys', cand) @ q[0]).argmax())])
        absolute = sel + self.origin
        block = bisect.bisect_right(self.starts, absolute) - 1
        code = self.codes[self.blocks[block].pages[absolute - self.starts[block], cursor].long()][None]
        self.reads += 1
        return sel, code.clone()

    # ------------------------------------------------------------- lifecycle
    @torch.no_grad()
    def retire(self):
        self._release_all()
        self.blocks, self.starts, self.directories = [], [], []
        self.origin = self.length = self.pending = 0
        self.admission_order = self.eviction_order = None
        self.pages = self.codes = None
        self._stamp = None
        self._tail = bytearray()
        self._first_ref = self._last_ref = None
        self.generation += 1
        self.context_revision += 1
        self.address_epoch += 1

    FORKED = ('codes', 'origin', 'length', 'pending', 'admission_order', 'eviction_order', 'generation',
              'publications', 'reads', 'context_revision', 'address_epoch', 'appends', 'seals', 'evictions',
              '_stamp', '_authority_generation', '_first_ref', '_last_ref', '_first_expect', '_last_expect')

    def fork(self) -> 'SegmentedCarrier':
        """A second context over the same blocks: only the chain is copied, and both sides see every
        shared block as immutable from now on."""
        if self.pages is None:
            raise CarrierError('no resident context')
        child = SegmentedCarrier(self.pool)
        for name in self.FORKED:
            setattr(child, name, getattr(self, name))
        child.blocks = [child._hold(b) for b in self.blocks]
        child.starts, child.directories = list(self.starts), list(self.directories)
        child._tail = bytearray(self._tail)
        child.pages = PagesView(child)
        return child

    def evidence_source(self):
        return self.length, self

    def note(self):
        size = 0 if self.pages is None else self.length
        return {'generation': self.generation, 'publications': self.publications, 'reads': self.reads,
                'context_revision': self.context_revision, 'address_epoch': self.address_epoch,
                'appends': self.appends, 'seals': self.seals, 'evictions': self.evictions, 'resident_pages': size,
                'resident_bytes': size * PAGE, 'pending_pages': self.pending, 'tail_bytes': len(self._tail),
                'blocks': len(self.blocks),
                'buffer_bytes': sum(t.numel() * t.element_size() for b in self.blocks for t in b.tensors())
                + sum(d.cues.nbytes + d.ids.nbytes for d, _, _ in self.directories)
                + (0 if self.codes is None else self.codes.numel() * self.codes.element_size())}

    # ------------------------------------------------------------- the contiguous form (tests, snapshots)
    def directory(self):
        """``(cues, order)`` of the sealed pages as the contiguous carrier holds them."""
        sealed = self.length - self.pending
        values, index = CorrectedCarrier.cue(self.gather_pages(0, sealed)).sort(stable=True)
        order = index.clone()
        for cue in np.unique(values.numpy()[1:][values.numpy()[1:] == values.numpy()[:-1]]).tolist():
            ids = self.candidates(int(cue))
            ids = ids[ids < sealed]
            lo = int(torch.searchsorted(values, torch.tensor(int(cue))))
            order[lo:lo + len(ids)] = torch.from_numpy(ids.copy())
        return values, order

    def materialize(self) -> dict:
        """The retained context as contiguous tensors (a copy, not used by execution)."""
        cues, order = self.directory()
        keys = self.views('keys')
        return {'pages': self.gather_pages(0, self.length),
                'keys': torch.cat(keys) if keys else self.blocks[0].keys[:0], 'cues': cues, 'order': order,
                'codes': self.codes}

    def snapshot(self, harp) -> dict:
        """The contiguous carrier's snapshot format."""
        if self.pages is None:
            raise CarrierError('no resident context')
        data = self.materialize()
        sealed = self.length - self.pending
        return {'version': 1, 'harp': harp_digest(harp), 'pages': data['pages'].clone(),
                'keys': data['keys'].detach().cpu().clone(), 'cues': data['cues'], 'order': data['order'],
                'tail': bytes(self._tail), 'pending_cues': self.cue(self.gather_pages(sealed, self.length)).tolist(),
                'pending_pages': list(range(sealed, self.length)),
                **{name: getattr(self, name) for name in self.COUNTERS}}

    @torch.no_grad()
    def restore(self, harp, state: dict, *, authority=None) -> int:
        """Publish a snapshot (of either carrier) as immutable blocks, keys as recorded."""
        if self.pages is not None:
            raise CarrierError('explicit retirement required')
        if harp.training:
            raise CarrierError('eval only')
        if state.get('version') != 1:
            raise CarrierError('unknown snapshot version')
        if state['harp'] != harp_digest(harp):
            raise CarrierError('snapshot belongs to different weights')
        pool, size = self.pool, self.pool.block_pages
        device, dtype = harp.embed.weight.device, harp.embed.weight.dtype
        pages, keys = state['pages'], state['keys'].to(device=device, dtype=dtype)
        stamp = self.stamp(harp)
        blocks = []
        for at in range(0, len(pages), size):
            part, k = pages[at:at + size].clone(), keys[at:at + size].clone()
            key = digest(b'restored', pool._weights(), part, k)
            blocks.append(pool._lookup(pool.blocks_store, key, lambda p=part, k=k, key=key:
                                       Block(p, k, key, admitted=True)))
        directories = pool.directories(blocks, len(pages))
        order: dict = {}
        for cue, position in zip(state['cues'].tolist(), state['order'].tolist()):
            order.setdefault(cue, []).append(position)
        for cue, position in zip(state['pending_cues'], state['pending_pages']):
            order.setdefault(cue, []).append(position)
        self.blocks = [self._hold(b) for b in blocks]
        self.starts, self.directories = list(range(0, len(pages), size)), directories
        self.origin, self.length, self.pending = 0, len(pages), len(state['pending_pages'])
        self.admission_order = {c: np.asarray(v, np.int64) for c, v in order.items() if len(v) > 1} or None
        self.eviction_order = None
        self._publish(harp, stamp, authority)
        self._tail = bytearray(state['tail'])
        for name in self.COUNTERS:
            setattr(self, name, state[name])
        return self.generation


def feed(hasher, pages: torch.Tensor) -> None:
    """Hash one encoding batch: its size and bytes (rows are a function of both)."""
    hasher.update(len(pages).to_bytes(8, 'little'))
    hasher.update(pages.contiguous().numpy().tobytes())


def duplicates(sorted_cues: np.ndarray, order: np.ndarray) -> dict | None:
    """``{cue: ids in sorted order}`` for cue values occurring more than once, or None."""
    repeated = np.flatnonzero(sorted_cues[1:] == sorted_cues[:-1])
    if not len(repeated):
        return None
    out = {}
    for value in np.unique(sorted_cues[repeated]).tolist():
        lo, hi = np.searchsorted(sorted_cues, value, 'left'), np.searchsorted(sorted_cues, value, 'right')
        out[int(value)] = order[lo:hi].copy()
    return out
