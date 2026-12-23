"""Shared resident context: identical content is encoded once and held once.

The predecessor carrier and the APRA evidence bank are functions of the weights
and the resident bytes, so drones whose contexts are identical can hold the same
tensors. Every predecessor operation that changes a context builds new tensors
(concatenate, slice and clone, sort), so sharing is copy-on-write by
construction; the only in-place write fills spare capacity of an append buffer,
beyond the end of every existing view. Shared entries live in weak maps and are
reclaimed as soon as no drone references them.

Content is encoded by the canonical code with the batch shape one drone would use
(a whole admission or a whole appended chunk), so shared representations equal
private ones bit for bit. Keys include the weight generation.

Device contract: context bytes (pages) and the address directories (cues, order,
pending lists, page ids used for indexing, the trigram index) stay on the host,
as the predecessor's byte archives do; everything derived from the weights (page
keys, byte-code table, address table and bank) lives on the model device. Each
admission or appended chunk is uploaded once, to be encoded.
"""
from __future__ import annotations

import hashlib
import threading
import weakref

import torch

from elpis_ooda.runtime import need
from elpis_tower.components.exact_selection import gather_pages
from elpis_tower.components.harp import Index
from ooda_dev.carrier import CAPACITY, PAGE, PENDING_SEAL_LIMIT, CarrierError

from ..carrier import CorrectedCarrier
from ..evidence import ByteView, IncrementalAddressProvider, ResidentEvidence, _AddressModel


def digest(*parts) -> bytes:
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, torch.Tensor):
            h.update(repr((tuple(part.shape), str(part.dtype))).encode())
            h.update(part.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(part, bytes):
            h.update(part)
        else:
            h.update(repr(part).encode())
    return h.digest()


class Rows:
    """An append-only row buffer viewed at different lengths."""

    __slots__ = ('data', 'used')

    def __init__(self, data: torch.Tensor, used: int):
        self.data, self.used = data, used

    @classmethod
    def wrap(cls, rows: torch.Tensor) -> 'Rows':
        return cls(rows, len(rows))

    @staticmethod
    def extend(buffer: 'Rows | None', view: torch.Tensor, rows: torch.Tensor):
        """``view`` followed by ``rows``: written into spare capacity when ``view`` is the buffer's full
        extent, else copied into a new buffer with 1/8 spare (8 rows at least), which bounds what a
        diverged drone holds beyond its rows and keeps appends amortized constant time.
        Returns ``(buffer, new view)``."""
        start, end = len(view), len(view) + len(rows)
        if buffer is not None and view.data_ptr() == buffer.data.data_ptr() and buffer.used == start \
                and end <= len(buffer.data):
            buffer.data.data[start:end] = rows          # beyond every existing view; versions unchanged
            buffer.used = end
        else:
            data = view.new_empty((end + max(end // 8, 8), *view.shape[1:]))
            data[:start] = view
            data[start:end] = rows
            buffer = Rows(data, end)
        return buffer, buffer.data[:end]


class Content:
    """Pages and page keys of one resident context (and the admission directory, if admitted whole)."""

    __slots__ = ('key', 'pages', 'keys', 'page_rows', 'key_rows', 'cues', 'order', 'chunk', '__weakref__')

    def __init__(self, key, pages, keys, page_rows, key_rows, cues=None, order=None, chunk=None):
        self.key, self.pages, self.keys = key, pages, keys
        self.page_rows, self.key_rows, self.cues, self.order, self.chunk = page_rows, key_rows, cues, order, chunk


class Chunk:
    """Encodings of one appended chunk, reusable by every drone receiving the same bytes."""

    __slots__ = ('rows', '__weakref__')

    def __init__(self, rows):
        self.rows = rows


class AddressContent:
    """Address bank rows and trigram index of one resident context."""

    __slots__ = ('key', 'bank', 'bank_rows', 'index', 'chunk', '__weakref__')

    def __init__(self, key, bank, bank_rows, index, chunk=None):
        self.key, self.bank, self.bank_rows, self.index, self.chunk = key, bank, bank_rows, index, chunk


def private_copy(index: Index) -> Index:
    """A copy of a trigram index whose later appends do not affect the original (arrays are never mutated)."""
    new = Index.__new__(Index)
    new.__dict__.update(index.__dict__)
    new.runs = dict(index.runs)
    return new


class ContextPool:
    """Content-addressed resident context shared by the drones of one tower."""

    def __init__(self, tower, *, share: bool = True):
        self.tower, self.share = tower, share
        self._contexts = weakref.WeakValueDictionary()
        self._addresses = weakref.WeakValueDictionary()
        self._chunks = weakref.WeakValueDictionary()
        self._tables: dict = {}
        self._ids = torch.arange(0, dtype=torch.long)
        self._lock = threading.RLock()
        self.hits = self.misses = 0

    def _weights(self) -> tuple:
        return (id(self.tower), self.tower.authority.generation)

    def _lookup(self, store, key, build):
        with self._lock:
            entry = store.get(key) if self.share else None
            if entry is None:
                self.misses += 1
                entry = build()
                if self.share:
                    store[key] = entry
            else:
                self.hits += 1
            return entry

    def codes(self, harp) -> torch.Tensor:
        """The byte-code table, identical for every context (``ResidentCarrier._rebuild_byte_table``)."""
        device = harp.embed.weight.device
        return self._table('codes', lambda: harp.code_proj(harp.embed(torch.arange(256, device=device))).tanh())

    def address_table(self, refiner, byte_weight) -> torch.Tensor:
        """The address token table of ``AddressProvider`` (a function of the weights only)."""
        return self._table('address', lambda: refiner.addressing.table(ByteView(byte_weight, refiner.special)))

    def _table(self, name, build):
        key = (name, *self._weights())
        with self._lock:
            table = self._tables.get(key)
            if table is None:
                self._tables = {k: v for k, v in self._tables.items() if k[1:] == key[1:]}
                with torch.no_grad():
                    table = self._tables[key] = build()
            return table

    def ids(self, count: int, device) -> torch.Tensor:
        """Absolute page addresses ``0, 32, ...`` on the bank's device (one shared, growing tensor)."""
        with self._lock:
            if count > len(self._ids) or self._ids.device != device:
                self._ids = torch.arange(max(2 * count, 1024), dtype=torch.long, device=device) * PAGE
            return self._ids[:count]

    # ------------------------------------------------------------- carrier content
    def admission(self, carrier, harp, pages: torch.Tensor) -> Content:
        def build():
            p = pages.clone()
            cues, order = carrier.cue(p).sort()
            keys = carrier._encode_keys(harp, p.to(harp.embed.weight.device), harp.embed.weight.dtype)
            return Content(key, p, keys, Rows.wrap(p), Rows.wrap(keys), cues, order)
        key = digest(b'admit', self._weights(), pages)
        return self._lookup(self._contexts, key, build)

    def appended(self, carrier, harp, base: Content | None, pages_view, keys_view, new: torch.Tensor) -> Content:
        chunk = self._lookup(self._chunks, digest(b'keys', self._weights(), new),
                             lambda: Chunk(carrier._encode_keys(harp, new.to(keys_view.device), keys_view.dtype)))
        base_key = base.key if base is not None else digest(b'private', self._weights(), pages_view)

        def build():
            page_rows, pages = Rows.extend(None if base is None else base.page_rows, pages_view, new)
            key_rows, keys = Rows.extend(None if base is None else base.key_rows, keys_view, chunk.rows)
            return Content(key, pages, keys, page_rows, key_rows, chunk=chunk)
        key = digest(b'append', base_key, new)
        return self._lookup(self._contexts, key, build)

    # ------------------------------------------------------------- address content
    def address(self, refiner, byte_weight, pages: torch.Tensor, context_key: bytes | None) -> AddressContent:
        def build():
            built = ResidentEvidence(refiner, byte_weight, pages)         # the canonical construction
            bank = built.provider.bank
            return AddressContent(key, bank, Rows.wrap(bank), built.index)
        key = digest(b'address', self._weights(), context_key if context_key is not None else pages)
        return self._lookup(self._addresses, key, build)

    def address_appended(self, refiner, table, base: AddressContent | None, bank, index, pages_before,
                         new: torch.Tensor) -> AddressContent:
        flat = new.reshape(1, -1).long()
        chunk = self._lookup(self._chunks, digest(b'bank', self._weights(), new),
                             lambda: Chunk(refiner.addressing.encode_pages(flat, table)))
        base_key = base.key if base is not None else digest(b'private-address', self._weights(), pages_before)

        def build():
            bank_rows, extended = Rows.extend(None if base is None else base.bank_rows, bank, chunk.rows)
            grown = private_copy(index)
            grown.append(flat)
            return AddressContent(key, extended, bank_rows, grown, chunk=chunk)
        key = digest(b'address-append', base_key, new)
        return self._lookup(self._addresses, key, build)

    def carrier(self):
        return SharedCarrier(self)

    def evidence(self, refiner, byte_weight, source):
        count, (pages, key) = source
        return SharedEvidence(self, refiner, byte_weight, pages, key)

    def note(self) -> dict:
        return {'contexts': len(self._contexts), 'address_banks': len(self._addresses), 'chunks': len(self._chunks),
                'hits': self.hits, 'misses': self.misses}


class SharedCarrier(CorrectedCarrier):
    """The successor carrier for one drone, holding content that other drones may share.

    Every operation keeps the predecessor's checks, counters and arithmetic;
    ``read``, ``feed`` and ``note`` are inherited unchanged, ``seal`` is the
    corrected one."""

    def __init__(self, pool: ContextPool):
        super().__init__()
        self.pool = pool
        self.content: Content | None = None

    @torch.no_grad()
    def admit(self, harp, pages, *, authority=None):
        if self.pages is not None:
            raise CarrierError('explicit retirement required')
        if pages.dtype != torch.uint8 or pages.ndim != 2 or pages.shape[1] != PAGE or not 0 < pages.numel() <= CAPACITY:
            raise ValueError('capacity/shape')
        if harp.training:
            raise CarrierError('eval only')
        stamp = self.stamp(harp)
        content = self.pool.admission(self, harp, pages)
        if stamp != self.stamp(harp):
            raise CarrierError('weight change during admission')
        self.content = content
        self.pages, self.keys, self.cues, self.order = content.pages, content.keys, content.cues, content.order
        self.codes = self.pool.codes(harp)
        self._tail = bytearray()
        self._pending_cues, self._pending_pages = [], []
        self._stamp = stamp
        self._authority_generation = authority.generation if authority is not None else 0
        self._pin_spot(harp)
        self.generation += 1
        self.publications += 1
        self.context_revision += 1
        return self.generation

    @torch.no_grad()
    def append(self, harp, pages):
        if self.pages is None:
            raise CarrierError('no resident context; admit first')
        if pages.dtype != torch.uint8 or pages.ndim != 2 or pages.shape[1] != PAGE or pages.numel() == 0:
            raise ValueError('append geometry')
        if len(self.pages) + len(self._pending_pages) + pages.shape[0] > CAPACITY // PAGE:
            raise CarrierError('capacity exceeded')
        if len(self._pending_pages) + pages.shape[0] > PENDING_SEAL_LIMIT:
            raise CarrierError(f'pending directory bounded at {PENDING_SEAL_LIMIT} pages; seal explicitly')
        if harp.training:
            raise CarrierError('eval only')
        content = self.pool.appended(self, harp, self.content, self.pages, self.keys, pages)
        cues = self.cue(pages)
        self.content = content
        self.pages, self.keys = content.pages, content.keys
        self._pending_cues.extend(int(c) for c in cues.tolist())
        self._pending_pages.extend(range(len(self.pages) - pages.shape[0], len(self.pages)))
        self.appends += 1
        self.context_revision += 1
        return len(self.pages)

    def evidence_source(self):
        return len(self.pages), (self.pages, None if self.content is None else self.content.key)

    def evict_oldest(self, count):
        retained = super().evict_oldest(count)
        if count:
            self.content = None             # the retained rows are private copies
        return retained

    def retire(self):
        super().retire()
        self.content = None


class SharedEvidence(ResidentEvidence):
    """``ResidentEvidence`` whose bank and index may be shared (never modified in place)."""

    def __init__(self, pool: ContextPool, refiner, byte_weight, pages, context_key: bytes | None):
        content = pool.address(refiner, byte_weight, pages, context_key)
        table = pool.address_table(refiner, byte_weight)
        self.pool, self.refiner, self.content = pool, refiner, content
        self.pages, self.count, self.pages_encoded = pages, len(pages), len(pages)
        self.query = torch.zeros(1, 1, dtype=torch.long)
        self.view = ByteView(byte_weight, refiner.special)
        self.index = content.index
        # the provider state AddressProvider.__init__ would build, without re-encoding the pages
        provider = IncrementalAddressProvider.__new__(IncrementalAddressProvider)
        provider.model = _AddressModel(refiner.addressing, self.view)
        provider.query, provider.read, provider.lexical = self._query, self._read, self._lexical
        provider.read_many = self._read_many
        provider.origin, provider.pinned_end, provider.end = 0, 0, pages.numel()
        provider.table, provider.bank = table, content.bank
        provider.ids = pool.ids(len(content.bank), content.bank.device)
        provider.builds, provider.calls = 1, 0
        provider.stamp = provider._stamp()
        self.provider = provider

    def _query(self):
        return self.query

    def _read_many(self, ids: torch.Tensor):
        """Vectorized ``AddressProvider`` page read (same windows, masks and padding token)."""
        flat = self.pages.reshape(-1)
        return gather_pages(ids, self.provider.end, lambda pos: flat[pos].long())

    def extend(self, pages: torch.Tensor) -> int:
        new = pages[self.count:]
        before, self.pages = self.pages, pages
        if len(new):
            content = self.pool.address_appended(self.refiner, self.provider.table, self.content, self.provider.bank,
                                                 self.index, before, new)
            self.content, self.index = content, content.index
            provider = self.provider
            provider.bank = content.bank
            provider.ids = self.pool.ids(len(content.bank), content.bank.device)
            provider.end += new.numel()
            provider.stamp = provider._stamp()
            self.count = len(pages)
            self.pages_encoded += len(new)
        return len(new)

    def evict(self, pages: torch.Tensor, count: int) -> None:
        super().evict(pages, count)         # private bank copy and a new index
        self.content = None

    def close(self) -> None:
        """Break the provider's back-references so shared content is reclaimed immediately."""
        self.provider = None
        self.content = None
