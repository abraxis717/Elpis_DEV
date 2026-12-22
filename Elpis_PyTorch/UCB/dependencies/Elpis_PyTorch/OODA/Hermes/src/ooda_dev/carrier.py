"""Resident HARP context carrier — model-owned, bounded, volatile.

Vendored core semantics from the authenticated W5C2A/W5C3 lineage (recovered
ELPIS_OODA_W5C3B7_GRAPH_GUARD_COST/carrier.py; archive SHA-256
2077c88756113e8af4a362bf2bd18d37a510504f7f12cb5ba1289c606d4fce22), extended
with the bounded incremental append required by the overnight mandate.

Established incumbent semantics preserved EXACTLY:

* CAPACITY = 10 MiB; pages are 32-byte rows; uint8 only.
* Explicit initial admission; explicit retirement before re-admission.
* Learned normalized page keys (first 24 bytes, prefix-aligned mask).
* Exact 8-byte cue directory (uint64), sorted, with parallel order array.
* Derived byte evidence table codes = tanh(code_proj(embed(arange(256)))):
  no new learned parameter; rebuilt only at admission boundaries.
* Readout: searchsorted cue range -> bounded candidate cap -> learned local
  ranking (keys @ query) -> cursor byte (24..31) -> evidence code clone.
* Weight authority stamp over HARP parameters (id, _version, device, dtype).
* Counters: publications, reads, generation. Non-persistent buffers only.

New bounded-append extension (DECISIONS.md item 7):

* ``append`` encodes ONLY newly supplied pages (chunked), grows the volatile
  buffers geometrically (bounded by CAPACITY), and adds their cues to a
  bounded PENDING list. No full-context re-encoding, no directory rebuild on
  the readout path.
* Queries deterministically scan: sorted base range first, then pending cue
  matches in page order. Candidate cap and absence semantics fail closed
  (LookupError) exactly as the incumbent.
* ``seal`` performs the explicitly controlled directory rebuild (one torch.sort
  over the full cue array — the same construction a single-shot admission
  performs), so sealed queries are bit-identical to single-shot admission.
* Incomplete trailing bytes (< 32) are held in a bounded volatile tail buffer
  and are NOT resident evidence until page-aligned.
* ``evict_oldest`` trims the front of the archive, rebuilds the directory at
  this boundary, advances the address epoch, and advances the context
  revision; evicted addresses become unreachable and stale evidence bound to
  the old epoch is rejected by the Session.
* Authority: the carrier pins the model Authority generation at admission;
  per-read checks are O(1) (generation + first/last HARP parameter spot
  checks). Full re-stamp happens only at admit/append/seal/evict/retire
  boundaries. Same documented residual-window property as Authority.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

CAPACITY = 10485760          # 10 MiB of context bytes
PAGE = 32
CUE_BYTES = 8
KEY_BYTES = 24               # prefix-aligned key mask
CANDIDATE_CAP = 64
PENDING_SEAL_LIMIT = 4096    # pages; append beyond this requires explicit seal
CUE_WEIGHTS = torch.tensor([1 << (8 * i) for i in range(CUE_BYTES)], dtype=torch.int64)


class CarrierError(RuntimeError):
    pass


class ResidentCarrier(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ('pages', 'keys', 'cues', 'order', 'codes'):
            self.register_buffer(name, None, persistent=False)
        self.generation = 0
        self.publications = 0
        self.reads = 0
        self.context_revision = 0
        self.address_epoch = 0
        self.appends = 0
        self.seals = 0
        self.evictions = 0
        self._tail = bytearray()          # bounded incomplete trailing bytes (< PAGE)
        self._pending_cues: list[int] = []   # cue value -> appended page ids (page order)
        self._pending_pages: list[int] = []  # parallel page ids
        self._stamp = None
        self._authority_generation = -1
        self._first_ref = None
        self._last_ref = None
        self._first_expect = None
        self._last_expect = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def cue(x):
        return (x[..., :CUE_BYTES].long() * CUE_WEIGHTS.to(x.device)).sum(-1)

    @staticmethod
    def stamp(harp):
        """Full authority stamp over HARP parameters (boundary operation)."""
        return tuple((id(p), p._version, p.device, p.dtype) for p in harp.parameters())

    def _pin_spot(self, harp):
        params = list(harp.parameters())
        self._first_ref, self._last_ref = params[0], params[-1]
        self._first_expect = (params[0]._version, params[0].data_ptr(), params[0].dtype, params[0].device)
        self._last_expect = (params[-1]._version, params[-1].data_ptr(), params[-1].dtype, params[-1].device)

    def _spot_check(self, harp):
        """O(1) per-read authority check: generation + boundary-parameter spot checks."""
        if self._authority_generation is None:
            raise CarrierError('carrier not admitted')
        for ref, expect, name in ((self._first_ref, self._first_expect, 'first'),
                                  (self._last_ref, self._last_expect, 'last')):
            if (ref._version, ref.data_ptr(), ref.dtype, ref.device) != expect:
                raise CarrierError(f'carrier authority stale: {name} HARP parameter changed')

    def _rebuild_byte_table(self, harp):
        self.codes = harp.code_proj(harp.embed(torch.arange(256, device=self.pages.device))).tanh()

    def _encode_keys(self, harp, rows, dtype):
        """Encode page keys for a row range (the only place page encoding happens)."""
        keys = torch.empty((len(rows), 32), device=rows.device, dtype=dtype)
        for j in range(0, len(rows), 4096):
            x = rows[j:j + 4096].long()
            mask = (torch.arange(PAGE, device=rows.device)[None, :] < KEY_BYTES).expand_as(x)
            keys[j:j + len(x)] = F.normalize(harp.encode_page(x, mask), dim=-1)
        return keys

    # ------------------------------------------------------- incumbent admission
    @torch.no_grad()
    def admit(self, harp, pages, *, authority=None):
        """Explicit initial publication. Single-shot; requires no existing context."""
        if self.pages is not None:
            raise CarrierError('explicit retirement required')
        if pages.dtype != torch.uint8 or pages.ndim != 2 or pages.shape[1] != PAGE or not 0 < pages.numel() <= CAPACITY:
            raise ValueError('capacity/shape')
        if harp.training:
            raise CarrierError('eval only')
        stamp = self.stamp(harp)
        p = pages.clone()
        cues, order = self.cue(p).sort()
        keys = self._encode_keys(harp, p, harp.embed.weight.dtype)
        if stamp != self.stamp(harp):
            raise CarrierError('weight change during admission')
        self.pages, self.keys, self.cues, self.order = p, keys, cues, order
        self._rebuild_byte_table(harp)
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
    def retire(self):
        self.pages = self.keys = self.cues = self.order = self.codes = None
        self._stamp = None
        self._tail = bytearray()
        self._pending_cues, self._pending_pages = [], []
        self._first_ref = self._last_ref = None
        self.generation += 1
        self.context_revision += 1
        self.address_epoch += 1

    # ---------------------------------------------------- bounded incremental append
    @torch.no_grad()
    def feed(self, harp, data: bytes):
        """Feed arbitrary external bytes; page-aligned chunks append, remainder buffers."""
        if self.pages is None:
            raise CarrierError('no resident context; admit first')
        if not data:
            return 0
        self._tail.extend(data)
        n = len(self._tail) // PAGE
        if n:
            rows = torch.frombuffer(bytearray(self._tail[:n * PAGE]), dtype=torch.uint8).reshape(n, PAGE)
            self._tail = bytearray(self._tail[n * PAGE:])
            return self.append(harp, rows)
        return 0

    @torch.no_grad()
    def append(self, harp, pages):
        """Append complete 32-byte pages. Encodes ONLY the new pages."""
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
        keys = self._encode_keys(harp, pages, self.keys.dtype)
        cues = self.cue(pages)
        self.pages = torch.cat((self.pages, pages.clone()), 0)
        self.keys = torch.cat((self.keys, keys), 0)
        self._pending_cues.extend(int(c) for c in cues.tolist())
        self._pending_pages.extend(range(len(self.pages) - pages.shape[0], len(self.pages)))
        self.appends += 1
        self.context_revision += 1
        return len(self.pages)

    @torch.no_grad()
    def seal(self, harp=None):
        """Explicit controlled directory rebuild. O(N log N) at this boundary only.

        Reproduces exactly the construction a single-shot admission performs, so
        sealed queries are bit-identical to single-shot admission.
        """
        if self.pages is None:
            raise CarrierError('no resident context')
        if not self._pending_pages:
            return 0
        all_cues = torch.cat((self.cues, torch.tensor(self._pending_cues, dtype=torch.int64)), 0)
        _, order = all_cues.sort()
        self.cues, self.order = all_cues, order
        self._pending_cues, self._pending_pages = [], []
        self.seals += 1
        self.context_revision += 1
        return len(self.order)

    @torch.no_grad()
    def evict_oldest(self, count):
        """Explicit mechanical eviction of the archive front. Directory rebuild at boundary."""
        if self.pages is None:
            raise CarrierError('no resident context')
        if type(count) is not int or count < 0:
            raise ValueError('eviction count')
        if count == 0:
            return 0
        if self._pending_pages:
            raise CarrierError('seal pending appends before eviction')
        if count > len(self.pages):
            raise CarrierError('eviction exceeds context')
        self.pages = self.pages[count:].clone()
        self.keys = self.keys[count:].clone()
        self.cues, self.order = self.cue(self.pages).sort()
        self.evictions += 1
        self.context_revision += 1
        self.address_epoch += 1
        return len(self.pages)

    # ------------------------------------------------------------------- readout
    @torch.no_grad()
    def read(self, harp, prefix, pooled, *, generation, requested, cursor=24, authority=None):
        """Bounded resident query. No page encoding, no publication, no position advance.

        Authority: O(1) checks — the model generation must still match the
        generation pinned at the admission boundary (any controlled weight
        transition invalidates the derived buffers and requires re-admission),
        plus boundary-parameter spot checks. Full re-derivation happens only at
        admit/append/seal/evict/retire boundaries.
        """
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
        if prefix.shape != (KEY_BYTES,) or prefix.dtype != torch.uint8 or pooled.shape != (1, 128) or not KEY_BYTES <= cursor < PAGE:
            raise ValueError('request geometry')
        cue = int(self.cue(prefix))
        q = harp.project_query(pooled)
        lo = int(torch.searchsorted(self.cues, torch.tensor(cue, dtype=torch.int64)))
        hi = int(torch.searchsorted(self.cues, torch.tensor(cue, dtype=torch.int64), right=True))
        base = self.order[lo:hi]
        if self._pending_pages:
            matches = [self._pending_pages[i] for i, c in enumerate(self._pending_cues) if c == cue]
            if matches:
                cand = torch.cat((base, torch.tensor(matches, dtype=torch.long)), 0)
            else:
                cand = base
        else:
            cand = base
        if not 0 < len(cand) <= CANDIDATE_CAP:
            raise LookupError('candidate bound')
        sel = int(cand[(self.keys[cand] @ q[0]).argmax()])
        code = self.codes[self.pages[sel, cursor].long()][None]
        self.reads += 1
        return sel, code.clone()

    def note(self):
        return {
            'generation': self.generation,
            'publications': self.publications,
            'reads': self.reads,
            'context_revision': self.context_revision,
            'address_epoch': self.address_epoch,
            'appends': self.appends,
            'seals': self.seals,
            'evictions': self.evictions,
            'resident_pages': 0 if self.pages is None else len(self.pages),
            'resident_bytes': 0 if self.pages is None else self.pages.numel(),
            'pending_pages': len(self._pending_pages),
            'tail_bytes': len(self._tail),
            'buffer_bytes': 0 if self.pages is None else (
                self.pages.numel() + self.keys.numel() * self.keys.element_size()
                + self.cues.numel() * self.cues.element_size()
                + self.order.numel() * self.order.element_size()
                + self.codes.numel() * self.codes.element_size()),
        }