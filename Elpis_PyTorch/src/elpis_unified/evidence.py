"""APRA evidence recurrence over exact resident bytes.

Owns the established Tower ``Interpretation`` (HQR hops, evidence encoder, proof
kernel) and ``Addressing`` (learned page proposal bank), and reuses the OODA
byte table instead of a second embedding: the Tower evidence path needs token
ids 256..258, so only those three rows are new parameters. Lexical proposals
come from the Tower trigram ``Index``. Byte archives are host-side by contract.
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import math
import threading

import torch
from torch import nn
from torch.nn import functional as F

from elpis_tower.components.addressing import AddressProvider, Addressing
from elpis_tower.components.apra import Interpretation
from elpis_tower.components.harp import Index
from elpis_tower.components.hqr.core import conditional_attention, project_address, retrieve_message
from elpis_tower.config import AddressGeometry, CONTEXT_CAPACITIES
from elpis_tower.interfaces.candidates import OVERLAP

from .config import DIM, EvidenceRefinerConfig

PAGE = 32
EVIDENCE_VOCAB = 259

# The per-hop expert transform is execution-local, never state on the shared module.
_HOP_TRANSFORM: contextvars.ContextVar = contextvars.ContextVar('elpis_hop_transform', default=None)


# Accelerated frozen hops are likewise execution-local: None runs the Tower's hop, (cache,) the fused one.
_ACCELERATE: contextvars.ContextVar = contextvars.ContextVar('elpis_accelerate', default=None)


@contextlib.contextmanager
def accelerated_hops(cache=None):
    """Run frozen hops inside this context with the fused single-block read, serving candidate encodings
    from ``cache`` (an ``EncodingCache``) when it applies. Outputs are the Tower's, bit for bit."""
    token = _ACCELERATE.set((cache,))
    try:
        yield
    finally:
        _ACCELERATE.reset(token)


@contextlib.contextmanager
def hop_transform(transform):
    """Apply ``transform`` to the latent after every hop run inside this context (this thread only)."""
    token = _HOP_TRANSFORM.set(transform)
    try:
        yield
    finally:
        _HOP_TRANSFORM.reset(token)


class ByteView:
    """259-row token lookup: the shared 256-byte table plus 3 owned special rows."""

    def __init__(self, byte_weight: torch.Tensor, special: torch.Tensor):
        self.byte_weight, self.special = byte_weight, special

    @property
    def weight(self) -> torch.Tensor:
        return torch.cat((self.byte_weight, self.special), 0)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        return F.embedding(tokens, self.weight)


class _AddressModel:
    """The attribute contract AddressProvider expects."""

    def __init__(self, addressing, embed):
        self.addressing, self.embed = addressing, embed


class IncrementalAddressProvider(AddressProvider):
    """AddressProvider whose page bank grows by encoding only the appended pages."""

    def extend(self, pages: torch.Tensor) -> None:
        bank = self.model.addressing.encode_pages(pages, self.table)
        self.bank = torch.cat((self.bank, bank), 0)
        self.ids = torch.arange(len(self.bank), device=self.bank.device, dtype=torch.long) * PAGE
        self.end += pages.numel()
        self.stamp = self._stamp()


class ResidentEvidence:
    """Address bank and trigram index over a session's resident pages.

    Built once at initial admission and afterwards extended with appended pages
    only. It is derived from the current weights and address layout, so the
    owning session rebuilds it after an address-epoch change and refuses it
    after a weight-generation change.
    """

    def __init__(self, refiner: "EvidenceRefiner", byte_weight: torch.Tensor, pages: torch.Tensor):
        self.pages = pages
        self.count = len(pages)
        self.pages_encoded = len(pages)
        self.query = torch.zeros(1, 1, dtype=torch.long)
        self.view = ByteView(byte_weight, refiner.special)
        archive = pages.reshape(1, -1).long()
        self.index = Index(archive, CONTEXT_CAPACITIES[-1])
        self.provider = IncrementalAddressProvider(_AddressModel(refiner.addressing, self.view), archive,
                                                   lambda: self.query, self._read, self._lexical)

    def _read(self, lo: int, n: int) -> torch.Tensor:
        return self.pages.reshape(-1)[lo:lo + n].long()[None]

    def _lexical(self, q, visited):
        ids, _ = self.index.select(q, torch.empty((1, 0), dtype=torch.long))
        if visited:
            ids = ids[~torch.isin(ids, torch.tensor(list(visited), dtype=torch.long))]
        return ids

    def extend(self, pages: torch.Tensor) -> int:
        """``pages`` is the full resident page tensor; only rows past ``count`` are encoded."""
        new = pages[self.count:]
        self.pages = pages
        if len(new):
            flat = new.reshape(1, -1).long()
            self.index.append(flat)
            self.provider.extend(flat)
            self.count = len(pages)
            self.pages_encoded += len(new)
        return len(new)

    def evict(self, pages: torch.Tensor, count: int) -> None:
        """Drop the oldest ``count`` pages. Page encodings are position-free, so the
        retained bank rows are reused; only the byte trigram index is rebuilt."""
        p = self.provider
        p.bank = p.bank[count:].clone()
        p.ids = torch.arange(len(p.bank), device=p.bank.device, dtype=torch.long) * PAGE
        p.end = pages.numel()
        p.stamp = p._stamp()
        self.pages, self.count = pages, len(pages)
        self.index = Index(pages.reshape(1, -1).long(), CONTEXT_CAPACITIES[-1])


class HopInterpretation(Interpretation):
    """The Tower ``Interpretation`` with an optional per-hop latent transform (APRA expert site).

    Parameters and arithmetic are the parent's; without a transform it is identical. The transform
    is read from the ``hop_transform`` context, so sessions running concurrently cannot see each
    other's."""

    def _hop(self, z, address, embedding, c, position, soft, prior=None):
        accelerate = _ACCELERATE.get()
        if accelerate is None or soft:
            z, next_address, pick, step = super()._hop(z, address, embedding, c, position, soft, prior)
        else:
            cache = accelerate[0]
            encodings = None if cache is None else cache.encodings(self, embedding, c)
            if encodings is None:                                    # the Tower's own batch
                states = self.encoder(embedding(c.tokens), c.tokens, c.valid)[None]
                encodings = states, self.head.describe(states), self.head.fine_keys(states)[0]
            z, next_address, pick, step = self._frozen_hop(z, address, encodings, c, position, prior)
        transform = _HOP_TRANSFORM.get()
        if transform is not None:
            z = transform(z)
        return z, next_address, pick, step


    def _frozen_hop(self, z, address, cached, c, position, prior):
        """The parent's frozen hop with the candidate encodings (``states``, descriptors, fine keys) given;
        every operation and its order are the parent's."""
        h = self.head
        states, desc, fine = cached
        coarse = h.coarse_score(h.match(address, desc), (position - (c.starts + PAGE))[None, None, :])[0, 0]
        fq = h.fine_q(z)[0, 0]
        token_scores = (fine * fq).sum(-1) * (h.fine_scale.exp() * fq.shape[-1] ** -.5)
        local = torch.logsumexp(token_scores, dim=-1) - math.log(PAGE)
        strength = torch.sigmoid(h.sup_sharpness.exp() * (local - h.sup_threshold))
        newer = c.starts[None, :] > c.starts[:, None]
        superseded = (newer * strength[None, :]).amax(-1)
        score = local + h.coarse_weight * coarse - F.softplus(h.sup_weight) * superseded
        if prior is not None:
            if prior.shape != score.shape:
                raise ValueError('address prior geometry')
            score = score + prior.to(score.dtype)
        pick = int(score.detach().argmax())
        chosen = states[:, pick:pick + 1]
        base_k, v = h.read_keys(chosen)
        q = h.q(z)[:, 0]
        delta = self.correction(chosen[..., 1:, :])
        alpha = conditional_attention(chosen[..., 1:, :], base_k, q, lambda _: delta)
        messages = retrieve_message(alpha, v)[0]
        rk = base_k + delta
        out, w = read_page(h, z, rk[0, :, None], v[0, :, None])
        z = z + out
        next_address = project_address(messages, self.bridge)[:, None, :]
        return z, next_address, pick, dict(candidate_ids=c.starts, coarse_logits=coarse, path_logits=score,
                                           span_weights=w[0, 0, 0], support_logits=self.support(z)[0, 0],
                                           stop_logits=self.stop(z)[0, 0])


def read_page(h, z, rk, rv):
    """``EvidenceHead.read`` for the frozen hop's case (one stream, one valid block of rank 1, zero
    prior), without the gathers, prior and scatter that are identities there; the floating-point
    operations that remain are the head's, on tensors of the same layout."""
    heads, r = h.heads, h.head_dim
    q = h.q(z).view(1, 1, heads, r)
    logits = torch.einsum('bqhr,busr->bqhus', q, rk)
    by_rank = torch.einsum('bqhr,kr->bqhk', q, h.key_rank)[..., 1:2]           # rank 1, as the hop passes
    logits = ((logits + by_rank[..., None]) * r ** -0.5).reshape(1, 1, heads, -1)
    null = h.null.view(1, 1, heads, 1).expand(1, 1, heads, 1).to(logits.dtype)
    weights = torch.softmax(torch.cat((logits, null), dim=-1), dim=-1)
    spread = weights[..., :-1].view(1, 1, heads, 1, -1).contiguous()
    mixed = torch.einsum('bqhus,busr->bqhr', spread, rv)
    return h.out(mixed.reshape(1, 1, heads * r)), weights


class EncodingCache:
    """Query-independent encodings of candidate pages (encoder states, coarse descriptors, fine keys),
    reused across hops, bytes and drones.

    A row of the batched encoder depends in its last bits on the batch it is computed in, so the cache
    is used only for candidate counts whose rows are calibrated to be identical at any position of any
    such batch (and identical between those counts) on this device and thread count; missing pages are
    encoded in a batch of one of those sizes. Elsewhere the hop computes as before. Keys are the
    candidate's exact tokens and validity and the weight generation. Entries live in preallocated
    arenas (grown by doubling up to ``capacity_bytes``), evicted least recently used. When fewer than
    half the candidates are found, the cache pauses (hops compute as before) and tries again later."""

    SIZES = (10, 16, 26, 32)          # candidate counts and padded batch sizes considered
    WINDOW = 64 * 32                  # candidates between hit-rate reviews
    MIN_HIT_RATE = 0.5                # below this a lookup costs more than it saves
    PAUSE = 512                       # hops computed without the cache before trying it again

    def __init__(self, generation, capacity_bytes: int = 32 << 20):
        self.generation = generation            # callable: the weight generation of the tower
        self.capacity_bytes = capacity_bytes
        self.slots: collections.OrderedDict = collections.OrderedDict()     # key -> arena row
        self.arenas = None                      # (states, descriptors, fine keys)
        self.capacity = 0                       # rows allowed (set from the first entry's size)
        self.hits = self.misses = self.encoded_rows = self.bypasses = self.pauses = 0
        self._seen = self._found = self._pause = 0
        self.sizes: dict = {}                   # (threads, device) -> exact candidate counts
        self._lock = threading.Lock()

    def exact_sizes(self, model, embedding, threads: int, device) -> frozenset:
        key = (threads, device.type, self.generation())
        sizes = self.sizes.get(key)
        if sizes is None:
            sizes = self.sizes[key] = self._calibrate(model, embedding, device)
        return sizes

    @torch.no_grad()
    def _calibrate(self, model, embedding, device, trials: int = 12) -> frozenset:
        g = torch.Generator().manual_seed(4177)
        width = PAGE + OVERLAP
        pool_tokens = torch.randint(0, EVIDENCE_VOCAB, (256, width), generator=g).to(device)
        pool_valid = torch.ones(256, width, dtype=torch.bool, device=device)
        pool_valid[::7, :OVERLAP] = False

        def derived(ids):
            return self._encode(model, embedding, pool_tokens[ids], pool_valid[ids])
        exact = set(self.SIZES)
        for _ in range(trials):
            members = torch.randperm(256, generator=g)[:32]
            reference = derived(members)
            for size in list(exact):
                chosen = members[torch.randperm(32, generator=g)[:size]]
                at = [members.tolist().index(i) for i in chosen.tolist()]
                if not all(torch.equal(a[at], b) for a, b in zip(reference, derived(chosen))):
                    exact.discard(size)
        return frozenset(exact) if 32 in exact else frozenset()

    @staticmethod
    def _encode(model, embedding, tokens, valid):
        states = model.encoder(embedding(tokens), tokens, valid)[None]
        return states[0], model.head.describe(states)[0], model.head.fine_keys(states)[0]

    @torch.no_grad()
    def encodings(self, model, embedding, c):
        """``(states, descriptors, fine keys)`` of the candidates as the hop computes them, or None."""
        n = c.starts.numel()
        device = c.tokens.device
        threads = torch.get_num_threads() if device.type == 'cpu' else 1
        sizes = self.exact_sizes(model, embedding, threads, device)
        if n not in sizes or self._pause:
            self.bypasses += 1
            self._pause -= bool(self._pause)
            return None
        tokens, valid = c.tokens.cpu().numpy(), c.valid.cpu().numpy()
        generation = self.generation()
        keys = [(generation, tokens[i].tobytes(), valid[i].tobytes()) for i in range(n)]
        with self._lock:
            rows, missing = [], []
            for i, key in enumerate(keys):
                row = self.slots.get(key)
                if row is None:
                    missing.append(i)
                else:
                    self.slots.move_to_end(key)
                rows.append(row)
            self.hits += n - len(missing)
            self.misses += len(missing)
            self._seen += n
            self._found += n - len(missing)
            if self._seen >= self.WINDOW:
                if self._found < self.MIN_HIT_RATE * self._seen:
                    self._pause, self.pauses = self.PAUSE, self.pauses + 1
                self._seen = self._found = 0
            if missing:
                size = min(s for s in sizes if s >= len(missing))
                index = torch.tensor(missing, device=device)
                batch = c.tokens.new_zeros(size, c.tokens.shape[1])
                batch_valid = c.valid.new_zeros(size, c.valid.shape[1])
                batch[:len(missing)], batch_valid[:len(missing)] = c.tokens[index], c.valid[index]
                values = self._encode(model, embedding, batch, batch_valid)
                self.encoded_rows += size
                placed = self._place([keys[i] for i in missing], values)
                for i in missing:
                    rows[i] = placed[keys[i]]
            index = torch.tensor(rows, device=device)
            states, desc, fine = (arena.index_select(0, index) for arena in self.arenas)
        return states[None], desc[None], fine

    def _place(self, keys: list, values: tuple) -> dict:
        """Store the rows for ``keys`` (the first rows of ``values``), evicting the least recently used."""
        if self.arenas is None:
            row_bytes = sum(v[0].numel() * v[0].element_size() for v in values)
            self.capacity = max(64, self.capacity_bytes // row_bytes)
            self.arenas = [v.new_empty((min(256, self.capacity), *v.shape[1:])) for v in values]
        placed, source, target = {}, [], []
        for j, key in enumerate(keys):
            if key in placed:                         # identical pages among the candidates
                continue
            if len(self.slots) < self.capacity:
                row = len(self.slots)
                if row >= len(self.arenas[0]):
                    size = min(2 * len(self.arenas[0]), self.capacity)
                    grown = [a.new_empty((size, *a.shape[1:])) for a in self.arenas]
                    for new, old in zip(grown, self.arenas):
                        new[:len(old)] = old
                    self.arenas = grown
            else:
                _, row = self.slots.popitem(last=False)
            self.slots[key] = row
            placed[key] = row
            source.append(j)
            target.append(row)
        source_index = torch.tensor(source, device=values[0].device)
        target_index = torch.tensor(target, device=values[0].device)
        for arena, value in zip(self.arenas, values):
            arena.index_copy_(0, target_index, value.index_select(0, source_index))
        return placed

    def note(self) -> dict:
        size = 0 if self.arenas is None else sum(a.numel() * a.element_size() for a in self.arenas)
        return {'entries': len(self.slots), 'capacity': self.capacity, 'arena_bytes': size, 'hits': self.hits,
                'misses': self.misses, 'encoded_rows': self.encoded_rows, 'bypasses': self.bypasses,
                'pauses': self.pauses,
                'exact_sizes': {f'{k[1]}@{k[0]}': sorted(v) for k, v in self.sizes.items()}}


class EvidenceRefiner(nn.Module):
    def __init__(self, config: EvidenceRefinerConfig):
        super().__init__()
        self.hops = config.hops
        self.interpretation = HopInterpretation(DIM, EVIDENCE_VOCAB)
        self.addressing = Addressing(DIM, AddressGeometry(anchors=config.anchors, token_width=config.token_width,
                                                          key_width=config.key_width,
                                                          page_hidden=config.page_hidden,
                                                          query_hidden=config.query_hidden))
        self.special = nn.Parameter(torch.zeros(EVIDENCE_VOCAB - 256, DIM))

    @torch.no_grad()
    def reset_from_seed(self, seed: int) -> None:
        self.interpretation.reset_from_seed(seed)
        self.addressing.reset_from_seed(seed + 1)
        self.special.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(seed + 2))

    @staticmethod
    def index(archive: torch.Tensor) -> Index:
        return Index(archive, CONTEXT_CAPACITIES[0])

    def refine(self, h, byte_weight, archive, query, *, position=None, hops=None, index=None, control=None,
               stop_policy=None, transform=None):
        """Refine one stream's latent ``h [1,128]`` by bounded evidence hops.

        ``archive`` is int64 ``[1, N]`` on the CPU with N a positive multiple of 32;
        ``query`` int64 ``[1, Q]`` bytes used by the first hop. Differentiable
        exactly when gradients are enabled (soft hops), hard selection otherwise.
        """
        if h.shape != (1, DIM):
            raise ValueError('evidence refinement takes one latent [1, 128]')
        if archive.device.type != 'cpu' or archive.dtype != torch.long or archive.ndim != 2 or archive.shape[0] != 1 \
                or not archive.shape[1] or archive.shape[1] % PAGE:
            raise ValueError('archive must be CPU int64 [1, N] with N a positive multiple of 32')
        if query.ndim != 2 or query.shape[0] != 1 or not 1 <= query.shape[1] <= 256 or query.dtype != torch.long:
            raise ValueError('query must be int64 [1, 1..256]')
        view = ByteView(byte_weight, self.special)
        lex = index if index is not None else self.index(archive)

        tail = torch.empty((1, 0), dtype=torch.long)

        def lexical(q, visited):
            ids, _ = lex.select(q, tail)
            if visited:
                ids = ids[~torch.isin(ids, torch.tensor(list(visited), dtype=torch.long))]
            return ids

        provider = AddressProvider(_AddressModel(self.addressing, view), archive, lambda: query.cpu(),
                                   lambda lo, n: archive[:, lo:lo + n], lexical)
        end = archive.shape[1] if position is None else position
        return self.interpret(h, view, provider, end, hops=hops, control=control, stop_policy=stop_policy,
                              transform=transform)

    def interpret(self, h, view, provider, position: int, *, hops=None, control=None, stop_policy=None,
                  transform=None):
        """Bounded evidence hops over an already built address provider."""
        with hop_transform(transform):
            z, trace = self.interpretation(h[:, None, :], view, provider, position, hops=hops or self.hops,
                                           soft=torch.is_grad_enabled(), control=control, stop_policy=stop_policy)
        return z[:, 0], trace
