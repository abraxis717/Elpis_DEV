"""R13 task families: mixed trajectories and retention rows (R12 page schema), and operand lookups with
identity strings (operand page schema).

Operand page schema: the 8-byte cue, the identity in bytes 8..23 and the value in bytes 24..31, both
zero padded. A pointer page's value is the target identity. Identities are strings of 1..3 (held out: 4)
capital letters, split once into disjoint familiar and unseen pools: single letters A..P are familiar and
Q..Z unseen; longer strings are assigned by a hash of their bytes. Values are lowercase ``a..p``. A query
is the identity followed by ``?`` and answered at the ``?``; filler is digits. Identities of one library are
distinct as byte multisets: the frozen (untrained) page encoder is order-blind within its 8-byte groups,
so anagrams would share a key (measured separately as a representation diagnostic).
"""
from __future__ import annotations

import functools
import hashlib
import string

import torch

from . import fixtures as fx
from .fixtures import ASK, DIGITS, EQUALS, BANG, KEYS, NAMESPACE, OTHER_NAMESPACE, SYMBOLS, VALUES

LETTERS = tuple(range(65, 91))
FAMILIAR_LETTERS = tuple(range(65, 81))
UNSEEN_LETTERS = tuple(range(81, 91))
KIND_OFFSET = 100            # new families' kind ids continue after the R12 kinds
OPERAND_HOP1, OPERAND_HOP2, RECALL_LOOKUP, RECALL_CHAIN, UPDATE = range(10, 15)
NEW_KINDS = {OPERAND_HOP1: 'operand1', OPERAND_HOP2: 'operand2', RECALL_LOOKUP: 'recall_lookup',
             RECALL_CHAIN: 'recall_chain', UPDATE: 'update'}
KINDS = fx.KINDS + tuple(NEW_KINDS[i] for i in sorted(NEW_KINDS))


def _unseen_string(s: bytes) -> bool:
    return hashlib.sha256(b'elpis-r13-identity|' + s).digest()[0] % 4 == 0


@functools.lru_cache(maxsize=None)
def pool(length: int, unseen: bool) -> tuple:
    """Identities of ``length`` in one pool; singles split by letter, longer ones by hash."""
    if length == 1:
        return tuple(bytes((c,)) for c in (UNSEEN_LETTERS if unseen else FAMILIAR_LETTERS))
    letters = string.ascii_uppercase.encode()
    every = [b'']
    for _ in range(length):
        every = [p + bytes((c,)) for p in every for c in letters]
    return tuple(s for s in every if _unseen_string(s) == unseen)


def page(namespace: bytes, key: bytes, value: bytes) -> torch.Tensor:
    if len(namespace) != 8 or not 0 < len(key) <= 16 or not 0 < len(value) <= 8:
        raise ValueError('operand page geometry')
    return torch.tensor(list(namespace + key.ljust(16, b'\0') + value.ljust(8, b'\0')), dtype=torch.uint8)


def _sample(g, n: int, items) -> list:
    return [items[i] for i in torch.randint(0, len(items), (n,), generator=g).tolist()]


def _multiset(s: bytes) -> bytes:
    return bytes(sorted(s))


def _distinct(g, count: int, lengths: tuple, unseen: bool, taken: set, alphabet: bytes | None = None) -> list:
    out = []
    while len(out) < count:
        length = lengths[int(torch.randint(0, len(lengths), (), generator=g))]
        if alphabet is None:
            items = pool(length, unseen)
            s = items[int(torch.randint(0, len(items), (), generator=g))]
        else:                                    # R14F: identities over bytes the identity pools never hold
            s = bytes(alphabet[i] for i in torch.randint(0, len(alphabet), (length,), generator=g).tolist())
        if _multiset(s) not in taken:
            taken.add(_multiset(s))
            out.append(s)
    return out


class Library:
    """One row's operand pages: direct identities, pointer identities and distractors."""

    def __init__(self, g, *, direct: int = 12, pointers: int = 4, lengths: tuple = (1, 2, 3), unseen: bool = False,
                 distractors: int = 0, prefix_distractors: int = 0, foreign: int = 0, anagrams: int = 0,
                 alphabet: bytes | None = None):
        taken: set = set()
        if alphabet is not None:
            alphabet = bytes(alphabet)
        self.direct = _distinct(g, direct, lengths, unseen, taken, alphabet)
        self.pointer = _distinct(g, pointers, lengths, unseen, taken, alphabet)
        values = _sample(g, direct, [bytes((v,)) for v in VALUES])
        self.value = dict(zip(self.direct, values))
        targets = torch.randint(0, direct, (pointers,), generator=g).tolist()
        self.points_to = {k: self.direct[t] for k, t in zip(self.pointer, targets)}
        names = list(self.direct) + list(self.pointer)
        pages = [page(NAMESPACE, k, self.value[k]) for k in self.direct]
        pages += [page(NAMESPACE, k, self.points_to[k]) for k in self.pointer]
        # partial matches: identities sharing a prefix with an asked one, never asked themselves
        asked = list(self.direct) + list(self.pointer)
        for i in range(prefix_distractors):
            base = asked[i % len(asked)]
            extra = base + bytes((LETTERS[int(torch.randint(0, len(LETTERS), (), generator=g))],))
            if _multiset(extra) in taken or len(extra) > 16:
                continue
            taken.add(_multiset(extra))
            pages.append(page(NAMESPACE, extra, bytes((VALUES[int(torch.randint(0, 16, (), generator=g))],))))
            names.append(None)
        # R14F competitors: same bytes in another order (the order-blind page encoder gives them equal keys)
        added = 0
        for base in (k for k in asked * 2 if len(set(k)) > 1):
            if added >= anagrams:
                break
            other = bytes(base[i] for i in torch.randperm(len(base), generator=g).tolist())
            if other != base and other not in self.value and other not in self.points_to:
                pages.append(page(NAMESPACE, other, bytes((VALUES[int(torch.randint(0, 16, (), generator=g))],))))
                names.append(None)
                added += 1
        for k in _distinct(g, distractors, lengths, unseen, taken, alphabet):
            pages.append(page(NAMESPACE, k, bytes((VALUES[int(torch.randint(0, 16, (), generator=g))],))))
            names.append(None)
        for i in range(foreign):
            pages.append(page(OTHER_NAMESPACE, asked[i % len(asked)], bytes((VALUES[i % 16],))))
            names.append(None)
        order = torch.randperm(len(pages), generator=g).tolist()
        self.pages = torch.stack([pages[i] for i in order])
        self.index = {names[i]: at for at, i in enumerate(order) if names[i] is not None}

    def answer(self, key: bytes) -> tuple:
        """``(value byte, hops, gold page indices)``."""
        if key in self.value:
            return self.value[key][0], 1, (self.index[key], -1)
        target = self.points_to[key]
        return self.value[target][0], 2, (self.index[key], self.index[target])


def _episode(family: str, rows: int, length: int, pages: torch.Tensor) -> fx.Episode:
    return fx._empty(family, rows, length, pages)


def _stack(pages: list) -> torch.Tensor:
    size = max(p.shape[0] for p in pages)
    padded = [torch.cat((p, torch.zeros(size - len(p), 32, dtype=torch.uint8))) for p in pages]
    return torch.stack(padded)


def _ask(ep, r, t, key: bytes, lib: Library, kind_one: int, kind_two: int, horizon: int = 0) -> None:
    """Write ``key + '?'`` ending at ``t`` and score ``t`` (the identity must fit before it)."""
    n = len(key)
    ep.x[r, t - n:t] = torch.tensor(list(key))
    ep.x[r, t] = ASK
    value, hops, gold = lib.answer(key)
    fx._score(ep, r, t, value, kind_one if hops == 1 else kind_two, horizon)
    ep.hops[r, t] = hops
    ep.gold[r, t] = torch.tensor(gold)


def operand_lookup(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, *, unseen: bool = False,
                   lengths: tuple = (1, 2, 3), queries: int = 5, chain_share: float = 0.4, **library) -> fx.Episode:
    """Identity queries ``key?`` on this row's library; a share of them needs the pointer hop."""
    g = fx._gen(seed)
    libs = [Library(g, lengths=lengths, unseen=unseen, **library) for _ in range(rows)]
    ep = _episode('operand_lookup', rows, length, _stack([lib.pages for lib in libs]))
    ep.x[:] = fx._pick(DIGITS, g, (rows, length))
    for r, lib in enumerate(libs):
        t, asked = max(lengths) + 1, 0
        while asked < queries and t < length:
            use_pointer = float(torch.rand((), generator=g)) < chain_share
            keys = lib.pointer if use_pointer else lib.direct
            key = keys[int(torch.randint(0, len(keys), (), generator=g))]
            t = max(t, len(key))
            if t >= length:
                break
            _ask(ep, r, t, key, lib, OPERAND_HOP1, OPERAND_HOP2)
            asked += 1
            t += max(lengths) + 2 + int(torch.randint(0, 3, (), generator=g))
    return ep


def _shown(seed: int, family: str, rows: int, length: int, *, pointer: bool, kind: int, asks: int = 4,
           unseen: bool = False, lengths: tuple = (1, 2, 3), **library) -> fx.Episode:
    """An identity shown once at the start (``key!``), its value asked later with ``=``."""
    g = fx._gen(seed)
    libs = [Library(g, lengths=lengths, unseen=unseen, **library) for _ in range(rows)]
    ep = _episode(family, rows, length, _stack([lib.pages for lib in libs]))
    ep.x[:] = fx._pick(DIGITS, g, (rows, length))
    for r, lib in enumerate(libs):
        keys = lib.pointer if pointer else lib.direct
        key = keys[int(torch.randint(0, len(keys), (), generator=g))]
        n = len(key)
        ep.x[r, :n] = torch.tensor(list(key))
        ep.x[r, n] = BANG
        value, hops, gold = lib.answer(key)
        ep.write_o[r, n] = True                       # oracle: retain the identity when it ends
        ep.write_e[r, n] = True
        ep.hops[r, n] = hops
        ep.gold[r, n] = torch.tensor(gold)
        earliest = n + 2
        for t in (torch.randperm(length - earliest, generator=g)[:asks] + earliest).tolist():
            ep.x[r, t] = EQUALS
            fx._score(ep, r, t, value, kind, t - n)
    return ep


def recall_lookup(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, **options) -> fx.Episode:
    return _shown(seed, 'recall_lookup', rows, length, pointer=False, kind=RECALL_LOOKUP, **options)


def recall_chain(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, **options) -> fx.Episode:
    """A pointer identity shown at the start: two hops from the retained identity (held out)."""
    return _shown(seed, 'recall_chain', rows, length, pointer=True, kind=RECALL_CHAIN, **options)


def update(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, *, unseen: bool = False,
           lengths: tuple = (1, 2, 3), asks: int = 4, **library) -> fx.Episode:
    """Two identities shown in turn (``key!``); ``=`` asks the value of the most recent one."""
    g = fx._gen(seed)
    libs = [Library(g, lengths=lengths, unseen=unseen, **library) for _ in range(rows)]
    ep = _episode('update', rows, length, _stack([lib.pages for lib in libs]))
    ep.x[:] = fx._pick(DIGITS, g, (rows, length))
    for r, lib in enumerate(libs):
        first, second = [lib.direct[i] for i in torch.randperm(len(lib.direct), generator=g)[:2].tolist()]
        switch = length // 2 + int(torch.randint(-3, 4, (), generator=g))
        shown = []
        for start, key in ((0, first), (switch, second)):
            n = len(key)
            ep.x[r, start:start + n] = torch.tensor(list(key))
            ep.x[r, start + n] = BANG
            value, hops, gold = lib.answer(key)
            ep.write_o[r, start + n] = True
            ep.write_e[r, start + n] = True
            ep.hops[r, start + n] = hops
            ep.gold[r, start + n] = torch.tensor(gold)
            shown.append((start + n, value))
        free = [t for t in range(shown[0][0] + 2, length) if not (switch <= t <= shown[1][0] + 1)]
        for i in torch.randperm(len(free), generator=g)[:asks].tolist():
            t = free[i]
            at, value = shown[1] if t > shown[1][0] else shown[0]
            ep.x[r, t] = EQUALS
            fx._score(ep, r, t, value, UPDATE, t - at)
    return ep


def mixed(seed: int, rows: int = fx.ROWS, length: int = 48, *, direct_keys=KEYS, **context) -> fx.Episode:
    """One trajectory with several kinds (R12 schema): a register letter at position 0 (asked with ``?``),
    a delayed key at position 1 (asked with ``=``), lookups at their key bytes and local arithmetic."""
    g = fx._gen(seed)
    contexts = [fx._Context(g, 0, direct_keys=direct_keys, **context) for _ in range(rows)]
    ep = _episode('mixed', rows, length, torch.stack([c.pages for c in contexts]))
    ep.x[:] = fx._pick(SYMBOLS, g, (rows, length))
    for r, c in enumerate(contexts):
        letter = int(fx._pick(VALUES, g))
        ep.x[r, 0] = letter
        ep.write_o[r, 0] = True
        key = c.direct[int(torch.randint(0, len(c.direct), (), generator=g))]
        value, hops, gold = c.answer(key)
        ep.x[r, 1] = key
        ep.hops[r, 1] = hops
        ep.write_e[r, 1] = True
        ep.gold[r, 1] = torch.tensor(gold)
        slots = (torch.randperm(length - 4, generator=g) + 4).tolist()
        for t in slots[:4]:
            ep.x[r, t] = ASK
            fx._score(ep, r, t, letter, fx.REGISTER, t)
        for t in slots[4:8]:
            ep.x[r, t] = EQUALS
            fx._score(ep, r, t, value, fx.DELAYED, t - 1)
        for t in slots[8:16]:
            key2 = c.direct[int(torch.randint(0, len(c.direct), (), generator=g))]
            value2, hops2, gold2 = c.answer(key2)
            ep.x[r, t] = key2
            fx._score(ep, r, t, value2, fx.HOP1)
            ep.hops[r, t] = hops2
            ep.gold[r, t] = torch.tensor(gold2)
        fx._local_targets(ep, r)
    return ep


def retain(seed: int, horizon: int, rows: int = fx.ROWS, **context) -> fx.Episode:
    """A register letter at position 0, asked once at position ``horizon`` exactly."""
    g = fx._gen(seed)
    pages = torch.stack([fx._Context(g, 0, **context).pages for _ in range(rows)])
    ep = _episode('retain', rows, horizon + 1, pages)
    ep.x[:] = fx._pick(DIGITS, g, (rows, horizon + 1))
    for r in range(rows):
        letter = int(fx._pick(VALUES, g))
        ep.x[r, 0] = letter
        ep.write_o[r, 0] = True
        ep.x[r, horizon] = ASK
        fx._score(ep, r, horizon, letter, fx.REGISTER, horizon)
    return ep


FAMILIES = dict(fx.FAMILIES, **{f.__name__: f for f in (operand_lookup, recall_lookup, recall_chain, update, mixed)})


def training_episode(seed: int, step: int, families: tuple, **options):
    if not 0 <= step < fx.HELD_OFFSET:
        raise ValueError('training step outside the training seed range')
    family = families[step % len(families)]
    return FAMILIES[family](seed * 1_000_000 + step, **options)


def heldout(family: str, seed: int, count: int = 4, **options) -> list:
    if family in fx.FAMILIES:
        return fx.heldout(family, seed, count, **options)
    base = seed * 1_000_000 + fx.HELD_OFFSET + 20_000 + 1000 * list(FAMILIES).index(family)
    return [FAMILIES[family](base + i, **options) for i in range(count)]
