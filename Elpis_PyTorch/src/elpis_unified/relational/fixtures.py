"""Synthetic task families for relational learning, each with an oracle plan.

The answer of every scored position sits behind a specific relationship:

=================  =======================================================  =====================
family             where the answer is                                      needed relationships
=================  =======================================================  =====================
local              current and previous byte                                direct action only
lookup             value of the key just shown, on a resident page          retrieval (1 hop)
chain              value of a pointer key: the page names another key       retrieval, 2 hops
register           a letter shown once at position 0                        publish/recall or ERSA
register_lookup    value of a key shown once at position 0                  retrieval + recall
delayed            value of a key glimpsed at position 1                    retrieval, publish, recall
temporal           symbol shifted by the sign of a published signal         temporal or geometry
geometric          the same, signal carried only by the conditioned state   geometry
register_chain     pointer key shown at position 0 (held out of training)   2 hops + recall
=================  =======================================================  =====================

Keys are letters, values are letters or (for pointers) other keys; every
association, page order and position is drawn per row from the seed, so the
answers cannot be memorized. Pages carry the context namespace as their 8-byte
cue, the key in bytes 8..23 and the value in bytes 24..31 (the carrier's read
returns the byte code of byte 24). Training and held-out seeds never overlap.
These fixtures show whether a relationship is used; they say nothing about
generalization beyond them.
"""
from __future__ import annotations

import dataclasses

import torch

NAMESPACE = b'CTXT:ns0'
OTHER_NAMESPACE = b'CTXT:zz9'
KEYS = tuple(range(65, 81))             # 'A'..'P'
UNSEEN_KEYS = tuple(range(81, 89))      # 'Q'..'X': never queried in training
VALUES = tuple(range(97, 113))          # 'a'..'p'
SYMBOLS = tuple(range(113, 123))        # 'q'..'z' (local arithmetic)
DIGITS = tuple(range(48, 58))
ASK, BANG, EQUALS = ord('?'), ord('!'), ord('=')

ROWS, LENGTH, PAGES = 8, 32, 16
HELD_OFFSET = 500_000                   # training step seeds stay below this

# position kinds (for per-kind accuracy)
FILLER, LOCAL, HOP1, HOP2, REGISTER, REGISTER_LOOKUP, DELAYED, TEMPORAL, GEOMETRIC, COMPOSED = range(10)
KINDS = ('filler', 'local', 'lookup1', 'lookup2', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric',
         'register_chain')
# chance accuracy of each scored kind (uniform guess over its answer alphabet)
CHANCE = {LOCAL: 1 / len(SYMBOLS), HOP1: 1 / len(VALUES), HOP2: 1 / len(VALUES), REGISTER: 1 / len(VALUES),
          REGISTER_LOOKUP: 1 / len(VALUES), DELAYED: 1 / len(VALUES), TEMPORAL: 0.5 / 1, GEOMETRIC: 0.5,
          COMPOSED: 1 / len(VALUES)}


@dataclasses.dataclass
class Episode:
    family: str
    x: torch.Tensor                      # int64 [B, T] bytes
    y: torch.Tensor                      # int64 [B, T] target bytes
    mask: torch.Tensor                   # bool [B, T] scored positions
    kind: torch.Tensor                   # int8 [B, T]
    pages: torch.Tensor                  # uint8 [B, P, 32] resident candidate pages
    signal: torch.Tensor | None          # float [B] in [-1, 1], conditions the recurrent state
    published: bool                      # the temporal interface sees the publication
    hops: torch.Tensor                   # int8 [B, T] oracle retrieval hops
    write_o: torch.Tensor                # bool [B, T] oracle orientation publications
    write_e: torch.Tensor                # bool [B, T] oracle evidence publications
    gold: torch.Tensor                   # int64 [B, T, 2] oracle page per hop (-1 none)
    horizon: torch.Tensor                # int64 [B, T] positions since the needed information appeared

    def rows(self) -> int:
        return len(self.x)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _pick(options, g, size=()):
    index = torch.randint(0, len(options), size, generator=g)
    table = torch.tensor(options)
    return table[index]


def make_page(namespace: bytes, key: int, value: int) -> torch.Tensor:
    return torch.tensor(list(namespace) + [key] * 16 + [value] * 8, dtype=torch.uint8)


class _Context:
    """One row's resident pages: direct keys (value letters), optionally pointer keys, and distractors."""

    def __init__(self, g, pointers: int, *, distractors: int = 0, foreign: int = 0, direct_keys=KEYS,
                 size: int | None = None):
        order = [direct_keys[i] for i in torch.randperm(len(direct_keys), generator=g).tolist()]
        if size is not None:                                  # fewer keys on the pages (curriculum)
            if not 1 <= size <= len(order):
                raise ValueError('context size')
            pointers = min(size - 1, max(1, pointers * size // len(order))) if pointers and size > 1 else 0
            order = order[:size]
        self.direct = order[:len(order) - pointers]
        self.pointer = order[len(order) - pointers:]
        values = _pick(VALUES, g, (len(self.direct),)).tolist()
        self.value = dict(zip(self.direct, values))
        targets = torch.randint(0, len(self.direct), (len(self.pointer),), generator=g).tolist()
        self.points_to = {k: self.direct[t] for k, t in zip(self.pointer, targets)}
        pages = [make_page(NAMESPACE, k, self.value[k]) for k in self.direct]
        pages += [make_page(NAMESPACE, k, self.points_to[k]) for k in self.pointer]
        names = list(self.direct) + list(self.pointer)
        for i in range(distractors):                                          # same cue, keys never asked
            key = UNSEEN_KEYS[i % len(UNSEEN_KEYS)]
            pages.append(make_page(NAMESPACE, key, int(_pick(VALUES, g))))
            names.append(None)
        for i in range(foreign):                                              # another namespace
            pages.append(make_page(OTHER_NAMESPACE, KEYS[i % len(KEYS)], int(_pick(VALUES, g))))
            names.append(None)
        perm = torch.randperm(len(pages), generator=g).tolist()
        self.pages = torch.stack([pages[i] for i in perm])
        self.index = {names[i]: at for at, i in enumerate(perm) if names[i] is not None}

    def answer(self, key: int) -> tuple:
        """``(value, hops, gold page indices)`` of a key, following at most one pointer."""
        if key in self.value:
            return self.value[key], 1, (self.index[key], -1)
        target = self.points_to[key]
        return self.value[target], 2, (self.index[key], self.index[target])


def _empty(family: str, rows: int, length: int, pages: torch.Tensor, signal=None, published=False) -> Episode:
    zeros = torch.zeros(rows, length, dtype=torch.long)
    return Episode(family, zeros.clone(), zeros.clone(), torch.zeros(rows, length, dtype=torch.bool),
                   torch.zeros(rows, length, dtype=torch.int8), pages, signal, published,
                   torch.zeros(rows, length, dtype=torch.int8), torch.zeros(rows, length, dtype=torch.bool),
                   torch.zeros(rows, length, dtype=torch.bool), torch.full((rows, length, 2), -1),
                   zeros.clone())


def _score(ep: Episode, r: int, t: int, target: int, kind: int, horizon: int = 0) -> None:
    ep.y[r, t], ep.mask[r, t], ep.kind[r, t], ep.horizon[r, t] = target, True, kind, horizon


def _local_targets(ep: Episode, r: int) -> None:
    """Arithmetic on two consecutive symbols wherever no other target is set."""
    index = {s: i for i, s in enumerate(SYMBOLS)}
    for t in range(1, ep.x.shape[1]):
        a, b = int(ep.x[r, t - 1]), int(ep.x[r, t])
        if a in index and b in index and not ep.mask[r, t]:
            _score(ep, r, t, SYMBOLS[(index[a] + index[b]) % len(SYMBOLS)], LOCAL)


def local(seed: int, rows: int = ROWS, length: int = LENGTH, **context) -> Episode:
    g = _gen(seed)
    pages = torch.stack([_Context(g, 0, **context).pages for _ in range(rows)])
    ep = _empty('local', rows, length, pages)
    ep.x[:] = _pick(SYMBOLS, g, (rows, length))
    for r in range(rows):
        _local_targets(ep, r)
    return ep


def _queries(seed: int, family: str, pointers: int, rows: int, length: int, rate: float = 0.25,
             keys=None, **context) -> Episode:
    g = _gen(seed)
    contexts = [_Context(g, pointers, **context) for _ in range(rows)]
    ep = _empty(family, rows, length, torch.stack([c.pages for c in contexts]))
    ep.x[:] = _pick(SYMBOLS, g, (rows, length))
    for r, c in enumerate(contexts):
        askable = list(c.direct) + list(c.pointer) if keys is None else list(keys)
        for t in range(length):
            if float(torch.rand((), generator=g)) >= rate:
                continue
            key = askable[int(torch.randint(0, len(askable), (), generator=g))]
            value, hops, gold = c.answer(key)
            ep.x[r, t] = key
            _score(ep, r, t, value, HOP1 if hops == 1 else HOP2)
            ep.hops[r, t] = hops
            ep.gold[r, t] = torch.tensor(gold)
        _local_targets(ep, r)
    return ep


def lookup(seed: int, rows: int = ROWS, length: int = LENGTH, **context) -> Episode:
    return _queries(seed, 'lookup', 0, rows, length, **context)


def chain(seed: int, rows: int = ROWS, length: int = LENGTH, **context) -> Episode:
    return _queries(seed, 'chain', 8, rows, length, **context)


def register(seed: int, rows: int = ROWS, length: int = LENGTH, asks: int = 6, **context) -> Episode:
    g = _gen(seed)
    pages = torch.stack([_Context(g, 0, **context).pages for _ in range(rows)])
    ep = _empty('register', rows, length, pages)
    ep.x[:] = _pick(DIGITS, g, (rows, length))
    for r in range(rows):
        letter = int(_pick(VALUES, g))
        ep.x[r, 0] = letter
        ep.write_o[r, 0] = True
        for t in (torch.randperm(length - 1, generator=g)[:asks] + 1).tolist():
            ep.x[r, t] = ASK
            _score(ep, r, t, letter, REGISTER, t)
    return ep


def _held_key(seed: int, family: str, pointers: int, rows: int, length: int, kind: int, position: int, mark: int,
              asks: int = 6, **context) -> Episode:
    """A key shown once at ``position``; its value asked later by ``mark``."""
    g = _gen(seed)
    contexts = [_Context(g, pointers, **context) for _ in range(rows)]
    ep = _empty(family, rows, length, torch.stack([c.pages for c in contexts]))
    ep.x[:] = _pick(DIGITS, g, (rows, length))
    for r, c in enumerate(contexts):
        askable = list(c.pointer) if pointers else list(c.direct)
        key = askable[int(torch.randint(0, len(askable), (), generator=g))]
        value, hops, gold = c.answer(key)
        ep.x[r, position] = key
        ep.hops[r, position] = hops
        ep.write_e[r, position] = True
        ep.gold[r, position] = torch.tensor(gold)
        earliest = position + 2
        for t in (torch.randperm(length - earliest, generator=g)[:asks] + earliest).tolist():
            ep.x[r, t] = mark
            _score(ep, r, t, value, kind, t - position)
    return ep


def register_lookup(seed: int, rows: int = ROWS, length: int = LENGTH, **context) -> Episode:
    return _held_key(seed, 'register_lookup', 0, rows, length, REGISTER_LOOKUP, 0, BANG, **context)


def delayed(seed: int, rows: int = ROWS, length: int = LENGTH, **context) -> Episode:
    return _held_key(seed, 'delayed', 0, rows, length, DELAYED, 1, EQUALS, asks=4, **context)


def register_chain(seed: int, rows: int = ROWS, length: int = LENGTH, **context) -> Episode:
    return _held_key(seed, 'register_chain', 8, rows, length, COMPOSED, 0, BANG, **context)


def _shifted(seed: int, family: str, published: bool, kind: int, rows: int, length: int, **context) -> Episode:
    g = _gen(seed)
    pages = torch.stack([_Context(g, 0, **context).pages for _ in range(rows)])
    sign = torch.tensor([1, -1]).repeat((rows + 1) // 2)[:rows][torch.randperm(rows, generator=g)]
    ep = _empty(family, rows, length, pages, signal=sign.float(), published=published)
    ep.x[:] = _pick(SYMBOLS, g, (rows, length))
    index = {s: i for i, s in enumerate(SYMBOLS)}
    for r in range(rows):
        for t in range(length):
            _score(ep, r, t, SYMBOLS[(index[int(ep.x[r, t])] + int(sign[r])) % len(SYMBOLS)], kind)
    return ep


def temporal(seed: int, rows: int = ROWS, length: int = LENGTH, **context) -> Episode:
    return _shifted(seed, 'temporal', True, TEMPORAL, rows, length, **context)


def geometric(seed: int, rows: int = ROWS, length: int = LENGTH, **context) -> Episode:
    return _shifted(seed, 'geometric', False, GEOMETRIC, rows, length, **context)


FAMILIES = {f.__name__: f for f in (local, lookup, chain, register, register_lookup, delayed, temporal, geometric,
                                    register_chain)}
TRAIN_FAMILIES = ('local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric')
# the training mix: retrieval, two-hop and recall, which need more examples to be discovered, come more often
TRAIN_MIX = ('lookup', 'local', 'chain', 'lookup', 'register', 'chain', 'lookup', 'register_lookup', 'register',
             'delayed', 'temporal', 'geometric')
HELD_OUT_COMPOSITIONS = ('register_chain',)


def training_episode(seed: int, step: int, families=TRAIN_MIX, **options) -> Episode:
    if not 0 <= step < HELD_OFFSET:
        raise ValueError('training step outside the training seed range')
    family = families[step % len(families)]
    return FAMILIES[family](seed * 1_000_000 + step, **options)


def heldout(family: str, seed: int, count: int = 4, **options) -> list:
    return [FAMILIES[family](seed * 1_000_000 + HELD_OFFSET + 1000 * list(FAMILIES).index(family) + i, **options)
            for i in range(count)]
