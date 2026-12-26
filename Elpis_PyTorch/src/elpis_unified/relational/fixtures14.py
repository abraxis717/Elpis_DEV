"""R14 memory task families (R12 page schema).

Markers: ``k:v`` stores, ``k/`` asks the latest value of ``k`` (answered at ``/``), ``k-`` erases it (a later
``k/`` answers ``.``); ``?``, ``!`` and ``=`` are the R12 queries. Keys are ``A..P`` (``Q..Z`` are never keys in
training), values ``a..p`` drawn per episode, filler digits. Contextual identities are two bytes ``XY`` that
share a byte or reverse each other, so an address made from one byte cannot separate them.

Every episode is annotated with the operations an oracle would perform (``ops``): used to supervise the
controller in training and by the oracle diagnostic arm, never by a learned controller's serving decisions.
"""
from __future__ import annotations

import dataclasses

import torch

from . import fixtures as fx
from . import fixtures13
from .fixtures import BANG, DIGITS, EQUALS, KEYS, SYMBOLS, UNSEEN_KEYS, VALUES
from .memory_control import KEY_SOURCES, VALUE_SOURCES

STORE, QUERY, ERASE, NULL, ASK = ord(':'), ord('/'), ord('-'), ord('.'), ord('?')
ASSOC, OVERWRITTEN, ERASED, CONTEXT = range(15, 19)
NEW_KINDS = {ASSOC: 'assoc', OVERWRITTEN: 'overwritten', ERASED: 'erased', CONTEXT: 'contextual'}
KINDS = fixtures13.KINDS + tuple(NEW_KINDS[i] for i in sorted(NEW_KINDS))
K = {name: i for i, name in enumerate(KEY_SOURCES)}
V = {name: i for i, name in enumerate(VALUE_SOURCES)}
CONTEXT_FIRST, CONTEXT_SECOND = tuple(range(65, 69)), tuple(range(69, 73))     # 'A'..'D', 'E'..'H'


@dataclasses.dataclass
class MemoryEpisode(fx.Episode):
    ops: dict | None = None


def _ops(rows: int, length: int) -> dict:
    zeros = lambda dtype: torch.zeros(rows, length, dtype=dtype)       # noqa: E731
    return {'write': zeros(torch.bool), 'erase': zeros(torch.bool), 'read': zeros(torch.bool),
            'key': zeros(torch.long), 'read_key': zeros(torch.long), 'value': zeros(torch.long)}


def annotate(ep: fx.Episode, ops: dict | None = None) -> MemoryEpisode:
    fields = {f.name: getattr(ep, f.name) for f in dataclasses.fields(fx.Episode)}
    return MemoryEpisode(**fields, ops=_ops(*ep.x.shape) if ops is None else ops)


def _write(ops, r, t, key: str, value: str = 'cur') -> None:
    ops['write'][r, t], ops['key'][r, t], ops['value'][r, t] = True, K[key], V[value]


def _erase(ops, r, t, key: str = 'prev') -> None:
    ops['erase'][r, t], ops['key'][r, t] = True, K[key]


def _read(ops, r, t, key: str) -> None:
    ops['read'][r, t], ops['read_key'][r, t] = True, K[key]


def _rand(g, n: int) -> int:
    return int(torch.randint(0, n, (), generator=g))


def _choose(g, items, n: int) -> list:
    return [items[i] for i in torch.randperm(len(items), generator=g)[:n].tolist()]


def _place(g, events: list, length: int, start: int = 0) -> list:
    """Start positions of ``events`` (lengths) in order from ``start``, with random filler gaps that fit."""
    spare = length - start - sum(events)
    if spare < 0:
        raise ValueError(f'{sum(events)} bytes of events do not fit in {length - start} positions')
    cuts = sorted(torch.randint(0, spare + 1, (len(events),), generator=g).tolist())
    at, used, out = start, 0, []
    for size, cut in zip(events, cuts):
        out.append(at + cut + used)
        used += size
    return out


def _schedule(g, writes: list, later: list, queries: int) -> list:
    """A random interleaving: ``writes`` (store events) first of their key, then ``later`` events (overwrites,
    erasures) and ``queries`` queries of keys already stored, every key queried at least once after its last
    change."""
    pending, changes = list(writes), list(later)
    stored: list = []
    out: list = []
    asked = 0
    while pending or changes or asked < queries:
        choices = []
        if pending:
            choices += ['store'] * 3
        if changes and any(k == changes[0][1] for k in stored):
            choices += ['change'] * 2
        if stored and asked < queries:
            choices += ['query'] * 2
        if not choices:
            break
        kind = choices[_rand(g, len(choices))]
        if kind == 'store':
            event = pending.pop(0)
            stored.append(event[1])
        elif kind == 'change':
            event = changes.pop(0)
        else:
            event = ('query', stored[_rand(g, len(stored))])
            asked += 1
        out.append(event)
    changed = {}
    for i, event in enumerate(out):
        if event[0] != 'query':
            changed[event[1]] = i
    for key, at in changed.items():
        if not any(e == ('query', key) for e in out[at + 1:]):
            out.append(('query', key))
    return out


def _store_tasks(seed: int, family: str, rows: int, length: int | None, load: int, *, keys=KEYS,
                 overwrite: bool = False, erase: bool = False, queries: int | None = None) -> MemoryEpisode:
    if not 1 <= load <= len(keys):
        raise ValueError('load')
    g = fx._gen(seed)
    queries = load if queries is None else queries
    size = max(48, 7 * load + 20) if length is None else length
    pages = torch.stack([fx._Context(g, 0).pages for _ in range(rows)])
    ep = fx._empty(family, rows, size, pages)
    ep.x[:] = fx._pick(DIGITS, g, (rows, size))
    ops = _ops(rows, size)
    for r in range(rows):
        chosen = _choose(g, keys, load)
        value = {k: int(fx._pick(VALUES, g)) for k in chosen}
        writes = [('store', k) for k in chosen]
        later = []
        if overwrite:
            later = [('store', k) for k in _choose(g, chosen, 1 + _rand(g, load))]
        if erase:
            later = [('erase', k) for k in _choose(g, chosen, 1 + _rand(g, max(1, load - 1)))]
        events = _schedule(g, writes, later, queries)
        sizes = [3 if e[0] == 'store' else 2 for e in events]
        total = sum(sizes)
        while total > size:                                      # drop surplus queries, newest first
            i = max(i for i, e in enumerate(events) if e[0] == 'query')
            total -= sizes.pop(i)
            events.pop(i)
        current: dict = {}
        stored_once: set = set()
        for at, (kind, key) in zip(_place(g, sizes, size), events):
            ep.x[r, at] = key
            if kind == 'store':
                if key in stored_once:                                 # an overwrite: a new value
                    choices = [v for v in VALUES if v != value[key]]
                    value[key] = choices[_rand(g, len(choices))]
                ep.x[r, at + 1], ep.x[r, at + 2] = STORE, value[key]
                _write(ops, r, at + 2, 'back2', 'cur')
                current[key] = (value[key], OVERWRITTEN if key in stored_once else ASSOC, at + 2)
                stored_once.add(key)
            elif kind == 'erase':
                ep.x[r, at + 1] = ERASE
                _erase(ops, r, at + 1, 'prev')
                current[key] = (NULL, ERASED, at + 1)
            else:
                ep.x[r, at + 1] = QUERY
                target, task, since = current[key]
                fx._score(ep, r, at + 1, target, task, at + 1 - since)
                _read(ops, r, at + 1, 'prev')
    return annotate(ep, ops)


def assoc(seed: int, rows: int = fx.ROWS, length: int | None = None, *, load: int = 4, unseen: bool = False,
          queries: int | None = None) -> MemoryEpisode:
    return _store_tasks(seed, 'assoc', rows, length, load, keys=UNSEEN_KEYS if unseen else KEYS, queries=queries)


def overwrite(seed: int, rows: int = fx.ROWS, length: int | None = None, *, load: int = 3) -> MemoryEpisode:
    return _store_tasks(seed, 'overwrite', rows, length, load, overwrite=True)


def erase(seed: int, rows: int = fx.ROWS, length: int | None = None, *, load: int = 3) -> MemoryEpisode:
    return _store_tasks(seed, 'erase', rows, length, load, erase=True)


def register(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, asks: int = 6) -> MemoryEpisode:
    ep = annotate(fx.register(seed, rows, length, asks))
    for r in range(rows):
        _write(ep.ops, r, 0, 'const0', 'cur')
        for t in (ep.x[r] == ASK).nonzero()[:, 0].tolist():
            _read(ep.ops, r, t, 'const0')
    return ep


def retain(seed: int, rows: int = fx.ROWS, length: int | None = None, *, horizon: int | None = None) -> MemoryEpisode:
    g = fx._gen(seed + 7919)
    horizon = 4 + _rand(g, 45) if horizon is None else horizon
    ep = annotate(fixtures13.retain(seed, horizon, rows))
    for r in range(rows):
        _write(ep.ops, r, 0, 'const0', 'cur')
        _read(ep.ops, r, horizon, 'const0')
    return ep


def _held(ep: MemoryEpisode, position: int, mark: int) -> MemoryEpisode:
    """The key at ``position``: store the value its page holds under a constant address, read it at ``mark``."""
    for r in range(ep.rows()):
        _write(ep.ops, r, position, 'const1', 'retrieved')
        for t in (ep.x[r] == mark).nonzero()[:, 0].tolist():
            _read(ep.ops, r, t, 'const1')
    return ep


def register_lookup(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH) -> MemoryEpisode:
    return _held(annotate(fx.register_lookup(seed, rows, length)), 0, BANG)


def delayed(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH) -> MemoryEpisode:
    return _held(annotate(fx.delayed(seed, rows, length)), 1, EQUALS)


def local(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH) -> MemoryEpisode:
    return annotate(fx.local(seed, rows, length))


def lookup(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, **context) -> MemoryEpisode:
    return annotate(fx.lookup(seed, rows, length, **context))


def memory_mixed(seed: int, rows: int = fx.ROWS, length: int = 64) -> MemoryEpisode:
    """One trajectory: a register letter at position 0, stored and overwritten and erased associations, their
    queries, register queries, bare-key lookups answered by retrieval and local symbol pairs."""
    g = fx._gen(seed)
    contexts = [fx._Context(g, 0) for _ in range(rows)]
    ep = fx._empty('memory_mixed', rows, length, torch.stack([c.pages for c in contexts]))
    ep.x[:] = fx._pick(DIGITS, g, (rows, length))
    ops = _ops(rows, length)
    for r, context in enumerate(contexts):
        letter = int(fx._pick(VALUES, g))
        ep.x[r, 0] = letter
        _write(ops, r, 0, 'const0', 'cur')
        chosen = _choose(g, KEYS, 3)
        value = {k: int(fx._pick(VALUES, g)) for k in chosen}
        events = _schedule(g, [('store', k) for k in chosen], [('store', chosen[0]), ('erase', chosen[1])], 3)
        extras = [('ask', None)] * 2 + [('lookup', None)] * 3 + [('symbols', None)] * 2
        for event in extras:
            events.insert(_rand(g, len(events) + 1), event)
        sizes = [{'store': 3, 'erase': 2, 'query': 2, 'ask': 1, 'lookup': 1, 'symbols': 3}[e[0]] for e in events]
        while sum(sizes) > length - 1:
            i = max(i for i, e in enumerate(events) if e[0] in ('symbols', 'lookup'))
            sizes.pop(i)
            events.pop(i)
        current: dict = {}
        stored_once: set = set()
        for at, (kind, key) in zip(_place(g, sizes, length, start=1), events):
            if kind == 'ask':
                ep.x[r, at] = ASK
                fx._score(ep, r, at, letter, fx.REGISTER, at)
                _read(ops, r, at, 'const0')
                continue
            if kind == 'lookup':
                key = KEYS[_rand(g, len(KEYS))]
                target, hops, gold = context.answer(key)
                ep.x[r, at] = key
                fx._score(ep, r, at, target, fx.HOP1)
                ep.hops[r, at], ep.gold[r, at] = hops, torch.tensor(gold)
                continue
            if kind == 'symbols':
                ep.x[r, at:at + 3] = fx._pick(SYMBOLS, g, (3,))
                continue
            ep.x[r, at] = key
            if kind == 'store':
                if key in stored_once:
                    choices = [v for v in VALUES if v != value[key]]
                    value[key] = choices[_rand(g, len(choices))]
                ep.x[r, at + 1], ep.x[r, at + 2] = STORE, value[key]
                _write(ops, r, at + 2, 'back2', 'cur')
                current[key] = (value[key], OVERWRITTEN if key in stored_once else ASSOC, at + 2)
                stored_once.add(key)
            elif kind == 'erase':
                ep.x[r, at + 1] = ERASE
                _erase(ops, r, at + 1, 'prev')
                current[key] = (NULL, ERASED, at + 1)
            else:
                ep.x[r, at + 1] = QUERY
                target, task, since = current[key]
                fx._score(ep, r, at + 1, target, task, at + 1 - since)
                _read(ops, r, at + 1, 'prev')
        fx._local_targets(ep, r)
    return annotate(ep, ops)


def contextual(seed: int, rows: int = fx.ROWS, length: int = 48, *, queries: int = 6,
               reversal: bool | None = None) -> MemoryEpisode:
    """Four two-byte identities: either two share each second byte, or two pairs reverse each other."""
    g = fx._gen(seed)
    pages = torch.stack([fx._Context(g, 0).pages for _ in range(rows)])
    ep = fx._empty('contextual', rows, length, pages)
    ep.x[:] = fx._pick(DIGITS, g, (rows, length))
    ops = _ops(rows, length)
    for r in range(rows):
        flip = bool(_rand(g, 2)) if reversal is None else reversal
        if flip:
            a, b, c, d = _choose(g, KEYS, 4)
            identities = [(a, b), (b, a), (c, d), (d, c)]
        else:
            firsts, seconds = _choose(g, CONTEXT_FIRST, 4), _choose(g, CONTEXT_SECOND, 2)
            identities = [(firsts[0], seconds[0]), (firsts[1], seconds[0]), (firsts[2], seconds[1]),
                          (firsts[3], seconds[1])]
        value = {k: v for k, v in zip(identities, _choose(g, VALUES, 4))}
        events = _schedule(g, [('store', k) for k in identities], [], queries)
        sizes = [4 if e[0] == 'store' else 3 for e in events]
        while sum(sizes) > length:
            i = max(i for i, e in enumerate(events) if e[0] == 'query')
            sizes.pop(i)
            events.pop(i)
        stored: dict = {}
        for at, (kind, key) in zip(_place(g, sizes, length), events):
            ep.x[r, at], ep.x[r, at + 1] = key
            if kind == 'store':
                ep.x[r, at + 2], ep.x[r, at + 3] = STORE, value[key]
                _write(ops, r, at + 3, 'back2', 'cur')
                stored[key] = at + 3
            else:
                ep.x[r, at + 2] = QUERY
                fx._score(ep, r, at + 2, value[key], CONTEXT, at + 2 - stored[key])
                _read(ops, r, at + 2, 'prev')
    return annotate(ep, ops)


def chain(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, **context) -> MemoryEpisode:
    return annotate(fx.chain(seed, rows, length, **context))


def register_chain(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, **context) -> MemoryEpisode:
    """R12's held-out composition: a pointer identity shown once, its final value asked later (never trained)."""
    return annotate(fx.register_chain(seed, rows, length, **context))


def temporal(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH) -> MemoryEpisode:
    return annotate(fx.temporal(seed, rows, length))


def geometric(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH) -> MemoryEpisode:
    return annotate(fx.geometric(seed, rows, length))


def operand_lookup(seed: int, rows: int = fx.ROWS, length: int = fx.LENGTH, **options) -> MemoryEpisode:
    """R13 identity lookups (operand page schema), no memory operation."""
    return annotate(fixtures13.operand_lookup(seed, rows, length, **options))


FAMILIES = {f.__name__: f for f in (assoc, overwrite, erase, register, retain, register_lookup, delayed, local,
                                    lookup, memory_mixed, contextual, chain, register_chain, temporal, geometric,
                                    operand_lookup)}
# R14J: the integrated arms train retrieval composition and the temporal and geometric signals beside memory
INTEGRATED_MIX = ('assoc', 'lookup', 'overwrite', 'local', 'erase', 'chain', 'register', 'retain', 'local', 'lookup',
                  'register_lookup', 'delayed', 'assoc', 'chain', 'temporal', 'geometric')
# the R13 training mix discovers retrieval and local prediction from about half of its steps; the memory mix keeps
# lookup and local at comparable shares (first calibration: at one in ten each they stayed at chance, with or
# without the controller)
MEMORY_MIX = ('assoc', 'lookup', 'overwrite', 'local', 'erase', 'lookup', 'register', 'retain', 'local', 'lookup',
              'register_lookup', 'delayed', 'assoc', 'lookup')
STORE_FAMILIES = ('assoc', 'overwrite', 'erase')

# the held-out evaluation suite: name -> (family, options, episodes)
EVALUATION = {**{f'assoc{n}': ('assoc', {'load': n}, 4) for n in (1, 2, 4, 8, 16)},
              'overwrite': ('overwrite', {}, 4), 'erase': ('erase', {}, 4), 'register': ('register', {}, 4),
              **{f'retain{h}': ('retain', {'horizon': h}, 8) for h in (1, 4, 16, 64, 128, 256, 512)},
              'register_lookup': ('register_lookup', {}, 4), 'delayed': ('delayed', {}, 4),
              'local': ('local', {}, 4), 'lookup': ('lookup', {}, 4), 'memory_mixed': ('memory_mixed', {}, 4),
              'assoc_unseen': ('assoc', {'load': 4, 'unseen': True}, 4),
              'contextual': ('contextual', {}, 8), 'contextual_reversed': ('contextual', {'reversal': True}, 8),
              'contextual_shared': ('contextual', {'reversal': False}, 8)}
# R14J: the integrated suite; the shared names keep their held-out seeds
INTEGRATED_EVALUATION = {**EVALUATION, 'chain': ('chain', {}, 4), 'register_chain': ('register_chain', {}, 4),
                         'temporal': ('temporal', {}, 4), 'geometric': ('geometric', {}, 4),
                         'lookup_64': ('lookup', {'distractors': 48}, 4),
                         'chain_64': ('chain', {'distractors': 48}, 4),
                         'lookup_256': ('lookup', {'distractors': 240}, 2),
                         'operand_unseen': ('operand_lookup', {'unseen': True, 'chain_share': 0.0}, 4),
                         'operand_unseen_two_hop': ('operand_lookup', {'unseen': True, 'chain_share': 1.0}, 4)}


def heldout(name: str, seed: int, evaluation: dict = EVALUATION) -> list:
    """The held-out episodes of one evaluation entry (seeds disjoint from training)."""
    family, options, count = evaluation[name]
    base = seed * 1_000_000 + fx.HELD_OFFSET + 40_000 + 1000 * list(evaluation).index(name)
    return [FAMILIES[family](base + i, **options) for i in range(count)]
