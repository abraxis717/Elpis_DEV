"""R15 task families (R12 page schema: 8-byte cue, key bytes 8..23, value bytes 24..31).

=========== =======================================================================
chase       follow pointers from the shown node to the first terminal value (1..16)
walk        a count byte, then a node: the node that many pointers ahead (cycles)
relation    item->owner->employer->city, person->home city, person->owned item;
            a marker byte names the question
join        two keys' values combined: one kept at its position, one read later
held        a key shown once; after a context edit, its current value ('!') or the
            value it had then ('$')
unresolved  a missing link, a self loop or a 17-read chain: 'unresolved' is correct
pair        a two-byte value emitted over two positions
redirect    K1 K2: K2's value, unless it is a redirect mark; then K1's (needs fresh evidence
            after the first hypothesis; the marked case is taught as an orientation revision)
=========== =======================================================================

Episodes carry the oracle path, depth, status and acceptable orient sources. These are used for training
supervision, diagnostics and scoring only: no serving code reads them. Original R12/R14 families are adapted to
the same fields by ``adapt``; their generators are unchanged.
"""
from __future__ import annotations

import dataclasses

import torch

from ..relational import fixtures as fx
from ..relational import fixtures14 as f14

NODES = tuple(range(65, 89))              # 'A'..'X': pointer identities
HELD_NODES = (89, 90)                     # 'Y', 'Z': never used in training
TERMINALS = fx.VALUES                     # 'a'..'p'
COUNTS = tuple(range(0xD1, 0xE1))         # count bytes for 1..16
WORKS, LIVES, OWNER, OWNED, JOIN, PAIR = 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, ord('^')
REDIRECT, OTHER = 0xB6, ord('r')            # question marker and the redirect mark
LIVE, SNAPSHOT = ord('!'), ord('$')
HOME, INVERSE = 0xC8, 0xC9                # relation bytes of composite page keys
ITEMS, PERSONS, PLACES = NODES[:8], NODES[8:16], NODES[16:20]
MAX_PATH = 17
DIRECT, LOCAL, RECALL, RECALLED, IDLE = 1, 2, 4, 8, 16      # acceptable orient sources (bit mask)
FILL_DIGITS, FILL_SYMBOLS = fx.DIGITS, fx.SYMBOLS

BASE_KINDS = f14.KINDS
NEW = ('chase', 'walk', 'works', 'lives', 'owner', 'owned', 'join', 'live', 'snapshot', 'unresolved', 'pair',
       'redirect')
KINDS = BASE_KINDS + NEW
KIND = {name: i for i, name in enumerate(KINDS)}
QUESTIONS = {'works': WORKS, 'lives': LIVES, 'owner': OWNER, 'owned': OWNED}


@dataclasses.dataclass
class Episode(f14.MemoryEpisode):
    path: torch.Tensor | None = None       # [B, T, MAX_PATH] gold page per read, -1 padded
    depth: torch.Tensor | None = None      # [B, T] reads the answer needs (0: none)
    status: torch.Tensor | None = None     # [B, T] 0 answerable, 1 unresolved is correct
    source: torch.Tensor | None = None     # [B, T] bit mask of acceptable orient sources
    revision: torch.Tensor | None = None   # [B, T] read after which an orientation revision is taught (0: none)
    pages2: torch.Tensor | None = None     # [B, P, 32] resident context after the edit
    switch: torch.Tensor | None = None     # [B] first position that sees pages2 (-1: none)

    def pages_at(self, row: int, t: int) -> torch.Tensor:
        if self.switch is not None and int(self.switch[row]) >= 0 and t >= int(self.switch[row]):
            return self.pages2[row]
        return self.pages[row]


def page(key: list, value: list, namespace: bytes = fx.NAMESPACE) -> torch.Tensor:
    return torch.tensor(list(namespace) + list(key) + list(value), dtype=torch.uint8)


def single(key: int, value: int) -> torch.Tensor:
    return page([key] * 16, [value] * 8)


def composite(key: int, relation: int, value: int) -> torch.Tensor:
    return page([key] * 8 + [relation] * 8, [value] * 8)


def _rand(g, n: int) -> int:
    return int(torch.randint(0, n, (), generator=g))


def _perm(g, items) -> list:
    return [items[i] for i in torch.randperm(len(items), generator=g).tolist()]


def _choice(g, items):
    return items[_rand(g, len(items))]


class _Table:
    """One row's resident pages in candidate order, plus foreign-namespace distractors."""

    def __init__(self, g, entries: list, *, foreign: int = 4, first=None):
        pages = [(name, p) for name, p in entries]
        for i in range(foreign):
            pages.append((None, page([NODES[i]] * 16, [_choice(g, TERMINALS)] * 8, fx.OTHER_NAMESPACE)))
        pages = _perm(g, pages)
        if first is not None:                                  # the editable page is the oldest
            at = next(i for i, (name, _) in enumerate(pages) if name == first)
            pages.insert(0, pages.pop(at))
        self.names = [name for name, _ in pages]
        self.pages = torch.stack([p for _, p in pages])

    def index(self, name) -> int:
        return self.names.index(name)


def empty(family: str, rows: int, length: int, filler, g) -> Episode:
    zeros = torch.zeros(rows, length, dtype=torch.long)
    x = torch.tensor(filler)[torch.randint(0, len(filler), (rows, length), generator=g)]
    return Episode(family, x, zeros.clone(), torch.zeros(rows, length, dtype=torch.bool),
                   torch.zeros(rows, length, dtype=torch.int8), None, None, False,
                   torch.zeros(rows, length, dtype=torch.int8), torch.zeros(rows, length, dtype=torch.bool),
                   torch.zeros(rows, length, dtype=torch.bool), torch.full((rows, length, 2), -1), zeros.clone(),
                   ops=f14._ops(rows, length), path=torch.full((rows, length, MAX_PATH), -1),
                   depth=zeros.clone(), status=zeros.clone(), source=torch.full((rows, length), DIRECT),
                   revision=zeros.clone())


def ask(ep: Episode, r: int, t: int, target: int, kind: str, path: list, source: int, *, depth=None,
        status: int = 0, horizon: int = 0) -> None:
    ep.y[r, t], ep.mask[r, t], ep.kind[r, t], ep.horizon[r, t] = target, True, KIND[kind], horizon
    n = len(path) if depth is None else depth
    ep.path[r, t, :len(path)] = torch.tensor(path, dtype=torch.long)
    ep.depth[r, t], ep.status[r, t], ep.source[r, t] = n, status, source
    ep.hops[r, t] = min(n, 2)
    ep.gold[r, t] = torch.tensor((list(path[:2]) + [-1, -1])[:2])


def _finish(ep: Episode, tables: list, symbols: bool) -> Episode:
    ep.pages = torch.stack([t.pages for t in tables])
    if symbols:                                       # local arithmetic between questions, as R12 lookups
        for r in range(ep.rows()):
            fx._local_targets(ep, r)
    return ep


def _positions(g, length: int, ask_rate: float, start: int, step: int, count: int | None) -> list:
    """Question positions from ``start``, at least ``step`` apart (``count``: exactly that many, random)."""
    if count is not None:
        free = list(range(start, length, step))
        return sorted(_perm(g, free)[:count])
    out, t = [], start
    while t < length:
        if float(torch.rand((), generator=g)) < ask_rate:
            out.append(t)
            t += step
        else:
            t += 1
    return out


def _chain_table(g, depth: int, nodes: tuple) -> tuple:
    """Pointers ``nxt`` (main chain of ``depth`` reads, other nodes acyclic) and each node's read count."""
    order = _perm(g, list(nodes))
    main, others = order[:depth], order[depth:]
    nxt = {main[i]: main[i + 1] for i in range(depth - 1)}
    if main:
        nxt[main[-1]] = _choice(g, TERMINALS)
    for i, k in enumerate(others):
        later = others[i + 1:]
        nxt[k] = _choice(g, later) if later and _rand(g, 2) else _choice(g, TERMINALS)

    def reads(k):
        n, at = 0, k
        while at not in TERMINALS:
            n, at = n + 1, nxt[at]
        return n, at
    return main, nxt, {k: reads(k) for k in nodes}


def chase(seed: int, rows: int = 8, length: int = 32, *, depths=(1, 2, 3, 4), ask_rate: float = 0.2,
          questions: int | None = None, symbols: bool = True, nodes: tuple = NODES) -> Episode:
    """Bare node: follow pointers to the terminal value. ``questions=1`` gives one graph one question."""
    g = fx._gen(seed)
    ep = empty('chase', rows, length, FILL_SYMBOLS if symbols else FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        longest = max(depths) if questions == 1 else max(depths + (1,))
        main, nxt, info = _chain_table(g, longest, nodes)
        table = _Table(g, [(k, single(k, nxt[k])) for k in nodes])
        tables.append(table)
        askable = [k for k in nodes if info[k][0] in depths]
        if questions == 1:
            target_depth = _choice(g, list(depths))
            askable = [main[longest - target_depth]]
        for t in _positions(g, length, ask_rate, 1, 2, questions):
            k = _choice(g, askable)
            n, value = info[k]
            path, at = [], k
            for _ in range(n):
                path.append(table.index(at))
                at = nxt[at]
            ep.x[r, t] = k
            ask(ep, r, t, value, 'chase', path, LOCAL)
    return _finish(ep, tables, symbols)


def walk(seed: int, rows: int = 8, length: int = 32, *, counts=tuple(range(1, 17)), cycle: int = 0,
         ask_rate: float = 0.15, questions: int | None = None, symbols: bool = True) -> Episode:
    """A count byte then a node on a cycle: the node ``count`` pointers ahead (revisits are legitimate)."""
    g = fx._gen(seed)
    ep = empty('walk', rows, length, FILL_SYMBOLS if symbols else FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        order = _perm(g, list(NODES))
        nxt, size = {}, cycle or _choice(g, [6, 8, 12])      # training cycles vary; 5 and 24 stay unseen
        for i in range(0, len(order), size):
            ring = order[i:i + size]
            for j, k in enumerate(ring):
                nxt[k] = ring[(j + 1) % len(ring)]
        table = _Table(g, [(k, single(k, nxt[k])) for k in NODES])
        tables.append(table)
        for t in _positions(g, length, ask_rate, 2, 3, questions):
            n = _choice(g, list(counts))
            k = _choice(g, list(NODES))
            path, at = [], k
            for _ in range(n):
                path.append(table.index(at))
                at = nxt[at]
            ep.x[r, t - 1], ep.x[r, t] = COUNTS[n - 1], k
            ask(ep, r, t, at, 'walk', path, LOCAL)
    return _finish(ep, tables, symbols)


@dataclasses.dataclass
class _World:
    owner: dict
    employer: dict
    city: dict
    home: dict

    def entries(self, missing=None) -> list:
        out = [(('item', i), single(i, p)) for i, p in self.owner.items()]
        out += [(('person', p), single(p, w)) for p, w in self.employer.items()]
        out += [(('place', w), single(w, c)) for w, c in self.city.items()]
        out += [(('home', p), composite(p, HOME, c)) for p, c in self.home.items()]
        out += [(('owned', p), composite(p, INVERSE, i)) for i, p in self.owner.items()]
        return [(n, p) for n, p in out if n != missing]

    def route(self, question: str, entity: int) -> list:
        """``(page names, answer)`` of a question."""
        if question == 'works':
            p = self.owner[entity]
            w = self.employer[p]
            return [('item', entity), ('person', p), ('place', w)], self.city[w]
        if question == 'lives':
            p = self.owner[entity]
            return [('item', entity), ('home', p)], self.home[p]
        if question == 'owner':
            return [('item', entity)], self.owner[entity]
        item = next(i for i, p in self.owner.items() if p == entity)
        return [('owned', entity)], item


def world(g) -> _World:
    owner = dict(zip(ITEMS, _perm(g, list(PERSONS))))
    return _World(owner, {p: _choice(g, PLACES) for p in PERSONS}, {w: _choice(g, TERMINALS) for w in PLACES},
                  {p: _choice(g, TERMINALS) for p in PERSONS})


def relation(seed: int, rows: int = 8, length: int = 32, *, questions_=('works', 'lives', 'owner', 'owned'),
             ask_rate: float = 0.15, questions: int | None = None, reversed_form: bool = False,
             missing: bool = False, edit: str | None = None, symbols: bool = True) -> Episode:
    """``marker entity``: a question over the world's facts. ``edit`` changes a relevant or irrelevant fact in
    the whole context (matched counterfactual pairs share the seed)."""
    g = fx._gen(seed)
    edits, shuffles = fx._gen(seed + 7_000_003), fx._gen(seed + 11_000_003)     # keeps matched worlds matched
    ep = empty('relation', rows, length, FILL_SYMBOLS if symbols else FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        w = world(g)
        places = _positions(g, length, ask_rate, 2, 3, questions)
        asked = []
        for _ in places:
            q = _choice(g, list(questions_))
            entity = _choice(g, list(PERSONS if q == 'owned' else ITEMS))
            asked.append((q, entity))
        hidden = None
        if asked and (edit or missing):
            q, entity = asked[0]
            relevant_person = entity if q == 'owned' else w.owner[entity]
            if edit == 'relevant':                                  # the asked person's employer and home move
                w.employer[relevant_person] = _choice(edits, [p for p in PLACES if p != w.employer[relevant_person]])
                w.home[relevant_person] = _choice(edits, [c for c in TERMINALS if c != w.home[relevant_person]])
            elif edit == 'irrelevant':
                other = _choice(edits, [p for p in PERSONS if p != relevant_person])
                w.employer[other] = _choice(edits, [p for p in PLACES if p != w.employer[other]])
                w.home[other] = _choice(edits, [c for c in TERMINALS if c != w.home[other]])
            if missing:
                names, _ = w.route(q, entity)
                hidden = names[-1]
        table = _Table(shuffles, w.entries(hidden), foreign=4 + (hidden is not None))    # equal page counts
        tables.append(table)
        for t, (q, entity) in zip(places, asked):
            names, answer = w.route(q, entity)
            if hidden is not None and hidden in names:
                path = [table.index(n) for n in names[:names.index(hidden)]]
                if reversed_form:
                    ep.x[r, t - 1], ep.x[r, t] = entity, QUESTIONS[q]
                else:
                    ep.x[r, t - 1], ep.x[r, t] = QUESTIONS[q], entity
                ask(ep, r, t, answer, 'unresolved', path, LOCAL, depth=len(path) + 1, status=1)
                continue
            if reversed_form:
                ep.x[r, t - 1], ep.x[r, t] = entity, QUESTIONS[q]
            else:
                ep.x[r, t - 1], ep.x[r, t] = QUESTIONS[q], entity
            ask(ep, r, t, answer, q, [table.index(n) for n in names], LOCAL)
    return _finish(ep, tables, symbols)


def join(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.15, questions: int | None = None,
         symbols: bool = False) -> Episode:
    """``JOIN K1 K2``: the symbol at (index of value(K1) + index of value(K2)) mod 10."""
    g = fx._gen(seed)
    ep = empty('join', rows, length, FILL_SYMBOLS if symbols else FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        value = {k: _choice(g, TERMINALS) for k in fx.KEYS}
        table = _Table(g, [(k, single(k, value[k])) for k in fx.KEYS])
        tables.append(table)
        for t in _positions(g, length, ask_rate, 2, 4, questions):
            k1, k2 = _choice(g, list(fx.KEYS)), _choice(g, list(fx.KEYS))
            ep.x[r, t - 2], ep.x[r, t - 1], ep.x[r, t] = JOIN, k1, k2
            f14._write(ep.ops, r, t - 1, 'const1', 'retrieved')
            f14._read(ep.ops, r, t, 'const1')
            ep.path[r, t - 1, 0], ep.depth[r, t - 1] = table.index(k1), 1
            answer = fx.SYMBOLS[(TERMINALS.index(value[k1]) + TERMINALS.index(value[k2])) % len(fx.SYMBOLS)]
            ask(ep, r, t, answer, 'join', [table.index(k2)], LOCAL)
    return _finish(ep, tables, symbols)


def held(seed: int, rows: int = 8, length: int = 32, *, role: str | None = None, edit: str | None = 'mixed',
         at: int | None = None) -> Episode:
    """A key at position 0, a filler, an optional resident edit, then ``!`` (current value) or ``$`` (value as of
    position 0). ``edit``: 'relevant', 'irrelevant', None, or 'mixed' (chosen per row)."""
    g = fx._gen(seed)
    ep = empty('held', rows, length, FILL_DIGITS, g)
    before, after, switch = [], [], torch.full((rows,), -1)
    for r in range(rows):
        keys = list(fx.KEYS)
        value = {k: _choice(g, TERMINALS) for k in keys}
        key = _choice(g, keys)
        chosen = edit if edit != 'mixed' else _choice(g, ['relevant', 'irrelevant', None])
        victim = key if chosen == 'relevant' else _choice(g, [k for k in keys if k != key])
        table = _Table(g, [(k, single(k, value[k])) for k in keys], first=victim)
        before.append(table.pages)
        q = at if at is not None else 6 + _rand(g, length - 6)
        kind = role or _choice(g, ['live', 'snapshot'])
        new_value = value[victim]
        if chosen is not None:
            new_value = _choice(g, [v for v in TERMINALS if v != value[victim]])
            switch[r] = 2 + _rand(g, q - 2)
            names = table.names[1:] + [victim]
            after.append(torch.cat((table.pages[1:], single(victim, new_value)[None])))
        else:
            names = table.names
            after.append(table.pages.clone())
        ep.x[r, 0] = key
        ep.path[r, 0, 0], ep.depth[r, 0] = table.index(key), 1
        ep.source[r, 0] = DIRECT | LOCAL                      # the same prefix as a lookup: either is valid
        f14._write(ep.ops, r, 0, 'const1', 'retrieved')       # the value as of now
        f14._write(ep.ops, r, 1, 'const0', 'prev')            # and the referent itself
        current = new_value if victim == key else value[key]
        if kind == 'live':
            ep.x[r, q] = LIVE
            f14._read(ep.ops, r, q, 'const0')
            index = names.index(key)
            ask(ep, r, q, current, 'live', [index], RECALLED, horizon=q)
        else:
            ep.x[r, q] = SNAPSHOT
            f14._read(ep.ops, r, q, 'const1')
            ask(ep, r, q, value[key], 'snapshot', [], RECALL, horizon=q)
    ep.pages, ep.pages2, ep.switch = torch.stack(before), torch.stack(after), switch
    return ep


def register_chase(seed: int, rows: int = 8, length: int = 32, *, depths=(2, 3), symbols: bool = False) -> Episode:
    """A node at position 0, asked for later: follow its chain from memory (sealed composition)."""
    g = fx._gen(seed)
    ep = empty('register_chase', rows, length, FILL_SYMBOLS if symbols else FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        main, nxt, info = _chain_table(g, max(depths), NODES)
        table = _Table(g, [(k, single(k, nxt[k])) for k in NODES])
        tables.append(table)
        n = _choice(g, list(depths))
        start = main[max(depths) - n]
        ep.x[r, 0] = start
        f14._write(ep.ops, r, 0, 'const0', 'cur')
        q = 4 + _rand(g, length - 4)
        ep.x[r, q] = LIVE
        f14._read(ep.ops, r, q, 'const0')
        path, at = [], start
        for _ in range(n):
            path.append(table.index(at))
            at = nxt[at]
        ask(ep, r, q, at, 'chase', path, RECALLED, horizon=q)
    return _finish(ep, tables, symbols)


def unresolved(seed: int, rows: int = 8, length: int = 32, *, variant: str | None = None,
               questions: int | None = None, ask_rate: float = 0.12) -> Episode:
    """Chains that cannot be completed: a removed page ('missing'), a self loop ('loop') or 17 reads ('long')."""
    g = fx._gen(seed)
    ep = empty('unresolved', rows, length, FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        kind = variant or _choice(g, ['missing', 'missing', 'loop', 'long'])
        depth = 17 if kind == 'long' else 2 + _rand(g, 5)
        main, nxt, _ = _chain_table(g, depth, NODES)
        cut = 1 + _rand(g, depth - 1)                       # the read (0-based) that cannot succeed
        hidden = None
        if kind == 'missing':
            hidden = main[cut]
        elif kind == 'loop':
            nxt[main[cut]] = main[cut]
        table = _Table(g, [(k, single(k, nxt[k])) for k in NODES if k != hidden], foreign=4 + (hidden is not None))
        tables.append(table)
        for t in _positions(g, length, ask_rate, 1, 2, questions):
            k, at, path = main[0], main[0], []
            for i in range(min(depth, MAX_PATH)):
                if at == hidden:
                    break
                path.append(table.index(at))
                if kind == 'loop' and i == cut + 1:
                    break
                at = nxt[at]
            ep.x[r, t] = k
            reads = len(path) + 1 if kind == 'missing' else len(path)
            ask(ep, r, t, TERMINALS[0], 'unresolved', path, LOCAL, depth=reads, status=1)
    return _finish(ep, tables, False)


def pair(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.12,
         questions: int | None = None) -> Episode:
    """``K ^`` asks a two-byte value, emitted at ``^`` and at the position after it."""
    g = fx._gen(seed)
    ep = empty('pair', rows, length, FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        value = {k: tuple(_perm(g, list(TERMINALS))[:2]) for k in fx.KEYS}
        table = _Table(g, [(k, page([k] * 16, list(value[k]) * 4)) for k in fx.KEYS])
        tables.append(table)
        for t in _positions(g, length - 1, ask_rate, 1, 4, questions):
            k = _choice(g, list(fx.KEYS))
            b0, b1 = value[k]
            ep.x[r, t - 1], ep.x[r, t], ep.x[r, t + 1] = k, PAIR, b0
            f14._write(ep.ops, r, t, 'const0', 'prev')
            f14._read(ep.ops, r, t + 1, 'const0')
            ask(ep, r, t, b0, 'pair', [table.index(k)], LOCAL)
            ask(ep, r, t + 1, b1, 'pair', [table.index(k)], RECALLED)
    return _finish(ep, tables, False)


def redirect(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.15, questions: int | None = None,
             share: float = 0.5) -> Episode:
    """``REDIRECT K1 K2``: the value of K2, or of K1 when K2's value is the redirect mark."""
    g = fx._gen(seed)
    ep = empty('redirect', rows, length, FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        value = {k: (OTHER if float(torch.rand((), generator=g)) < share else _choice(g, TERMINALS))
                 for k in NODES[:12]}
        value.update({k: _choice(g, TERMINALS) for k in NODES[12:]})       # the fallbacks are terminals
        table = _Table(g, [(k, single(k, value[k])) for k in NODES])
        tables.append(table)
        for t in _positions(g, length, ask_rate, 2, 4, questions):
            k2 = _choice(g, list(NODES[:12]))
            k1 = _choice(g, list(NODES[12:]))
            ep.x[r, t - 2], ep.x[r, t - 1], ep.x[r, t] = REDIRECT, k1, k2
            if value[k2] == OTHER:
                ask(ep, r, t, value[k1], 'redirect', [table.index(k2), table.index(k1)], LOCAL)
                ep.revision[r, t] = 1
            else:
                ask(ep, r, t, value[k2], 'redirect', [table.index(k2)], LOCAL)
    return _finish(ep, tables, False)


def adapt(old) -> Episode:
    """R12/R14 episodes with the R15 fields derived from their own annotations."""
    B, T = old.x.shape
    fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(fx.Episode)}
    ops = getattr(old, 'ops', None)
    ep = Episode(**fields, ops=ops if ops is not None else f14._ops(B, T),
                 path=torch.full((B, T, MAX_PATH), -1), depth=old.hops.long().clone(),
                 status=torch.zeros(B, T, dtype=torch.long), source=torch.full((B, T), DIRECT),
                 revision=torch.zeros(B, T, dtype=torch.long))
    ep.path[..., 0], ep.path[..., 1] = old.gold[..., 0], old.gold[..., 1]
    ep.source[old.hops > 0] = LOCAL
    name = old.family
    for r in range(B):
        if name in ('assoc', 'overwrite', 'erase', 'memory_mixed', 'contextual'):
            asked = ep.ops['read'][r]
            ep.source[r][asked] = RECALL
        elif name in ('register', 'retain'):
            ep.source[r][old.mask[r] & (old.kind[r] == fx.REGISTER)] = RECALL | DIRECT
        elif name in ('register_lookup', 'delayed'):
            at = 0 if name == 'register_lookup' else 1
            asked = old.mask[r] & ((old.kind[r] == fx.REGISTER_LOOKUP) | (old.kind[r] == fx.DELAYED))
            ep.source[r][asked] = RECALL | RECALLED | DIRECT
            ep.path[r][asked] = -1
            ep.depth[r][asked] = 0
            ep.source[r, at] = LOCAL
        elif name == 'register_chain':
            asked = old.mask[r] & (old.kind[r] == fx.COMPOSED)
            ep.source[r][asked] = RECALLED
            ep.path[r][asked] = -1
            ep.path[r, :, :2][asked] = old.gold[r, 0]
            ep.depth[r][asked] = 2
            ep.depth[r, 0] = 0
            ep.source[r, 0] = DIRECT
            ep.path[r, 0] = -1
            f14._write(ep.ops, r, 0, 'const0', 'cur')
            for t in asked.nonzero()[:, 0].tolist():
                f14._read(ep.ops, r, t, 'const0')
    return ep


ORIGINAL = ('local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric',
            'register_chain', 'assoc', 'overwrite', 'erase', 'retain', 'contextual', 'memory_mixed')
NATIVE = {f.__name__: f for f in (chase, walk, relation, join, held, register_chase, unresolved, pair,
                                  redirect)}


def make(family: str, seed: int, rows: int = 8, **options) -> Episode:
    if family in NATIVE:
        return NATIVE[family](seed, rows, **options)
    return adapt(f14.FAMILIES[family](seed, rows, **options))


# seed offsets: training steps stay below HELD_OFFSET; R13/R14 held-out suites are at 500_000 and 540_000
TRAIN_LIMIT, DEV_OFFSET, TEST_OFFSET, SEALED_OFFSET = 500_000, 600_000, 700_000, 900_000


def episode_seed(seed: int, split: str, index: int) -> int:
    offset = {'train': 0, 'dev': DEV_OFFSET, 'test': TEST_OFFSET, 'sealed': SEALED_OFFSET}[split]
    if split == 'train' and not 0 <= index < TRAIN_LIMIT:
        raise ValueError('training step outside the training seed range')
    return seed * 1_000_000 + offset + index
