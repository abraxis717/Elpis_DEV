"""R20 episodes: the native families with identities and fillers varied, new multi-observation, recovery and
multi-byte families, and the annotations the R20 program needs (transformations, objectives).

Identity pools. Training relabels identity bytes within ``IDENTITY_POOL``; the sealed ``UNSEEN`` and ``FRESH``
identities never occur in training. Filler bytes come from ``FILLER_POOL`` (disjoint from identities, so a bare
identity is never a filler); ``SEALED_FILLER`` never occurs in training. Legacy relation-type families never get
digit fillers in training: "digit filler with a relation question" stays a held-out combination. The held-out
register chain generators are never sampled in training.
"""
from __future__ import annotations

import dataclasses

import torch

from ...native import tasks
from ...recurrent import data as r15
from ...relational import fixtures as fx
from ...relational import fixtures14 as f14
from ...si import tasks as tasks18

# request markers of the new families (unused bytes outside every alphabet)
RECX, SPELL, MORE, ALT, FALLBACK, ORDER = 0xA6, 0xAE, 0xAF, 0xB0, 0xA7, 0xB7
DIFF, PICKBY, COND, COMP2, COMP3 = 0xBB, 0xBC, 0xBD, 0xBE, 0xBF
NEW20 = ('diff', 'order', 'pickby', 'cond', 'comp2', 'comp3', 'recx', 'altrel', 'fallback', 'spell', 'absent')
NEW18 = tasks18.NEW18
NAMES = tasks.NAMES
DIGITS = tuple(fx.DIGITS)
SYMBOLS = tuple(fx.SYMBOLS)
VALUES = tuple(fx.VALUES)
IDENTITY_POOL = tuple(range(1, 33)) + (58, 59, 60, 62, 64) + NAMES + (91, 92, 93, 95, 96) + \
    tuple(range(123, 144)) + tuple(range(0xCA, 0xD0))
FILLER_POOL = DIGITS + SYMBOLS + VALUES
LEGACY_FILLER_POOL = SYMBOLS + VALUES
SEALED_FILLER = (34, 35, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47)
# two-byte request markers that may appear alone among fillers as hard negatives
DECOY_MARKERS = (tasks.TCHAIN, tasks.EQUAL, tasks.SUM, tasks.SELECT, tasks.INVERSEQ, ALT, FALLBACK, ORDER, DIFF,
                 COMP2, tasks.MOVEDQ)
MARKED = ('tchain', 'counted', 'equal', 'larger', 'sum', 'select', 'three', 'shared', 'negq', 'inverse', 'accum',
          'movedq', 'conflict', 'multi') + NEW20 + NEW18
# legacy families whose questions carry a marker: their filler is replaced when it is digits (never with digits)
LEGACY_MARKED = ('relation', 'walk')


# ------------------------------------------------------------------ new families
class _Builder(tasks._Builder):
    def ask(self, r: int, t: int, request: list, goals: list, answer: int, *, status: int = 0,
            compute: bool = False) -> None:
        ep = self.ep
        ep.x[r, t - len(request) + 1: t + 1] = torch.tensor(request)
        ep.y[r, t], ep.mask[r, t], ep.kind[r, t] = answer, True, tasks.KIND['tchain']
        ep.status[r, t] = status
        keys = [k for op, k in goals if op == tasks.QUERY]
        ep.depth[r, t] = len(keys)
        ep.source[r, t] = r15.LOCAL
        for i, key in enumerate(keys[:r15.MAX_PATH]):
            ep.path[r, t, i] = tasks._index(self.tables[r], key)
        ep.hops[r, t] = min(len(keys), 2)
        tasks._write_goals(self.goal_op, self.goal_key, r, t, goals)
        self.compute[r, t] = compute


def _q(keys) -> list:
    return [(tasks.QUERY, k) for k in keys]


def _stored(keys) -> list:
    out = []
    for k in keys:
        out += [(tasks.QUERY, k), (tasks.STORE, None)]
    return out


def _digit(v: int) -> int:
    return DIGITS[v % 10]


def _operand_family(family: str, marker: int, arity: int, seed: int, rows: int, length: int, records_of, answer_of,
                    *, questions, ask_rate, compute, step: int = 6) -> tasks.Episode:
    b = _Builder(family, seed, rows, length)
    g = b.g
    for r in range(rows):
        records, facts = records_of(g)
        b.tables[r] = tasks._pages(g, records)
        for t in tasks._positions(g, length, ask_rate, questions, step=step):
            names = r15._perm(g, list(NAMES))[:arity]
            answer, keys = answer_of(g, facts, names, records)
            b.ask(r, t, [marker, *names], _stored(keys) + [(tasks.FINISH, None)], answer, compute=compute)
    return b.finish()


def _values(g, choices, kind=tasks.T_END, names=NAMES) -> tuple:
    held = {n: r15._choice(g, list(choices)) for n in names}
    return {tasks._key((n,)): tasks._value(kind, held[n]) for n in names}, held


def diff(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """``- A B``: the difference of two digit values modulo ten."""
    return _operand_family('diff', DIFF, 2, seed, rows, length, lambda g: _values(g, DIGITS),
                           lambda g, v, n, _: (_digit(v[n[0]] - v[n[1]]), [tasks._key((x,)) for x in n]),
                           questions=questions, ask_rate=ask_rate, compute=True)


def order(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """``< A B``: the name whose digit value is larger (the values differ)."""
    b = _Builder('order', seed, rows, length)
    g = b.g
    for r in range(rows):
        digits = r15._perm(g, list(DIGITS))
        held = {n: digits[i % 10] for i, n in enumerate(r15._perm(g, list(NAMES)))}
        records = {tasks._key((n,)): tasks._value(tasks.T_END, held[n]) for n in NAMES}
        b.tables[r] = tasks._pages(g, records)
        for t in tasks._positions(g, length, ask_rate, questions, step=6):
            a, c = r15._perm(g, list(NAMES))[:2]
            while held[a] == held[c]:
                a, c = r15._perm(g, list(NAMES))[:2]
            b.ask(r, t, [ORDER, a, c], _stored([tasks._key((a,)), tasks._key((c,))]) + [(tasks.FINISH, None)],
                  a if held[a] > held[c] else c)
    return b.finish()


def pickby(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """``? C A B``: whichever of A and B holds C's value (a third observation decides)."""
    b = _Builder('pickby', seed, rows, length)
    g = b.g
    values = NAMES[:4]
    for r in range(rows):
        held = {n: values[i % len(values)] for i, n in enumerate(r15._perm(g, list(NAMES)))}   # every value shared
        records = {tasks._key((n,)): tasks._value(tasks.T_END, held[n]) for n in NAMES}
        b.tables[r] = tasks._pages(g, records)
        for t in tasks._positions(g, length, ask_rate, questions, step=7):
            names = r15._perm(g, list(NAMES))
            c, a = names[0], names[1]
            other = next(n for n in names[2:] if held[n] != held[c])
            same = next(n for n in names[1:] if held[n] == held[c] and n != c)
            a = same
            first, second = (a, other) if r15._rand(g, 2) else (other, a)
            keys = [tasks._key((n,)) for n in (c, first, second)]
            b.ask(r, t, [PICKBY, c, first, second], _stored(keys) + [(tasks.FINISH, None)], a)
    return b.finish()


def cond(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """``| A B``: the sum of A's and B's digits if A's record is flagged, else their difference."""
    b = _Builder('cond', seed, rows, length)
    g = b.g
    for r in range(rows):
        held = {n: r15._choice(g, list(DIGITS)) for n in NAMES}
        flagged = {n: float(torch.rand((), generator=g)) < 0.5 for n in NAMES}
        records = {tasks._key((n,)): tasks._value(tasks.T_FLAG if flagged[n] else tasks.T_END, held[n])
                   for n in NAMES}
        b.tables[r] = tasks._pages(g, records)
        for t in tasks._positions(g, length, ask_rate, questions, step=6):
            a, c = r15._perm(g, list(NAMES))[:2]
            value = held[a] - 48 + (held[c] - 48 if flagged[a] else -(held[c] - 48))
            b.ask(r, t, [COND, a, c], _stored([tasks._key((a,)), tasks._key((c,))]) + [(tasks.FINISH, None)],
                  _digit(value), compute=True)
    return b.finish()


def _relation_tables(g, groups: int) -> tuple:
    order_ = r15._perm(g, list(NAMES))
    size = len(order_) // (groups + 1)
    parts = [order_[i * size:(i + 1) * size] for i in range(groups + 1)]
    records = {}
    for k in range(groups):
        rel = tasks.REL1 if k % 2 == 0 else tasks.REL2
        kind = tasks.T_END if k == groups - 1 else tasks.T_REF
        for n in parts[k]:
            records[tasks._key((n,), rel)] = tasks._value(kind, r15._choice(g, parts[k + 1]))
        other = tasks.REL2 if rel == tasks.REL1 else tasks.REL1
        for n in parts[k]:                                          # the other relation leads elsewhere
            records.setdefault(tasks._key((n,), other), tasks._value(tasks.T_END, r15._choice(g, parts[-1])))
    return records, parts


def _composition(family, marker, hops, seed, rows, length, ask_rate, questions):
    b = _Builder(family, seed, rows, length)
    g = b.g
    for r in range(rows):
        records, parts = _relation_tables(g, hops)
        b.tables[r] = tasks._pages(g, records)
        for t in tasks._positions(g, length, ask_rate, questions):
            at = r15._choice(g, parts[0])
            start, keys = at, []
            for k in range(hops):
                rel = tasks.REL1 if k % 2 == 0 else tasks.REL2
                keys.append(tasks._key((at,), rel))
                at = records[keys[-1]][1]
            b.ask(r, t, [marker, start], _q(keys) + [(tasks.FINISH, None)], at)
    return b.finish()


def comp2(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """``2 K``: relation two of relation one of K."""
    return _composition('comp2', COMP2, 2, seed, rows, length, ask_rate, questions)


def comp3(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """``3 K``: relation one of relation two of relation one of K."""
    return _composition('comp3', COMP3, 3, seed, rows, length, ask_rate, questions)


def recx(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """A name at position 0, remembered at position 1 (the register families' convention: at position 0 the prefix is
    that of a lookup); later ``R B``: the sum of the name's and B's digits (register operand, retrieval and
    transformation)."""
    b = _Builder('recx', seed, rows, length)
    g = b.g
    for r in range(rows):
        records, held = _values(g, DIGITS)
        b.tables[r] = tasks._pages(g, records)
        a = r15._choice(g, list(NAMES))
        b.ep.x[r, 0] = a
        f14._write(b.ep.ops, r, 1, 'const0', 'prev')
        for t in tasks._positions(g, length, ask_rate, questions, start=4, step=6):
            c = r15._choice(g, [n for n in NAMES if n != a])
            keys = [tasks._key((a,)), tasks._key((c,))]
            f14._read(b.ep.ops, r, t, 'const0')
            b.ask(r, t, [RECX, c], _stored(keys) + [(tasks.FINISH, None)], _digit(held[a] - 48 + held[c] - 48),
                  compute=True)
    return b.finish()


def altrel(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """``A K``: K's record under either relation, or none: a miss under the first is recoverable or final."""
    b = _Builder('altrel', seed, rows, length)
    g = b.g
    for r in range(rows):
        records, where = {}, {}
        for n in NAMES:
            u = float(torch.rand((), generator=g))
            rel = tasks.REL1 if u < 0.4 else tasks.REL2 if u < 0.8 else None
            where[n] = rel
            if rel is not None:
                records[tasks._key((n,), rel)] = tasks._value(tasks.T_END, r15._choice(g, list(NAMES)))
        b.tables[r] = tasks._pages(g, records)
        for t in tasks._positions(g, length, ask_rate, questions):
            n = r15._choice(g, list(NAMES))
            keys = [tasks._key((n,), tasks.REL1)]
            if where[n] != tasks.REL1:
                keys.append(tasks._key((n,), tasks.REL2))
            if where[n] is None:
                b.ask(r, t, [ALT, n], _q(keys) + [(tasks.UNRESOLVED, None)], 0, status=1)
            else:
                b.ask(r, t, [ALT, n], _q(keys) + [(tasks.FINISH, None)], records[keys[-1]][1])
    return b.finish()


def fallback(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """``F A B``: A's value, or B's if A has none; unresolved if neither."""
    b = _Builder('fallback', seed, rows, length)
    g = b.g
    for r in range(rows):
        records = {tasks._key((n,)): tasks._value(tasks.T_END, r15._choice(g, list(NAMES))) for n in NAMES
                   if float(torch.rand((), generator=g)) < 0.55}
        b.tables[r] = tasks._pages(g, records)
        for t in tasks._positions(g, length, ask_rate, questions):
            a, c = r15._perm(g, list(NAMES))[:2]
            keys = [tasks._key((a,))] + ([] if tasks._key((a,)) in records else [tasks._key((c,))])
            found = keys[-1] in records
            b.ask(r, t, [FALLBACK, a, c], _q(keys) + [(tasks.FINISH if found else tasks.UNRESOLVED, None)],
                  records[keys[-1]][1] if found else 0, status=0 if found else 1)
    return b.finish()


def spell(seed, rows=8, length=40, *, questions=None, interrupt: float = 0.5, change: float = 0.2,
          orphan: float = 0.1):
    """``S K`` answers the first letter of K's record; each later ``M`` the next one. An unrelated question may
    interrupt, a new ``S`` replaces the objective, and an ``M`` with no objective is unresolved."""
    b = _Builder('spell', seed, rows, length)
    g = b.g
    for r in range(rows):
        words = {n: [r15._choice(g, list(NAMES)) for _ in range(2 + r15._rand(g, 2))] for n in NAMES}
        records = {tasks._key((n,)): tasks._value(tasks.T_END, *words[n]) for n in NAMES}
        b.tables[r] = tasks._pages(g, records)
        t, objective = 3 + r15._rand(g, 3), None
        if float(torch.rand((), generator=g)) < orphan:
            b.ask(r, t, [MORE], [(tasks.UNRESOLVED, None)], 0, status=1)
            t += 5
        while t < length:
            u = float(torch.rand((), generator=g))
            if objective is None or u < change * (objective is not None):
                k = r15._choice(g, list(NAMES))
                objective = (k, 1)
                b.ask(r, t, [SPELL, k], [(tasks.QUERY, tasks._key((k,))), (tasks.FINISH, None)], words[k][0])
                if len(words[k]) == 1:
                    objective = None
            elif u < change + interrupt * (1 - change):
                j = r15._choice(g, [n for n in NAMES if n != objective[0]])
                b.ask(r, t, [tasks.TCHAIN, j], [(tasks.QUERY, tasks._key((j,))), (tasks.FINISH, None)], words[j][0])
            else:
                k, at = objective
                b.ask(r, t, [MORE], [(tasks.FINISH, None)], words[k][at])
                objective = (k, at + 1) if at + 1 < len(words[k]) else None
            t += 5 + r15._rand(g, 3)
    return b.finish()


def absent(seed, rows=8, length=32, *, ask_rate=0.12, questions=None):
    """Requests with an operand that has no record (a filler byte or an unused name): the marker makes the following
    bytes operands, whatever they look like, and the answer is unresolved. One- and two-operand markers."""
    b = _Builder('absent', seed, rows, length)
    g = b.g
    for r in range(rows):
        order_ = r15._perm(g, list(NAMES))
        held, unused = order_[:18], order_[18:]
        records = {tasks._key((n,)): tasks._value(tasks.T_END, r15._choice(g, list(DIGITS))) for n in held}
        b.tables[r] = tasks._pages(g, records)
        for t in tasks._positions(g, length, ask_rate, questions, step=6):
            x = r15._choice(g, list(FILLER_POOL)) if r15._rand(g, 2) else r15._choice(g, unused)
            if r15._rand(g, 2):
                marker = r15._choice(g, [tasks.TCHAIN, tasks.INVERSEQ, tasks.ACCUM, tasks.MOVEDQ])
                relation = r15.INVERSE if marker == tasks.INVERSEQ else tasks.REL1
                request = [marker, x]
                goals = [(tasks.QUERY, tasks._key((x,), relation))]
            else:
                marker = r15._choice(g, [tasks.EQUAL, tasks.SUM, tasks.SELECT])
                a = r15._choice(g, held)
                first = marker == tasks.SELECT or r15._rand(g, 2)          # SELECT reads its first operand first
                request = [marker, x, a] if first else [marker, a, x]
                goals = [(tasks.QUERY, tasks._key((x,)))] if first else \
                    _stored([tasks._key((a,))]) + [(tasks.QUERY, tasks._key((x,)))]
            b.ask(r, t, request, goals + [(tasks.UNRESOLVED, None)], 0, status=1)
    return b.finish()

MAKERS = {'diff': diff, 'order': order, 'pickby': pickby, 'cond': cond, 'comp2': comp2, 'comp3': comp3,
          'recx': recx, 'altrel': altrel, 'fallback': fallback, 'spell': spell, 'absent': absent}


def make(family: str, seed: int, rows: int = 8, **options):
    if family in MAKERS:
        return MAKERS[family](seed, rows, **options)
    if family in NEW18:
        return tasks18.make(family, seed, rows, **options)
    return tasks.make(family, seed, rows, **options)


# ------------------------------------------------------------------ variation
def _map_bytes(ep, table: torch.Tensor):
    def bytes_of(v):
        return table[v.long()].to(v.dtype)

    def pages_of(p):
        if p is None:
            return None
        out = p.clone()
        out[..., 8:] = bytes_of(p[..., 8:])
        return out
    return dataclasses.replace(ep, x=bytes_of(ep.x), y=bytes_of(ep.y), pages=pages_of(ep.pages),
                               pages2=pages_of(ep.pages2), goal_key=bytes_of(ep.goal_key))


def renaming(generator: torch.Generator, pool=IDENTITY_POOL, names=NAMES) -> torch.Tensor:
    """An injective map of ``names`` into ``pool`` (every other byte fixed)."""
    table = torch.arange(256)
    picked = torch.tensor(pool)[torch.randperm(len(pool), generator=generator)[:len(names)]]
    table[list(names)] = picked
    return table


def rename(ep, generator: torch.Generator, pool=IDENTITY_POOL):
    """Rename every identity byte consistently across requests, pages, answers and program keys."""
    return _map_bytes(ep, renaming(generator, pool))


def filler_positions(ep, original) -> torch.Tensor:
    """Filler bytes of the generator's alphabet that are not request arguments."""
    fill = torch.isin(ep.x, torch.tensor(original))
    if ep.family == 'pick3':                                # its digit argument is part of the request
        for r, t in ep.mask.nonzero().tolist():
            fill[r, t - 2] = False
    for name in ('write', 'erase', 'read'):
        fill &= ~ep.ops[name]
    return fill


def refill(ep, alphabet, generator: torch.Generator, original=DIGITS):
    """Replace the filler with independent draws from ``alphabet``."""
    fill = filler_positions(ep, original)
    x = ep.x.clone()
    draws = torch.tensor(alphabet)[torch.randint(0, len(alphabet), x.shape, generator=generator)]
    x[fill] = draws[fill].to(x.dtype)
    return dataclasses.replace(ep, x=x)


def decoys(ep, generator: torch.Generator, rate: float = 0.04, original=DIGITS):
    """Request markers followed by filler: retrieval-like surface cues whose correct decision is direct."""
    fill = filler_positions(ep, original)
    x = ep.x.clone()
    free = fill[:, :-1] & fill[:, 1:] & ~ep.mask[:, :-1] & ~ep.mask[:, 1:]
    hit = free & (torch.rand(free.shape, generator=generator) < rate)
    marks = torch.tensor(DECOY_MARKERS)[torch.randint(0, len(DECOY_MARKERS), free.shape, generator=generator)]
    x[:, :-1][hit] = marks[hit].to(x.dtype)
    return dataclasses.replace(ep, x=x)


def subset(pool, size: int, generator: torch.Generator) -> tuple:
    return tuple(pool[i] for i in torch.randperm(len(pool), generator=generator)[:size].tolist())


def vary(ep, family: str, generator: torch.Generator, *, filler_rate: float = 0.5, decoy_rate: float = 0.0):
    """Training variation of one episode: identities renamed and fillers of marker-led families replaced. Marker
    decoys are off (PROTOCOL Amendment 1): they taught that a marker is followed by an operand only if the byte looks
    like a familiar identity."""
    if family in MARKED:
        if float(torch.rand((), generator=generator)) < filler_rate:
            alphabet = subset(FILLER_POOL, 10, generator)
            ep = refill(ep, alphabet, generator)
            ep = decoys(ep, generator, decoy_rate, original=alphabet)
        else:
            ep = decoys(ep, generator, decoy_rate)
    elif family in LEGACY_MARKED and bool(torch.isin(ep.x, torch.tensor(DIGITS)).any()):
        ep = refill(ep, subset(LEGACY_FILLER_POOL, 10, generator), generator)
    return rename(ep, generator)


# ------------------------------------------------------------------ annotations for the R20 program
@dataclasses.dataclass
class Annotation:
    """Per transaction (flat ``row * T + t``): transformation steps ``(after, n, x, kx, y, ky, r)`` to take after the
    ``n``-th ``after`` operation; the persist label and whether it applies; a read of the persistent objective."""
    combine: dict
    persist: torch.Tensor
    persist_care: torch.Tensor
    objective: torch.Tensor


def _record(pages: torch.Tensor, key) -> torch.Tensor:
    want = torch.tensor(list(fx.NAMESPACE) + list(key), dtype=torch.long)
    hit = (pages[:, :24].long() == want).all(-1).nonzero()
    return pages[int(hit[0]), 24:32].long() if len(hit) else torch.zeros(8, dtype=torch.long)


def _plan(family: str, ep, r: int, t: int, keys: list) -> list:
    """The transformations of one scored question as ``(after, n, x, kx, y, ky, result)``."""
    pages = ep.pages_at(r, t)
    values = [_record(pages, k) for k in keys]
    v = [int(a[1]) for a in values]
    k = [int(a[0]) for a in values]
    yes, no = tasks.YES, tasks.NO
    if family == 'compare_prev':
        if int(ep.x[r, t - 1]) != tasks18.COMPARE:
            return []
        earlier = [u for u in range(t) if bool(ep.mask[r, u]) and int(ep.status[r, u]) == 0]
        before = int(ep.y[r, earlier[-1]]) if earlier else 0       # the retained previous answer
        return [('observe', len(keys), before, 0, v[-1], k[-1], yes if v[-1] == before else no)]
    if family in ('equal', 'conflict'):
        result = yes if v[0] == v[1] else (no if family == 'equal' else tasks.DISAGREE)
        return [('bind', 2, v[0], k[0], v[1], k[1], result)]
    if family == 'shared':                              # queries: person, firm, person, firm
        return [('bind', 2, v[1], k[1], v[3], k[3], yes if v[1] == v[3] else no)]
    if family == 'join':
        symbols = SYMBOLS
        answer = symbols[(VALUES.index(v[0]) + VALUES.index(v[1])) % len(symbols)]
        return [('bind', 2, v[0], k[0], v[1], k[1], answer)]
    if family in ('sum', 'recx'):
        return [('bind', 2, v[0], k[0], v[1], k[1], _digit(v[0] - 48 + v[1] - 48))]
    if family == 'diff':
        return [('bind', 2, v[0], k[0], v[1], k[1], _digit(v[0] - v[1]))]
    if family == 'cond':
        r_ = v[0] - 48 + (v[1] - 48 if k[0] == tasks.T_FLAG else -(v[1] - 48))
        return [('bind', 2, v[0], k[0], v[1], k[1], _digit(r_))]
    if family == 'three':
        first = _digit(v[0] - 48 + v[1] - 48)
        return [('bind', 2, v[0], k[0], v[1], k[1], first),
                ('bind', 3, first, 0, v[2], k[2], _digit(first - 48 + v[2] - 48))]
    if family == 'order':
        return [('bind', 2, v[0], k[0], v[1], k[1], yes if v[0] > v[1] else no)]
    if family == 'pickby':
        return [('bind', 3, v[0], k[0], v[1], k[1], yes if v[0] == v[1] else no)]
    if family == 'negq':
        stated = int(ep.x[r, t])
        result = no if k[0] == tasks.T_NOT or v[0] != stated else yes
        return [('bind', 1, v[0], k[0], stated, 0, result)]
    if family == 'accum':
        steps, flag = [], None
        for i in range(len(keys)):
            seen = k[i] == tasks.T_FLAG or flag == yes
            result = yes if seen else no
            x = (v[i], k[i]) if flag is None else (flag, 0)
            steps.append(('observe', i + 1, x[0], x[1], v[i], k[i], result))
            flag = result
        return steps
    return []


def annotate(ep) -> Annotation:
    B, T = ep.x.shape
    combine = {}
    persist = torch.zeros(B * T, dtype=torch.bool)
    care = (ep.mask & ep.engage).reshape(-1).clone()
    objective = torch.zeros(B * T, dtype=torch.bool)
    for r in range(B):
        active = None
        for t in range(T):
            if not bool(ep.mask[r, t]):
                continue
            i = r * T + t
            family = ep.family
            if family == 'spell':
                if int(ep.x[r, t]) == MORE:
                    objective[i] = True
                    if active is not None:
                        n, at = active
                        persist[i] = at + 1 < n
                        active = (n, at + 1) if at + 1 < n else None
                elif t > 0 and int(ep.x[r, t - 1]) == SPELL:
                    record = _record(ep.pages_at(r, t), tasks._key((int(ep.x[r, t]),)))
                    n = int((record[1:] > 0).sum())
                    persist[i] = n > 1
                    active = (n, 1) if n > 1 else None
                continue
            if not bool(ep.engage[r, t]) or int(ep.status[r, t]) != 0:
                continue
            goals = ep.goal_op[r, t].tolist()
            keys = [ep.goal_key[r, t, j].tolist() for j, g in enumerate(goals) if g == tasks.QUERY]
            plan = _plan(family, ep, r, t, keys)
            if plan:
                combine[i] = plan
    return Annotation(combine, persist, care, objective)
