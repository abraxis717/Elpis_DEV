"""R16 task families in one episode format.

Legacy R14/R15 families keep their generators; their action programs are derived from their own gold reads,
revision marks and memory annotations (``convert``). The new families state termination, binding, accumulation,
revision and composition in the record type byte (value byte 0), with names, references and answers drawn from
one alphabet, so terminality is visible only in the evidence.

Everything beyond the bytes and the resident pages (programs, answers, masks, families) is used for supervision
and scoring only.
"""
from __future__ import annotations

import dataclasses

import torch

from ..recurrent import data as r15
from ..relational import fixtures as fx
from ..relational import fixtures14 as f14

QUERY, STORE, REFINE, REVISE, FINISH, UNRESOLVED = range(6)
OPS = ('query', 'store', 'refine', 'revise', 'finish', 'unresolved')
STATUS = ('terminal', 'reference', 'moved', 'note', 'negated', 'flag', 'missing')
TERMINAL, REFERENCE, MOVED_S, NOTE_S, NEGATED, FLAGGED, MISSING = range(7)
GOALS = 22
PAGES = 56                                  # every new-family table (the resident bound is 64)

NAMES = r15.NODES                           # 'A'..'X'
UNSEEN = tuple(range(0xE1, 0xF1))           # identities no training episode contains
DIGITS = fx.DIGITS
COUNTS = r15.COUNTS
# request markers and record type bytes: disjoint from every legacy alphabet
TCHAIN, COUNTED, EQUAL, LARGER, SUM, SELECT, THREE, SHARED, NEGQ, INVERSEQ, ACCUM, MOVEDQ, CONFLICT, MULTI = \
    range(0x90, 0x9E)
PICK3, SWITCHQ = 0x9E, 0x9F                  # R17 diagnostics: same-prefix operands, remembered switch
T_REF, T_END, T_MOVED, T_NOTE, T_NOT, T_FLAG = range(0xA0, 0xA6)
REL1, REL2 = 0xA8, 0xA9
YES, NO, DISAGREE = 0xB8, 0xB9, 0xBA

NEW_KINDS = ('tchain', 'counted', 'equal', 'larger', 'sum', 'select', 'three', 'shared', 'negq', 'inverse',
             'accum', 'movedq', 'conflict', 'multi', 'pick3', 'switchq')
KINDS = r15.KINDS + NEW_KINDS
KIND = {name: i for i, name in enumerate(KINDS)}
DIRECT_KINDS = ('local', 'temporal', 'geometric')
COMPUTED = ('equal', 'sum', 'three', 'shared', 'negq', 'accum', 'conflict', 'join')


@dataclasses.dataclass
class Episode(r15.Episode):
    goal_op: torch.Tensor | None = None          # [B, T, GOALS] the program of each question, -1 padded
    goal_key: torch.Tensor | None = None         # [B, T, GOALS, 16] the key bytes each query goal asks for
    engage: torch.Tensor | None = None           # [B, T] the question needs the control path
    memory_care: torch.Tensor | None = None      # [B, T] the memory annotation here is mandatory
    compute: torch.Tensor | None = None          # [B, T] the answer is computed, not copied


def page_status(value0: torch.Tensor) -> torch.Tensor:
    """The status class of a record from its first value byte (the generator's record type or legacy alphabet)."""
    out = torch.full_like(value0, REFERENCE)
    for byte, status in ((T_REF, REFERENCE), (T_END, TERMINAL), (T_MOVED, MOVED_S), (T_NOTE, NOTE_S),
                         (T_NOT, NEGATED), (T_FLAG, FLAGGED), (r15.OTHER, MOVED_S)):
        out = torch.where(value0 == byte, status, out)
    terminal = ((value0 >= fx.VALUES[0]) & (value0 <= fx.SYMBOLS[-1]) & (value0 != r15.OTHER))
    return torch.where(terminal, TERMINAL, out)


def _empty_goals(B: int, T: int) -> tuple:
    return torch.full((B, T, GOALS), -1), torch.zeros(B, T, GOALS, 16, dtype=torch.long)


def _write_goals(goal_op, goal_key, r: int, t: int, goals: list) -> None:
    for i, (op, key) in enumerate(goals[:GOALS]):
        goal_op[r, t, i] = op
        if key is not None:
            goal_key[r, t, i] = torch.tensor(list(key), dtype=torch.long)


def _extend(ep: r15.Episode, goal_op, goal_key, engage, care, compute) -> Episode:
    fields = {f.name: getattr(ep, f.name) for f in dataclasses.fields(r15.Episode)}
    return Episode(**fields, goal_op=goal_op, goal_key=goal_key, engage=engage, memory_care=care, compute=compute)


# ------------------------------------------------------------------ legacy families
def _current_value(ep: r15.Episode) -> r15.Episode:
    """``!`` after a remembered key asks for its current value (held ``live``). The R14 ``register_lookup``
    program answers the same observation from the value stored at write time, which only holds because its pages
    never change; the two programs cannot both be taught. It follows the current-value protocol here: the key is
    kept at position 1, read at ``!`` and queried (PROTOCOL_AMENDMENT_2)."""
    ops = {k: v.clone() for k, v in ep.ops.items()}
    ops['write'][:, 1], ops['key'][:, 1], ops['value'][:, 1] = True, f14.K['const0'], f14.V['prev']
    ops['read_key'][ops['read'] & (ep.x == r15.LIVE)] = f14.K['const0']
    path, depth = ep.path.clone(), ep.depth.clone()
    for r, t in ep.mask.nonzero().tolist():
        page = (ep.pages[r, :, 8:24] == ep.x[r, 0]).all(-1).nonzero()
        path[r, t, 0], depth[r, t] = int(page[0]), 1
    return dataclasses.replace(ep, ops=ops, path=path, depth=depth)


def convert(ep: r15.Episode) -> Episode:
    """Programs of the legacy families from their gold reads: query each gold page's key in order, revise where
    the episode marks it, then finish with the answer or report unresolved."""
    B, T = ep.x.shape
    if ep.family == 'register_lookup':
        ep = _current_value(ep)
    goal_op, goal_key = _empty_goals(B, T)
    direct = torch.zeros(B, T, dtype=torch.bool)
    for name in DIRECT_KINDS:
        if name in r15.KIND:
            direct |= ep.kind == r15.KIND[name]
    engage = ep.mask & ~direct
    compute = torch.zeros(B, T, dtype=torch.bool)
    care = torch.ones(B, T, dtype=torch.bool)
    early = (ep.x[:, :1] >= NAMES[0]) & (ep.x[:, :1] <= NAMES[-1]) & ~ep.ops['write'].any(1)[:, None]
    care[:, :2] &= ~early.expand(B, min(2, T))
    if ep.family in ('join', 'pair'):                       # solved with operand slots, not memory
        care[:] = False
    for r, t in ep.mask.nonzero().tolist():
        if not bool(engage[r, t]):
            continue
        pages = ep.pages_at(r, t)
        key_of = lambda i: tuple(pages[i, 8:24].tolist())                                      # noqa: E731
        goals: list = []
        if ep.family == 'join':
            goals = [(QUERY, key_of(int(ep.path[r, t - 1, 0]))), (STORE, None),
                     (QUERY, key_of(int(ep.path[r, t, 0]))), (STORE, None), (FINISH, None)]
            compute[r, t] = True
        else:
            d = int(ep.depth[r, t])
            unresolved = int(ep.status[r, t]) != 0
            read = []
            for k in range(min(d, 16)):
                at = int(ep.path[r, t, k])
                if at < 0:
                    break
                read.append(at)
                goals.append((QUERY, key_of(at)))
                if int(ep.revision[r, t]) == k + 1 and k + 1 < d:
                    goals.append((REVISE, None))
            if unresolved and d <= 16 and len(read) < d:    # a missing link: the query that must fail
                byte = int(pages[read[-1], 24]) if read else int(ep.x[r, t])
                goals.append((QUERY, (byte,) * 16))
            goals.append((UNRESOLVED if unresolved else FINISH, None))
        _write_goals(goal_op, goal_key, r, t, goals)
    return _extend(ep, goal_op, goal_key, engage, care, compute)


# ------------------------------------------------------------------ new families
def _key(name: tuple, relation: int = REL1) -> tuple:
    head = [name[0]] * 8 if len(name) == 1 else list(name) + [0] * (8 - len(name))
    return tuple(head + [relation] * 8)


def _value(kind: int, *payload: int) -> tuple:
    return tuple([kind, *payload] + [0] * (7 - len(payload)))


def _pages(g, records: dict) -> torch.Tensor:
    """``key -> value`` records plus foreign-namespace pages up to ``PAGES``, in a random candidate order."""
    cue = list(fx.NAMESPACE)
    pages = [cue + list(k) + list(v) for k, v in records.items()]
    while len(pages) < PAGES:
        name = r15._choice(g, NAMES)
        pages.append(list(fx.OTHER_NAMESPACE) + list(_key((name,))) + list(_value(T_END, r15._choice(g, NAMES))))
    order = torch.randperm(len(pages), generator=g).tolist()
    return torch.tensor([pages[i] for i in order], dtype=torch.uint8)


def _index(pages: torch.Tensor, key: tuple) -> int:
    want = torch.tensor(list(fx.NAMESPACE) + list(key), dtype=torch.uint8)
    hit = (pages[:, :24] == want).all(-1).nonzero()
    return int(hit[0]) if len(hit) else -1


def _filler_records(g, names, records: dict, relations=(REL1,), exclude=()) -> None:
    for name in names:
        for rel in relations:
            key = _key((name,), rel)
            if key in records or key in exclude:
                continue
            target = r15._choice(g, names)
            records[key] = _value(T_END if float(torch.rand((), generator=g)) < 0.3 else T_REF, target)


def _positions(g, length: int, ask_rate: float, questions: int | None, start: int = 3, step: int = 5) -> list:
    free = list(range(start, length, step))
    if questions is not None:
        return sorted(r15._perm(g, free)[:questions])
    return [t for t in free if float(torch.rand((), generator=g)) < ask_rate * step]


class _Builder:
    """Rows of one new family: request bytes, resident tables and programs."""

    def __init__(self, family: str, seed: int, rows: int, length: int):
        self.g = fx._gen(seed)
        self.ep = r15.empty(family, rows, length, DIGITS, self.g)
        self.goal_op, self.goal_key = _empty_goals(rows, length)
        self.compute = torch.zeros(rows, length, dtype=torch.bool)
        self.tables: list = [None] * rows
        self.family = family

    def ask(self, r: int, t: int, request: list, goals: list, answer: int, *, status: int = 0,
            compute: bool = False) -> None:
        ep = self.ep
        ep.x[r, t - len(request) + 1: t + 1] = torch.tensor(request)
        ep.y[r, t], ep.mask[r, t], ep.kind[r, t] = answer, True, KIND[self.family]
        ep.status[r, t] = status
        keys = [k for op, k in goals if op == QUERY]
        ep.depth[r, t] = len(keys) if status == 0 else len(keys)
        ep.source[r, t] = r15.LOCAL
        for i, key in enumerate(keys[:r15.MAX_PATH]):
            ep.path[r, t, i] = _index(self.tables[r], key)
        ep.hops[r, t] = min(len(keys), 2)
        _write_goals(self.goal_op, self.goal_key, r, t, goals)
        self.compute[r, t] = compute

    def finish(self) -> Episode:
        ep = self.ep
        ep.pages = torch.stack(self.tables)
        care = torch.ones_like(ep.mask)
        return _extend(ep, self.goal_op, self.goal_key, ep.mask.clone(), care, self.compute)


def _queries(keys: list) -> list:
    return [(QUERY, k) for k in keys]


def tchain(seed: int, rows: int = 8, length: int = 32, *, depths=(1, 2, 3, 4), ask_rate: float = 0.12,
           questions: int | None = None, variant: str | None = None, names: tuple = NAMES,
           edit: str | None = None) -> Episode:
    """``T K``: follow typed records to the terminal one. ``variant``: None, 'missing', 'loop', 'long' or
    'mixed' (chosen per row). ``edit`` ('relevant'/'irrelevant'): a resident edit in the whole context."""
    b = _Builder('tchain', seed, rows, length)
    g = b.g
    edits = fx._gen(seed + 5_000_011)
    for r in range(rows):
        kind = r15._choice(g, [None, None, None, 'missing', 'loop', 'long']) if variant == 'mixed' else variant
        top = 17 if kind == 'long' else max(depths)
        main = r15._perm(g, list(names))[:min(top, len(names))]
        records = {_key((n,)): _value(T_REF, m) for n, m in zip(main, main[1:])}
        terminal = r15._choice(g, names)
        records[_key((main[-1],))] = _value(T_END, terminal)
        if kind == 'loop':
            cut = 2 + r15._rand(g, max(len(main) - 2, 1))
            records[_key((main[cut - 1],))] = _value(T_REF, main[r15._rand(g, cut - 1)])
        hidden = None
        if kind == 'missing':
            hidden = main[1 + r15._rand(g, len(main) - 1)]
            del records[_key((hidden,))]
        _filler_records(g, names, records, exclude={_key((hidden,))} if hidden else ())
        if edit:
            target = main[-1] if edit == 'relevant' else r15._choice(edits, [n for n in names if n not in main]
                                                                    or [main[0]])
            old = records[_key((target,))]
            records[_key((target,))] = _value(old[0], r15._choice(edits, [n for n in names if n != old[1]]))
            if edit == 'relevant':
                terminal = records[_key((target,))][1]
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            d = 17 if kind == 'long' else r15._choice(g, list(depths))
            start = 0 if kind in ('missing', 'loop', 'long') else len(main) - d
            path = main[start:]
            if kind == 'loop':
                seen, at, keys = set(), path[0], []
                while at not in seen:
                    seen.add(at)
                    keys.append(_key((at,)))
                    at = records[_key((at,))][1]
                b.ask(r, t, [TCHAIN, path[0]], _queries(keys[:16]) + [(UNRESOLVED, None)], terminal, status=1)
            elif kind == 'missing':
                keys = [_key((n,)) for n in path[:path.index(hidden) + 1]]
                b.ask(r, t, [TCHAIN, path[0]], _queries(keys) + [(UNRESOLVED, None)], terminal, status=1)
            elif kind == 'long':
                b.ask(r, t, [TCHAIN, path[0]], _queries([_key((n,)) for n in path[:16]]) + [(UNRESOLVED, None)],
                      terminal, status=1)
            else:
                b.ask(r, t, [TCHAIN, path[0]], _queries([_key((n,)) for n in path]) + [(FINISH, None)], terminal)
    return b.finish()


def counted(seed: int, rows: int = 8, length: int = 32, *, counts=tuple(range(1, 9)), cycle: int = 0,
            ask_rate: float = 0.12, questions: int | None = None, names: tuple = NAMES) -> Episode:
    """``C n K``: the name ``n`` references ahead on a cycle (the count is visible; revisits are legal)."""
    b = _Builder('counted', seed, rows, length)
    g = b.g
    for r in range(rows):
        order, records = r15._perm(g, list(names)), {}
        size = cycle or r15._choice(g, [6, 8, 12])
        nxt = {}
        for i in range(0, len(order), size):
            ring = order[i:i + size]
            for j, n in enumerate(ring):
                nxt[n] = ring[(j + 1) % len(ring)]
                records[_key((n,))] = _value(T_REF, nxt[n])
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            n = r15._choice(g, list(counts))
            start = r15._choice(g, list(names))
            keys, at = [], start
            for _ in range(n):
                keys.append(_key((at,)))
                at = nxt[at]
            b.ask(r, t, [COUNTED, COUNTS[n - 1], start], _queries(keys) + [(FINISH, None)], at)
    return b.finish()


def _operands(seed: int, rows: int, length: int, family: str, arity: int, values: tuple, marker: int,
              answer_of, ask_rate: float, questions: int | None, names: tuple, equal_rate: float = 0.0,
              compute: bool = True) -> Episode:
    b = _Builder(family, seed, rows, length)
    g = b.g
    for r in range(rows):
        picked = r15._perm(g, list(names))
        held = {n: r15._choice(g, values) for n in names}
        if equal_rate and float(torch.rand((), generator=g)) < equal_rate:
            held[picked[1]] = held[picked[0]]
        b.tables[r] = _pages(g, {_key((n,)): _value(T_END, held[n]) for n in names})
        for t in _positions(g, length, ask_rate, questions, step=6):
            operands = picked[:arity] if t < 10 else r15._perm(g, list(names))[:arity]
            goals = []
            for n in operands:
                goals += [(QUERY, _key((n,))), (STORE, None)]
            b.ask(r, t, [marker, *operands], goals + [(FINISH, None)], answer_of([held[n] for n in operands]),
                  compute=compute)
    return b.finish()


def equal(seed, rows=8, length=32, *, ask_rate=0.12, questions=None, names=NAMES):
    """``E A B``: do A's and B's values match?"""
    return _operands(seed, rows, length, 'equal', 2, NAMES[:6], EQUAL,
                     lambda v: YES if v[0] == v[1] else NO, ask_rate, questions, names, equal_rate=0.4)


def larger(seed, rows=8, length=32, *, ask_rate=0.12, questions=None, names=NAMES):
    """``L A B``: the larger of two digit values."""
    return _operands(seed, rows, length, 'larger', 2, DIGITS, LARGER, max, ask_rate, questions, names,
                     compute=False)


def sum_(seed, rows=8, length=32, *, ask_rate=0.12, questions=None, names=NAMES):
    """``S A B``: the sum of two digit values modulo ten."""
    return _operands(seed, rows, length, 'sum', 2, DIGITS, SUM,
                     lambda v: DIGITS[(v[0] - 48 + v[1] - 48) % 10], ask_rate, questions, names)


def three(seed, rows=8, length=32, *, ask_rate=0.12, questions=None, names=NAMES):
    """``3 A B C``: the sum of three digit values modulo ten."""
    return _operands(seed, rows, length, 'three', 3, DIGITS, THREE,
                     lambda v: DIGITS[sum(x - 48 for x in v) % 10], ask_rate, questions, names)


def select(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.12, questions: int | None = None,
           names: tuple = NAMES) -> Episode:
    """``? A B``: B's value if A's record is flagged, else A's value."""
    b = _Builder('select', seed, rows, length)
    g = b.g
    for r in range(rows):
        records = {}
        for n in names:
            kind = T_FLAG if float(torch.rand((), generator=g)) < 0.5 else T_END
            records[_key((n,))] = _value(kind, r15._choice(g, NAMES))
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            a, c = r15._perm(g, list(names))[:2]
            if records[_key((a,))][0] == T_FLAG:
                records_c = records[_key((c,))]
                goals = [(QUERY, _key((a,))), (QUERY, _key((c,))), (FINISH, None)]
                b.ask(r, t, [SELECT, a, c], goals, records_c[1])
            else:
                b.ask(r, t, [SELECT, a, c], [(QUERY, _key((a,))), (FINISH, None)], records[_key((a,))][1])
    return b.finish()


def shared(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.12, questions: int | None = None,
           names: tuple = NAMES) -> Episode:
    """``= A B``: do the employers of A and of B sit in the same city?"""
    b = _Builder('shared', seed, rows, length)
    g = b.g
    for r in range(rows):
        order = r15._perm(g, list(names))
        people, firms = order[:16], order[16:]
        cities = NAMES[:3]
        records = {_key((p,)): _value(T_REF, r15._choice(g, firms)) for p in people}
        records.update({_key((f,)): _value(T_END, r15._choice(g, cities)) for f in firms})
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions, step=8):
            a, c = r15._perm(g, list(people))[:2]
            goals, ends = [], []
            for p in (a, c):
                firm = records[_key((p,))][1]
                goals += [(QUERY, _key((p,))), (QUERY, _key((firm,))), (STORE, None)]
                ends.append(records[_key((firm,))][1])
            b.ask(r, t, [SHARED, a, c], goals + [(FINISH, None)], YES if ends[0] == ends[1] else NO, compute=True)
    return b.finish()


def negq(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.12, questions: int | None = None,
         names: tuple = NAMES) -> Episode:
    """``N A v``: is A's value v? A record states its value, or states that it is not v."""
    b = _Builder('negq', seed, rows, length)
    g = b.g
    values = NAMES[:5]
    for r in range(rows):
        records = {}
        for n in names:
            kind = T_NOT if float(torch.rand((), generator=g)) < 0.33 else T_END
            records[_key((n,))] = _value(kind, r15._choice(g, values))
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            a = r15._choice(g, list(names))
            kind, stated = records[_key((a,))][:2]
            v = stated if kind == T_NOT or float(torch.rand((), generator=g)) < 0.5 else \
                r15._choice(g, [x for x in values if x != stated])
            answer = NO if kind == T_NOT or v != stated else YES
            b.ask(r, t, [NEGQ, a, v], [(QUERY, _key((a,))), (STORE, None), (FINISH, None)], answer, compute=True)
    return b.finish()


def inverse(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.12, questions: int | None = None,
            names: tuple = NAMES) -> Episode:
    """``I v``: whose value is v (the inverse records are keyed by the value)."""
    b = _Builder('inverse', seed, rows, length)
    g = b.g
    for r in range(rows):
        owners = r15._perm(g, list(names))
        records = {}
        for n, v in zip(names, owners):
            records[_key((v,), r15.INVERSE)] = _value(T_END, n)
            records[_key((n,))] = _value(T_END, v)
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            v = r15._choice(g, list(names))
            key = _key((v,), r15.INVERSE)
            b.ask(r, t, [INVERSEQ, v], [(QUERY, key), (FINISH, None)], records[key][1])
    return b.finish()


def accum(seed: int, rows: int = 8, length: int = 32, *, depths=(2, 3, 4), ask_rate: float = 0.12,
          questions: int | None = None, names: tuple = NAMES) -> Episode:
    """``A K``: was any record on the way to the terminal one flagged? Needs every observation, not the last."""
    b = _Builder('accum', seed, rows, length)
    g = b.g
    for r in range(rows):
        main = r15._perm(g, list(names))[:max(depths)]
        records = {}
        for i, (n, m) in enumerate(zip(main, main[1:])):
            records[_key((n,))] = _value(T_REF, m)
        records[_key((main[-1],))] = _value(T_END, r15._choice(g, names))
        if float(torch.rand((), generator=g)) < 0.6:
            at = r15._rand(g, len(main) - 1)
            records[_key((main[at],))] = _value(T_FLAG, main[at + 1])
        _filler_records(g, names, records)
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            d = r15._choice(g, list(depths))
            path = main[len(main) - d:]
            flagged = any(records[_key((n,))][0] == T_FLAG for n in path)
            b.ask(r, t, [ACCUM, path[0]], _queries([_key((n,)) for n in path]) + [(FINISH, None)],
                  YES if flagged else NO, compute=True)
    return b.finish()


def movedq(seed: int, rows: int = 8, length: int = 32, *, depths=(3, 4, 5), ask_rate: float = 0.12,
           questions: int | None = None, names: tuple = NAMES, moved_rate: float = 0.7) -> Episode:
    """``M K``: follow relation 1 until a 'moved' record, after which relation 2 applies (a late reinterpretation
    that later records do not repeat). 'note' records are irrelevant additional evidence."""
    b = _Builder('movedq', seed, rows, length)
    g = b.g
    for r in range(rows):
        d = max(depths)
        main = r15._perm(g, list(names))[:d]
        move = r15._rand(g, d - 2) if float(torch.rand((), generator=g)) < moved_rate else None
        records = {}
        for i in range(d):
            rel = REL2 if move is not None and i > move else REL1
            if i == d - 1:
                records[_key((main[i],), rel)] = _value(T_END, r15._choice(g, names))
                continue
            kind = T_MOVED if i == move else (T_NOTE if float(torch.rand((), generator=g)) < 0.2 else T_REF)
            records[_key((main[i],), rel)] = _value(kind, main[i + 1])
        _filler_records(g, names, records, relations=(REL1, REL2))       # the other relation leads elsewhere
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            goals, rel, i = [], REL1, 0
            while True:
                key = _key((main[i],), rel)
                kind, payload = records[key][0], records[key][1]
                goals.append((QUERY, key))
                if kind == T_END:
                    break
                if kind == T_MOVED:
                    goals.append((REVISE, None))
                    rel = REL2
                i += 1
            b.ask(r, t, [MOVEDQ, main[0]], goals + [(FINISH, None)], payload)
    return b.finish()


def conflict(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.12, questions: int | None = None,
             names: tuple = NAMES) -> Episode:
    """``! A``: two sources state A's value; answer it, or report that they disagree."""
    b = _Builder('conflict', seed, rows, length)
    g = b.g
    for r in range(rows):
        records, held = {}, {}
        for n in names:
            first = r15._choice(g, NAMES[:6])
            second = first if float(torch.rand((), generator=g)) < 0.6 else r15._choice(g, NAMES[:6])
            records[_key((n,), REL1)], records[_key((n,), REL2)] = _value(T_END, first), _value(T_END, second)
            held[n] = (first, second)
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            a = r15._choice(g, list(names))
            first, second = held[a]
            goals = [(QUERY, _key((a,), REL1)), (STORE, None), (QUERY, _key((a,), REL2)), (STORE, None),
                     (FINISH, None)]
            b.ask(r, t, [CONFLICT, a], goals, first if first == second else DISAGREE, compute=first != second)
    return b.finish()


def multi(seed: int, rows: int = 8, length: int = 32, *, depths=(1, 2, 3), ask_rate: float = 0.12,
          questions: int | None = None, names: tuple = NAMES) -> Episode:
    """``W n1 n2``: typed chains whose identities are two bytes (ordered: 'AB' and 'BA' are different)."""
    b = _Builder('multi', seed, rows, length)
    g = b.g
    for r in range(rows):
        ids, used = [], set()
        while len(ids) < 20:
            pair = (r15._choice(g, names[:8]), r15._choice(g, names[:8]))
            if pair[0] != pair[1] and pair not in used:
                used.add(pair)
                ids.append(pair)
            if len(ids) == 12:                                          # anagram distractors
                for a, c in list(ids[:4]):
                    if (c, a) not in used:
                        used.add((c, a))
                        ids.append((c, a))
        main = ids[:max(depths)]
        records = {_key(n): _value(T_REF, *m) for n, m in zip(main, main[1:])}
        records[_key(main[-1])] = _value(T_END, r15._choice(g, names))
        for n in ids[max(depths):]:
            records[_key(n)] = _value(T_END, r15._choice(g, names))
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            d = r15._choice(g, list(depths))
            path = main[len(main) - d:]
            b.ask(r, t, [MULTI, *path[0]], _queries([_key(n) for n in path]) + [(FINISH, None)],
                  records[_key(path[-1])][1])
    return b.finish()

def pick3(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.12, questions: int | None = None,
          names: tuple = NAMES) -> Episode:
    """``P d p1 p2``: follow whichever of the two identities named by p1 and p2 ends in ``d``. Both are three
    bytes and share their first two, so a scorer that reads two bytes cannot tell the two candidates apart."""
    b = _Builder('pick3', seed, rows, length)
    g = b.g
    for r in range(rows):
        firsts = r15._perm(g, list(names))[:8]
        heads = [(x, y) for x, y in zip(r15._perm(g, list(names)), r15._perm(g, list(names)))][:4]
        records, pairs = {}, []
        for i in range(0, 8, 2):
            a, c = firsts[i], firsts[i + 1]
            head = heads[i // 2]
            d1, d2 = r15._perm(g, list(DIGITS))[:2]
            ids = [(*head, d1), (*head, d2)]
            answers = r15._perm(g, list(names))[:2]
            for who, ident, answer in zip((a, c), ids, answers):
                records[_key((who,))] = _value(T_REF, *ident)
                records[_key(ident)] = _value(T_END, answer)
            pairs.append((a, c, ids, answers))
        _filler_records(g, names, records)
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions, step=6):
            a, c, ids, answers = r15._choice(g, pairs)
            swap = float(torch.rand((), generator=g)) < 0.5
            first, second = (c, a) if swap else (a, c)
            held = (ids[1], ids[0]) if swap else (ids[0], ids[1])
            which = r15._rand(g, 2)
            target = held[which]
            answer = records[_key(target)][1]
            goals = [(QUERY, _key((first,))), (STORE, None), (QUERY, _key((second,))), (STORE, None),
                     (QUERY, _key(target)), (FINISH, None)]
            b.ask(r, t, [PICK3, target[2], first, second], goals, answer)
    return b.finish()


def switchq(seed: int, rows: int = 8, length: int = 32, *, depths=(3, 4, 5, 6), ask_rate: float = 0.12,
            questions: int | None = None, names: tuple = NAMES, switch_rate: float = 0.7) -> Episode:
    """``V K``: each record names a primary and an alternate successor. Follow primaries until a 'moved' record;
    from it on, follow alternates. Later records do not repeat the switch, so it has to be remembered; the matched
    chains without a switch are identical up to that record."""
    b = _Builder('switchq', seed, rows, length)
    g = b.g
    for r in range(rows):
        d = max(depths)
        order = r15._perm(g, list(names))
        main, spare = order[:d], order[d:]
        move = r15._rand(g, d - 2) if float(torch.rand((), generator=g)) < switch_rate else None
        records = {}
        for i in range(d):
            decoy = r15._choice(g, spare)
            if i == d - 1:
                records[_key((main[i],))] = _value(T_END, r15._choice(g, names))
                continue
            after = move is not None and i >= move
            pair = (decoy, main[i + 1]) if after else (main[i + 1], decoy)
            records[_key((main[i],))] = _value(T_MOVED if i == move else T_REF, *pair)
        for n in spare:                                             # decoys end at once with another answer
            records[_key((n,))] = _value(T_END, r15._choice(g, names))
        b.tables[r] = _pages(g, records)
        for t in _positions(g, length, ask_rate, questions):
            start = d - r15._choice(g, list(depths))
            if move is not None and start > move:      # the switch record is never seen: primaries, to a decoy
                decoy = records[_key((main[start],))][1]
                goals = [(QUERY, _key((main[start],))), (QUERY, _key((decoy,)))]
                answer = records[_key((decoy,))][1]
            else:
                goals = []
                for i in range(start, d):
                    goals.append((QUERY, _key((main[i],))))
                    if i == move:
                        goals.append((REVISE, None))
                answer = records[_key((main[d - 1],))][1]
            b.ask(r, t, [SWITCHQ, main[start]], goals + [(FINISH, None)], answer)
    return b.finish()


NEW = {'tchain': tchain, 'counted': counted, 'equal': equal, 'larger': larger, 'sum': sum_, 'select': select,
       'three': three, 'shared': shared, 'negq': negq, 'inverse': inverse, 'accum': accum, 'movedq': movedq,
       'conflict': conflict, 'multi': multi, 'pick3': pick3, 'switchq': switchq}


def make(family: str, seed: int, rows: int = 8, **options) -> Episode:
    if family in NEW:
        return NEW[family](seed, rows, **options)
    return convert(r15.make(family, seed, rows, **options))


episode_seed = r15.episode_seed
