"""R18 families, in the R16 episode format; the R16 generators are unchanged.

``again``         ``T K`` answers a typed chain; later ``^`` alone asks for that same answer again. Nothing visible
                  at the second question names it, so only state carried across positions can answer.
``compare_prev``  ``T K1`` then ``= K2``: does K2's chain end in the same value as the previous answer? Needs the
                  carried answer and a new retrieval.
``multibyte``     the two payload bytes of one record, asked at two successive questions: exact two-byte output
                  across two commits.

Programs and answers are supervision and scoring only.
"""
from __future__ import annotations

from ..native import tasks
from ..native.tasks import FINISH, NAMES, QUERY, T_END, T_REF

AGAIN, FIRST_BYTE, SECOND_BYTE, COMPARE = 0xAA, 0xAB, 0xAC, 0xAD
NEW18 = ('again', 'compare_prev', 'multibyte')


class _Builder(tasks._Builder):
    def __init__(self, family: str, seed: int, rows: int, length: int):
        super().__init__('tchain', seed, rows, length)      # the kind index is metadata only
        self.ep.family = family


def _chains(g, names, depth: int) -> tuple:
    """``depth`` typed references ending in a terminal record, plus filler records for every other name."""
    main = tasks.r15._perm(g, list(names))[:depth]
    records = {tasks._key((n,)): tasks._value(T_REF, m) for n, m in zip(main, main[1:])}
    terminal = tasks.r15._choice(g, names)
    records[tasks._key((main[-1],))] = tasks._value(T_END, terminal)
    return main, records, terminal


def _pairs(g, length: int, questions: int | None) -> list:
    """Positions of (first, second) questions: the second at least six bytes later."""
    count = questions or (2 if length >= 40 else 1)
    out, at = [], 2 + tasks.r15._rand(g, 4)
    for _ in range(count):
        first, second = at, at + 6 + tasks.r15._rand(g, 6)
        if second >= length:
            break
        out.append((first, second))
        at = second + 3 + tasks.r15._rand(g, 3)
    return out


def again(seed: int, rows: int = 8, length: int = 32, *, depths=(1, 2, 3), questions: int | None = None,
          names: tuple = NAMES):
    b = _Builder('again', seed, rows, length)
    g = b.g
    for r in range(rows):
        d = tasks.r15._choice(g, list(depths))
        main, records, terminal = _chains(g, names, d)
        tasks._filler_records(g, names, records)
        b.tables[r] = tasks._pages(g, records)
        for p1, p2 in _pairs(g, length, questions):
            keys = [tasks._key((n,)) for n in main]
            b.ask(r, p1, [tasks.TCHAIN, main[0]], tasks._queries(keys) + [(FINISH, None)], terminal)
            b.ask(r, p2, [AGAIN], [(FINISH, None)], terminal, compute=True)
    return b.finish()


def compare_prev(seed: int, rows: int = 8, length: int = 32, *, depths=(1, 2), questions: int | None = None,
                 names: tuple = NAMES, equal_rate: float = 0.5):
    b = _Builder('compare_prev', seed, rows, length)
    g = b.g
    for r in range(rows):
        order = tasks.r15._perm(g, list(names))
        d1, d2 = tasks.r15._choice(g, list(depths)), tasks.r15._choice(g, list(depths))
        first, second = order[:d1], order[d1:d1 + d2]
        value = tasks.r15._choice(g, names[:8])
        other = value if float(tasks.torch.rand((), generator=g)) < equal_rate else \
            tasks.r15._choice(g, [x for x in names[:8] if x != value])
        records = {}
        for chain, end in ((first, value), (second, other)):
            records.update({tasks._key((n,)): tasks._value(T_REF, m) for n, m in zip(chain, chain[1:])})
            records[tasks._key((chain[-1],))] = tasks._value(T_END, end)
        tasks._filler_records(g, names, records)
        b.tables[r] = tasks._pages(g, records)
        for p1, p2 in _pairs(g, length, questions):
            b.ask(r, p1, [tasks.TCHAIN, first[0]],
                  tasks._queries([tasks._key((n,)) for n in first]) + [(FINISH, None)], value)
            b.ask(r, p2, [COMPARE, second[0]],
                  tasks._queries([tasks._key((n,)) for n in second]) + [(FINISH, None)],
                  tasks.YES if other == value else tasks.NO, compute=True)
    return b.finish()


def multibyte(seed: int, rows: int = 8, length: int = 32, *, questions: int | None = None, names: tuple = NAMES):
    b = _Builder('multibyte', seed, rows, length)
    g = b.g
    for r in range(rows):
        records = {tasks._key((n,)): tasks._value(T_END, tasks.r15._choice(g, names), tasks.r15._choice(g, names))
                   for n in names}
        b.tables[r] = tasks._pages(g, records)
        for p1, p2 in _pairs(g, length, questions):
            a = tasks.r15._choice(g, list(names))
            key = tasks._key((a,))
            payload = records[key]
            b.ask(r, p1, [FIRST_BYTE, a], [(QUERY, key), (FINISH, None)], payload[1])
            b.ask(r, p2, [SECOND_BYTE, a], [(QUERY, key), (FINISH, None)], payload[2])
    return b.finish()


MAKERS = {'again': again, 'compare_prev': compare_prev, 'multibyte': multibyte}


def make(family: str, seed: int, rows: int = 8, **options):
    if family in MAKERS:
        return MAKERS[family](seed, rows, **options)
    return tasks.make(family, seed, rows, **options)
