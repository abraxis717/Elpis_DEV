"""Independent reference semantics for the R15 questions: answers computed from the input bytes and the
resident page bytes alone (no generator code, no oracle fields)."""
from __future__ import annotations

NAMESPACE = b'CTXT:ns0'
NODES = frozenset(range(65, 89)) | {89, 90}
TERMINAL = frozenset(range(97, 113))
UNRESOLVED = -1
LIMIT = 16


def table(pages) -> dict:
    """``key -> value bytes`` of the cue's pages; composite keys are ``(key, relation)``."""
    out: dict = {}
    for p in pages.tolist():
        if bytes(p[:8]) != NAMESPACE:
            continue
        a, b = p[8], p[16]
        value = p[24:32]
        v = (value[0], value[1]) if value[0] != value[1] and value == [value[0], value[1]] * 4 else value[0]
        out.setdefault(a if a == b else (a, b), v)
    return out


def follow(t: dict, start: int, limit: int = LIMIT):
    """``(terminal or UNRESOLVED, reads)`` following pointers until a terminal value."""
    at, reads, seen = start, 0, set()
    while at not in TERMINAL:
        if at not in t or at in seen or reads >= limit:
            return UNRESOLVED, reads
        seen.add(at)
        at = t[at]
        reads += 1
    return at, reads


def walk(t: dict, start: int, count: int):
    at = start
    for reads in range(count):
        if at not in t:
            return UNRESOLVED, reads
        at = t[at]
    return at, count


def relation(t: dict, marker: int, entity: int):
    if marker == 0xB3:                                   # owner of an item
        return t.get(entity, UNRESOLVED), 1
    if marker == 0xB4:                                   # the item a person owns
        return t.get((entity, 0xC9), UNRESOLVED), 1
    owner = t.get(entity)
    if owner is None:
        return UNRESOLVED, 1
    if marker == 0xB2:                                   # home city of the owner
        return t.get((owner, 0xC8), UNRESOLVED), 2
    place = t.get(owner)
    if place is None:
        return UNRESOLVED, 2
    return t.get(place, UNRESOLVED), 3


def solve(x: list, t: int, pages_now, pages_first) -> tuple:
    """``(answer byte or UNRESOLVED, reads)`` of the question at position ``t`` of byte row ``x``."""
    current = table(pages_now)
    c = x[t]
    p = x[t - 1] if t else None
    if p is not None and 0xD1 <= p <= 0xE0 and c in NODES:
        return walk(current, c, p - 0xD0)
    if p in (0xB1, 0xB2, 0xB3, 0xB4):
        return relation(current, p, c)
    if t >= 2 and x[t - 2] == 0xB6:                      # redirect
        v = current.get(c)
        if v == ord('r'):
            return current.get(x[t - 1], UNRESOLVED), 2
        return (v if v is not None else UNRESOLVED), 1
    if t >= 2 and x[t - 2] == 0xB5:                      # join of two keys' values
        a, b = current.get(x[t - 1]), current.get(c)
        if a is None or b is None:
            return UNRESOLVED, 1
        return 113 + (a - 97 + b - 97) % 10, 1
    if c == ord('^'):
        v = current.get(p)
        return (v[0], 1) if isinstance(v, tuple) else (UNRESOLVED, 1)
    if p == ord('^'):
        v = current.get(x[t - 2])
        return (v[1], 1) if isinstance(v, tuple) else (UNRESOLVED, 1)
    if c == ord('!'):
        return follow(current, x[0])
    if c == ord('$'):
        return table(pages_first).get(x[0], UNRESOLVED), 0
    if c in NODES:
        return follow(current, c)
    raise ValueError('not a question')
