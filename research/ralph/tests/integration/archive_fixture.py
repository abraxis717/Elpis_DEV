"""Torch-free stand-in for a Tower Session, for the R9F active-coupling tests.

``ArchiveSession`` mimics the parts of ``elpis_tower.runtime.session.Session`` that the R9F
retriever touches, and nothing else:

* the clock attributes read by ``tower_contract.clock_of`` (``raw.position``, ``raw.oldest``,
  ``s.position``, ``evidence_end``, ``roles``) and ``closed`` / ``_in_cycle``;
* ``select(q)``: HARP-like ranking (unique query trigrams, score += log1p(pages / hits), top
  ``LIMIT`` by score then address, returned in address order) and records of the form
  ``(address, tokens[max(oldest, address - 2) : min(address + 32, position)])`` nested as a
  batch of one, like the Tower's ``TokenHistory.read``. Each call adds 2 to
  ``revision_checks``, as ``Session.select`` calls ``check()`` twice.

Every attribute access from outside is recorded in ``touched`` so tests can assert that the
retriever reads only the clock and calls only ``select``.
"""
import math
from types import SimpleNamespace

PAGE = 32
LIMIT = 32


def page(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) > PAGE:
        raise ValueError(f"record longer than a page: {text!r}")
    return raw + b" " * (PAGE - len(raw))


def measurement(entity: str, value: int, source: str, index: int) -> bytes:
    return page(f"{entity} val: {value} src: {source}{index}")


def alias(name: str, entity: str) -> bytes:
    return page(f"Key {name} links to {entity}")


def trigrams(data: bytes) -> set:
    return {data[i:i + 3] for i in range(len(data) - 2)}


class ArchiveSession:
    _OWN = {"_pages", "_grams", "touched", "queries", "move_clock_on_select", "revision_checks", "state", "_OWN"}

    def __init__(self, pages, *, oldest: int = 0, active: bytes = b"", move_clock_on_select: bool = False):
        object.__setattr__(self, "touched", [])
        archived = [bytes(p) for p in pages]
        if any(len(p) != PAGE for p in archived):
            raise ValueError("pages must be 32 bytes")
        # the active turn follows the archive; like the Tower, its complete pages and its partial
        # tail are searchable too, but they are not archived evidence
        self._pages = archived + [bytes(active[i:i + PAGE]) for i in range(0, len(active), PAGE)]
        self._grams = [trigrams(p) for p in self._pages]
        self.queries = []
        self.move_clock_on_select = move_clock_on_select
        self.revision_checks = 0
        end = oldest + PAGE * len(archived)
        self.closed = False
        self._in_cycle = False
        self.raw = SimpleNamespace(position=end + len(active), oldest=oldest)
        self.s = SimpleNamespace(position=5)
        self.evidence_end = end
        self.roles = [(oldest, end, "HISTORY"), (end, end + len(active), "USER")]
        self.touched.clear()

    def __getattribute__(self, name):
        if not name.startswith("__") and name not in ArchiveSession._OWN:
            object.__getattribute__(self, "touched").append(name)
        return object.__getattribute__(self, name)

    def state(self) -> tuple:
        """Everything a select must leave unchanged (read without recording)."""
        get = object.__getattribute__
        raw, s = get(self, "raw"), get(self, "s")
        return (tuple(get(self, "_pages")), raw.position, raw.oldest, s.position, get(self, "evidence_end"),
                tuple(get(self, "roles")), get(self, "closed"), get(self, "_in_cycle"))

    def select(self, q):
        get = object.__getattribute__
        query = bytes(q)
        if not 3 <= len(query) <= 256:
            raise ValueError("bounded query")
        self.revision_checks += 1
        self.queries.append(query)
        pages, grams = get(self, "_pages"), get(self, "_grams")
        raw = get(self, "raw")
        n = len(pages)
        scores, visits = [0.0] * n, 0
        for gram in sorted(trigrams(query)):
            hits = [i for i in range(n) if gram in grams[i]]
            visits += len(hits)
            for i in hits:
                scores[i] += math.log1p(n / len(hits))
        ranked = sorted((i for i in range(n) if scores[i] > 0), key=lambda i: (-scores[i], i))[:LIMIT]
        ids = sorted(ranked)
        archive = b"".join(pages)
        records = []
        for i in ids:
            address = raw.oldest + PAGE * i
            start, end = max(raw.oldest, address - 2), min(address + PAGE, raw.position)
            records.append((address, [list(archive[start - raw.oldest:end - raw.oldest])]))
        self.revision_checks += 1
        if get(self, "move_clock_on_select"):
            raw.position += 1
        return [PAGE * i + raw.oldest for i in ids], visits, records


def identity(query: bytes) -> bytes:
    return query
