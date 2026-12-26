"""Batched kernels: the canonical operators applied to the states of many drones at once.

Each kernel gathers per-drone tensors, runs the unchanged canonical code (under
``RowExact`` when more than one row), and returns batched results; the callers
split them into per-drone clones so no drone retains another's rows. With
``exact`` (the default) every row equals the drone's own single-row execution
bit for bit; ``exact=False`` runs the plain batched kernels (equal only to
float rounding) and exists for comparison.

A one-byte step runs the ERSA block as a traced graph of the qualified exact
T=1 specialization (``ooda_dev.specialized``), with lexical fusion before it and
the orient expert after it in their canonical eager form, in the order of
``UnifiedTower.encode_bytes``. The decision is traced too (``Core.decision``)
while no expert is active. Each graph exists for a single row (traced as is) and
for batches (traced under ``RowExact``), retraced after a weight transition.
Longer chunks and ``graph='eager'`` run the canonical code. A chunk of several
bytes is not row-exact when batched (its conv outputs reach ``linear``
transposed, which no batched product reproduces), so in exact mode each row's
chunk runs alone.

``graph='compiled'`` (opt-in, ``exact=False`` only) runs ``torch.compile``
graphs of the same two functions: the ERSA block runs about 1.6 times faster
(about a fifth off a single-drone byte), results equal only to float32 rounding,
and compilation takes tens of seconds once per process (see ``warm_up``).
"""
from __future__ import annotations

import contextlib
import warnings

import torch

from elpis_ooda.runtime import need
from elpis_tower.components.ersa import State
from ooda_dev import specialized

from .exact import RowExact, self_check

CHUNK = 64
GRAPHS = ('auto', 'traced', 'eager', 'compiled')


def all_finite(x: torch.Tensor) -> torch.Tensor:
    """Per row (leading dimension): every element finite (amax propagates inf and NaN)."""
    return torch.isfinite(x.flatten(1).abs().amax(1))


def compact(x):
    """``x`` if it owns exactly its storage, else a copy (so no drone keeps a larger buffer alive)."""
    if x is None or x.untyped_storage().nbytes() == x.numel() * x.element_size():
        return x
    return x.clone()


def rows_finite(x: torch.Tensor) -> list:
    """``all_finite(x).tolist()``; a single row is one ``isfinite().all()``, the same predicate."""
    if len(x) == 1:
        return [bool(torch.isfinite(x).all())]
    return all_finite(x).tolist()


class Kernels:
    def __init__(self, tower, *, exact: bool = True, graph: str = 'auto'):
        need(graph in GRAPHS, 'unknown kernel graph')
        need(graph != 'compiled' or not exact, 'compiled kernels are not bit-exact: pass exact=False')
        self.tower, self.exact, self.graph = tower, exact, graph
        self._traced = None
        self.compilations = 0
        if exact:
            check = self_check(tower.dtype, str(tower.device))
            need(check['ok'], f'row-exact batching is not exact on this host: {check["failures"]}')

    def mode(self, rows: int):
        return RowExact() if self.exact and rows > 1 else contextlib.nullcontext()

    def traceable(self) -> bool:
        return len(self.tower.core.backbone.blocks) == 1 and not self.tower.memory_partitions_bytes()

    def traced(self, rows: int):
        """``(block(z, cells, tails), decide(h))`` for ``rows`` and the current generation, or None."""
        if self.graph == 'eager' or not self.traceable():
            need(self.graph not in ('traced', 'compiled'),
                 'the graphs cover the canonical single-block byte step')
            return None
        generation = self.tower.authority.generation
        if self._traced is None or self._traced[0] != generation:
            self._traced = (generation, {})
        graphs = self._traced[1]
        kind = 'compiled' if self.graph == 'compiled' else 'single' if rows == 1 else 'batch'
        if kind not in graphs:
            graphs[kind] = self._compile() if kind == 'compiled' else self._trace(1 if rows == 1 else 3)
        return graphs[kind]

    def warm_up(self) -> None:
        """Build the graphs now (first use of compiled kernels takes tens of seconds)."""
        m = self.tower.core.backbone
        for rows in (1, 2):
            traced = self.traced(rows)
            if traced is None:
                return
            block = m.blocks[0]
            with torch.no_grad():
                x = torch.zeros(rows, 1, dtype=torch.long, device=self.tower.device)
                z, _, _ = traced[0](m.embed(x), block.ersa.new_state(rows), block.ersa.new_tail(rows))
                traced[1](z[:, -1])

    def _functions(self):
        block = self.tower.core.backbone.blocks[0]
        graph = specialized.build_block_graph(block.ersa, block, dtype=self.tower.dtype)

        def decide(h):
            return self.tower.core.decision(h, 'one', None)
        return graph, decide

    def _compile(self):
        encode, decide = self._functions()
        self.compilations += 1
        return torch.compile(encode, dynamic=True), torch.compile(decide, dynamic=True)

    def _trace(self, rows: int):
        encode, decide = self._functions()
        m = self.tower.core.backbone
        block = m.blocks[0]
        z = m.embed(torch.zeros(rows, 1, dtype=torch.long, device=self.tower.device))
        cells, tails = block.ersa.new_state(rows), block.ersa.new_tail(rows)
        with torch.no_grad(), self.mode(rows), warnings.catch_warnings():
            warnings.simplefilter('ignore', torch.jit.TracerWarning)
            encode = torch.jit.trace(encode, (z, cells, tails), check_trace=False)
            decide = torch.jit.trace(decide, (z[:, -1],), check_trace=False)
        self.compilations += 1
        return encode, decide

    def state(self, cells, tails, history) -> State:
        """A batched recurrent state over existing tensors (nothing allocated)."""
        state = State.__new__(State)
        state.cells, state.tails = [cells], [tails]
        state.position, state.batch, state.history = 0, len(cells), history
        return state

    def _guard(self):
        self.tower.authority.check()

    # ------------------------------------------------------------- decision surfaces
    @torch.no_grad()
    def decide(self, hs: list, profile: str):
        """Canonical decision for each ``h [1,128]``: ``(logits [N,256], finite per row)``."""
        self._guard()
        n = len(hs)
        h = torch.cat(hs) if n > 1 else hs[0]
        traced = self.traced(n) if profile == 'one' and not self.tower.modulated() else None
        if traced is not None:
            logits = traced[1](h)
        else:
            with self.mode(n):
                logits = self.tower.decision(h, profile, None, allow_plan=n == 1)
        return logits, rows_finite(logits)

    @torch.no_grad()
    def refined(self, hs: list, codes: list):
        self._guard()
        n = len(hs)
        h, code = (torch.cat(hs), torch.cat(codes)) if n > 1 else (hs[0], codes[0])
        with self.mode(n):
            logits = self.tower.refined_logits(h, code)
        return logits, rows_finite(logits)

    @torch.no_grad()
    def finish(self, hs: list, zs: list):
        """Decode of recurrence latents: ``act(finish(h, z))``."""
        self._guard()
        n = len(hs)
        h, z = (torch.cat(hs), torch.cat(zs)) if n > 1 else (hs[0], zs[0])
        with self.mode(n):
            logits = self.tower.act(self.tower.finish(h, z))
        return logits, rows_finite(logits)

    @torch.no_grad()
    def project(self, hs: list) -> torch.Tensor:
        self._guard()
        n = len(hs)
        with self.mode(n):
            return self.tower.harp.project_query(torch.cat(hs) if n > 1 else hs[0])

    # ------------------------------------------------------------- recurrent state
    def condition(self, cells: torch.Tensor, signals: list) -> torch.Tensor:
        """Apply each row's publication (rows with None are left as they are)."""
        rows = [i for i, s in enumerate(signals) if s is not None]
        if not rows:
            return cells
        if len(rows) == len(signals):
            state = self.state(cells, None, None)
            self.tower.condition(state, torch.tensor(signals, dtype=torch.float32, device=cells.device))
            return state.cells[0]
        index = torch.tensor(rows, device=cells.device)
        sub = self.state(cells.index_select(0, index), None, None)
        self.tower.condition(sub, torch.tensor([signals[i] for i in rows], dtype=torch.float32, device=cells.device))
        out = cells.clone()
        out.index_copy_(0, index, sub.cells[0])
        return out

    @torch.no_grad()
    def step(self, cells, tails, history, x: torch.Tensor, signals: list):
        """One ERSA step of a batched state by one chunk ``x [N,T]``, conditioned first.

        Returns ``(h [N,128], cells, tails, history)``."""
        traced = self.traced(len(x)) if x.shape[1] == 1 else None
        if traced is not None:
            tower = self.tower
            with self.mode(len(x)):                     # the order of ``UnifiedTower.encode_bytes``
                cells = self.condition(cells, signals)
                z = tower.core.backbone.embed(x)
                if tower.lexical is not None:
                    if tower.lexical.enabled:
                        z, history = tower.lexical(z, x, history)
                    else:
                        history = tower.lexical.next_history(x, history)
            z, cells, tails = traced[0](z, cells, tails)
            with self.mode(len(x)):
                z = tower.expert('orient', z)
            return z[:, -1], cells, tails, history
        with self.mode(len(x)):
            state = self.state(self.condition(cells, signals), tails, history)
            for at in range(0, x.shape[1], CHUNK):
                h = self.tower.encode_bytes(x[:, at:at + CHUNK], state)[:, -1]
        return h, state.cells[0], state.tails[0], state.history

    @torch.no_grad()
    def advance(self, cells: list, tails: list, histories: list | None, data: list, signals: list):
        """Advance each drone's state by its bytes (``data[i]`` of one common length).

        Returns ``(h, cells, tails, history, finite per row, protected per row)``."""
        self._guard()
        n = len(data)
        if self.exact and n > 1 and len(data[0]) > 1:           # chunks: one drone at a time (see above)
            parts = [self.advance([cells[i]], [tails[i]], None if histories is None else [histories[i]],
                                  [data[i]], [signals[i]]) for i in range(n)]
            h, new_cells, new_tails, history = (None if part[0] is None else torch.cat(part)
                                                for part in zip(*(p[:4] for p in parts)))
            return h, new_cells, new_tails, history, [p[4][0] for p in parts], [p[5][0] for p in parts]
        old = torch.cat(cells) if n > 1 else cells[0]
        tail = torch.cat(tails) if n > 1 else tails[0]
        history = None if histories is None else (torch.cat(histories) if n > 1 else histories[0])
        x = torch.tensor(data, dtype=torch.long, device=old.device).reshape(n, -1)
        h, new_cells, new_tails, history = self.step(old, tail, history, x, signals)
        if n == 1:          # the same predicates with fewer operations
            finite = [bool(torch.isfinite(h).all()) and bool(torch.isfinite(new_cells).all())]
            protected = [torch.equal(new_cells[..., :3], old[..., :3])]
        else:
            finite = (all_finite(h) & all_finite(new_cells)).tolist()
            protected = (new_cells[..., :3] == old[..., :3]).flatten(1).all(1).tolist()
        return h, new_cells, new_tails, history, finite, protected
