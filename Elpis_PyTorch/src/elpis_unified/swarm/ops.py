"""Batched kernels: the canonical operators applied to the states of many drones at once.

Each kernel gathers per-drone tensors, runs the unchanged canonical code (under
``RowExact`` when more than one row), and returns batched results; the callers
split them into per-drone clones so no drone retains another's rows. With
``exact`` (the default) every row equals the drone's own single-row execution
bit for bit; ``exact=False`` runs the plain batched kernels (equal only to
float rounding) and exists for comparison.

For the core configuration (no lexical fusion, no experts) the ERSA step and the
decision run as traced graphs of the qualified exact T=1 specialization
(``ooda_dev.specialized``) and of ``Core.decision``, traced under ``RowExact``;
they are retraced after a weight transition. Other configurations run the
canonical eager code, whose control flow depends on the data.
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
GRAPHS = ('auto', 'traced', 'eager')


def all_finite(x: torch.Tensor) -> torch.Tensor:
    """Per row (leading dimension): every element finite (amax propagates inf and NaN)."""
    return torch.isfinite(x.flatten(1).abs().amax(1))


class Kernels:
    def __init__(self, tower, *, exact: bool = True, graph: str = 'auto'):
        need(graph in GRAPHS, 'unknown kernel graph')
        self.tower, self.exact, self.graph = tower, exact, graph
        self._traced = None
        self.compilations = 0
        if exact:
            check = self_check(tower.dtype)
            need(check['ok'], f'row-exact batching is not exact on this host: {check["failures"]}')

    def mode(self, rows: int):
        return RowExact() if self.exact and rows > 1 else contextlib.nullcontext()

    def traceable(self) -> bool:
        tower = self.tower
        return tower.lexical is None and not tower.modulated() and len(tower.core.backbone.blocks) == 1

    def traced(self):
        """``(encode(x, cells, tails), decide(h))`` for the current weight generation, or None."""
        if self.graph == 'eager' or not self.traceable():
            need(self.graph != 'traced', 'this configuration has data-dependent control flow')
            return None
        generation = self.tower.authority.generation
        if self._traced is None or self._traced[0] != generation:
            m = self.tower.core.backbone
            block = m.blocks[0]
            graph = specialized.build_block_graph(block.ersa, block, dtype=self.tower.dtype)
            x = torch.zeros(3, 1, dtype=torch.long, device=self.tower.device)
            cells = m.blocks[0].ersa.new_state(3)
            tails = m.blocks[0].ersa.new_tail(3)
            mode = RowExact if self.exact else contextlib.nullcontext
            with torch.no_grad(), mode(), warnings.catch_warnings():
                warnings.simplefilter('ignore', torch.jit.TracerWarning)
                encode = torch.jit.trace(lambda x, c, t: graph(m.embed(x), c, t), (x, cells, tails),
                                         check_trace=False)
                decide = torch.jit.trace(lambda h: self.tower.core.decision(h, 'one', None),
                                         (m.embed(x)[:, -1],), check_trace=False)
            self._traced = (generation, encode, decide)
            self.compilations += 1
        return self._traced[1:]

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
        traced = self.traced() if profile == 'one' else None
        if traced is not None:
            logits = traced[1](h)
        else:
            with self.mode(n):
                logits = self.tower.decision(h, profile, None, allow_plan=n == 1)
        return logits, all_finite(logits).tolist()

    @torch.no_grad()
    def refined(self, hs: list, codes: list):
        self._guard()
        n = len(hs)
        h, code = (torch.cat(hs), torch.cat(codes)) if n > 1 else (hs[0], codes[0])
        with self.mode(n):
            logits = self.tower.refined_logits(h, code)
        return logits, all_finite(logits).tolist()

    @torch.no_grad()
    def finish(self, hs: list, zs: list):
        """Decode of recurrence latents: ``act(finish(h, z))``."""
        self._guard()
        n = len(hs)
        h, z = (torch.cat(hs), torch.cat(zs)) if n > 1 else (hs[0], zs[0])
        with self.mode(n):
            logits = self.tower.act(self.tower.finish(h, z))
        return logits, all_finite(logits).tolist()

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
        traced = self.traced() if x.shape[1] == 1 else None
        if traced is not None:
            with self.mode(len(x)):
                cells = self.condition(cells, signals)
            z, cells, tails = traced[0](x, cells, tails)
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
        old = torch.cat(cells) if n > 1 else cells[0]
        tail = torch.cat(tails) if n > 1 else tails[0]
        history = None if histories is None else (torch.cat(histories) if n > 1 else histories[0])
        x = torch.tensor(data, dtype=torch.long, device=old.device).reshape(n, -1)
        h, new_cells, new_tails, history = self.step(old, tail, history, x, signals)
        finite = (all_finite(h) & all_finite(new_cells)).tolist()
        protected = (new_cells[..., :3] == old[..., :3]).flatten(1).all(1).tolist()
        return h, new_cells, new_tails, history, finite, protected
