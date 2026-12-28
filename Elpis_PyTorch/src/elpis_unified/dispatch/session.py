"""Serving: one byte at a time, one transaction per byte, autonomous only. The session holds resident HARP tables,
the frozen incremental orientation, the ERSA bank, the commitment register and the selected R13 direct path's own
session; no controller state persists between bytes. Like every Elpis session it requires a frozen eval tower
(``tower.requires_grad_(False)``), with its authority captured after loading weights.
"""
from __future__ import annotations

import torch

from ..native import harp, memory as ersa
from ..relational.session import RelationalSession
from . import executor
from .native_env import Env


class DirectPath:
    """The selected R13 direct path, one byte at a time (its own frozen session over the same initial pages; it
    does not apply context edits). The tower holds one resident context, so ``close`` it before another admits."""

    def __init__(self, tower, pages: torch.Tensor):
        self.session, self.pages, self.ticket = RelationalSession(tower), pages, None

    def step(self, byte: int) -> int:
        with torch.no_grad():
            if self.ticket is None:
                self.session.admit_initial(self.pages, torch.tensor([byte]))
            else:
                self.session.commit(self.ticket, torch.tensor([[byte]]))
            self.ticket, logits, _ = self.session.prepare_relational()
        return int(logits[0].argmax())

    def close(self) -> None:
        if self.ticket is not None:
            self.session.discard(self.ticket)
            self.session.retire()
            self.ticket = None


class Session:
    def __init__(self, tower, pages: torch.Tensor, *, pages2: torch.Tensor | None = None, switch: int = -1,
                 signal: torch.Tensor | None = None):
        """``pages [P, 32]``; from position ``switch`` (if >= 0) the session reads ``pages2``."""
        self.tower = tower
        with torch.no_grad():
            self.tables = harp.tables_of(tower, pages[None], None, None, 1)
            self.tables2 = None if pages2 is None or switch < 0 else harp.tables_of(tower, pages2[None], None, None, 1)
            self.state = tower.new_state(1)
            if signal is not None:
                tower.condition(self.state, signal.reshape(1, -1) if signal.dim() == 1 else signal)
        self.switch = switch
        self.pages, self.direct = pages, None
        self.history = [0, 0, 0]
        self.bank = ersa.Bank(1)
        self.commit = torch.zeros(1, dtype=torch.long)
        self.position = 0

    def step(self, byte: int, *, direct: int | None = None, ablate: frozenset = frozenset(),
             trace: list | None = None) -> tuple:
        """The committed answer for ``byte`` (-1: unresolved) and the transaction's environment. ``direct`` supplies
        the direct path's byte; without it the session runs its own direct path."""
        if direct is None and 'direct' not in ablate:
            if self.direct is None:
                self.direct = DirectPath(self.tower, self.pages)
            direct = self.direct.step(byte)
        x = torch.tensor([[byte]])
        tables = self.tables
        if self.tables2 is not None and self.position >= self.switch:
            tables = self.tables2
        window = torch.tensor([[*self.history, byte]])
        with torch.no_grad():
            h = self.tower.orient(x, self.state)
            env = Env(self.tower, x, tables.pages, tables=tables, h=h, window=window, memory=self.bank,
                      commit=self.commit, ablate=ablate,
                      direct=None if direct is None else torch.tensor([direct]))
            executor.run(self.tower.relational.r19.controller, env, trace=trace)
        self.commit = env.commit_after
        self.history = [*self.history[1:], byte]
        self.position += 1
        return int(env.answer[0]), env

    def close(self) -> None:
        """Retire the direct path's resident context."""
        if self.direct is not None:
            self.direct.close()
