"""Serving: one byte at a time, one transaction per byte, autonomous only. The session holds resident HARP tables,
the frozen incremental orientation, the ERSA bank and the commitment register; nothing else persists between bytes.
"""
from __future__ import annotations

import torch

from ..native import harp, memory as ersa
from . import executor
from .native_env import Env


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
        self.history = [0, 0, 0]
        self.bank = ersa.Bank(1)
        self.commit = torch.zeros(1, dtype=torch.long)
        self.position = 0

    def step(self, byte: int, *, ablate: frozenset = frozenset(), trace: list | None = None) -> tuple:
        """The committed answer for ``byte`` (-1: unresolved) and the transaction's environment."""
        x = torch.tensor([[byte]])
        tables = self.tables
        if self.tables2 is not None and self.position >= self.switch:
            tables = self.tables2
        window = torch.tensor([[*self.history, byte]])
        with torch.no_grad():
            h = self.tower.orient(x, self.state)
            env = Env(self.tower, x, tables.pages, tables=tables, h=h, window=window, memory=self.bank,
                      commit=self.commit, ablate=ablate)
            executor.run(self.tower.relational.r19.controller, env, trace=trace)
        self.commit = env.commit_after
        self.history = [*self.history[1:], byte]
        self.position += 1
        return int(env.answer[0]), env
