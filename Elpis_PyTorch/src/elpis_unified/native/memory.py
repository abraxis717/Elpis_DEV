"""The explicit ERSA bank: the frozen delta recurrence over a private state, with alternative addressing.

The bank is separate from the byte recurrence, so the direct path's orientation state is untouched. Values are
``gain`` times frozen byte embeddings (one chunk per head), written by the conserved ``delta_step`` and read by
``read_cells``; a write replaces what its key holds. Addressing variants choose only the key.

``modulo``   column = 2 + byte % 16 (the R14 reference; bytes 16 apart share a cell)
``slots``    a directory of 16 identity tags with least-recently-written replacement (exact up to capacity)

Constants use columns 0 and 1. The directory is private metadata: 16 tags and 16 ages per drone.
"""
from __future__ import annotations

import torch
from elpis_tower.components.ersa.kernel import delta_step, read_cells

HEADS, VALUE, CONSTANTS, ADDRESSES = 4, 32, 2, 16
WIDTH = CONSTANTS + ADDRESSES
GAIN = 32.0


def one_hot(column: torch.Tensor) -> torch.Tensor:
    """``[B]`` columns (-1: none) -> ``[B, WIDTH]`` keys."""
    return torch.nn.functional.one_hot(column.clamp_min(0), WIDTH).float() * (column >= 0)[:, None]


class Bank:
    def __init__(self, batch: int, addressing: str = 'slots'):
        if addressing not in ('modulo', 'slots'):
            raise ValueError('unknown addressing')
        self.addressing = addressing
        self.state = torch.zeros(batch, HEADS, VALUE, WIDTH)
        self.tags = torch.full((batch, ADDRESSES), -1, dtype=torch.long)
        self.age = torch.zeros(batch, ADDRESSES, dtype=torch.long)
        self.clock = 0

    def column(self, ids: torch.Tensor, const: torch.Tensor, allocate: torch.Tensor) -> torch.Tensor:
        """The column of identity ``ids`` (or constant ``const >= 0``); ``allocate`` rows claim one if absent."""
        fixed = const >= 0
        if self.addressing == 'modulo':
            out = torch.where(ids >= 0, CONSTANTS + ids.remainder(ADDRESSES), -1)
        else:
            match = self.tags == ids[:, None]
            found = match.any(-1) & (ids >= 0)
            slot = match.float().argmax(-1)
            new = allocate & ~found & ~fixed & (ids >= 0)
            if new.any():
                free = self.tags < 0
                choice = torch.where(free.any(-1), free.float().argmax(-1), self.age.argmin(-1))
                rows = new.nonzero()[:, 0]
                self.tags[rows, choice[rows]] = ids[rows]
                slot = torch.where(new, choice, slot)
                found = found | new
            out = torch.where(found, CONSTANTS + slot, -1)
        return torch.where(fixed, const, out)

    def step(self, write_id, write_const, write, erase, value, read_id, read_const) -> torch.Tensor:
        """One position: erase/write (a write replaces), then read. All ``[B]``; ``value [B, 128]`` byte
        embeddings. Returns the read ``[B, 128]`` divided by the gain."""
        self.clock += 1
        key_column = self.column(write_id, write_const, write)
        active = key_column >= 0
        write = write & active
        erase = (erase & active) | write
        if write.any() or erase.any():
            key = one_hot(key_column)[:, None, :].expand(-1, HEADS, -1)
            chunks = (GAIN * value).reshape(-1, HEADS, VALUE)
            self.state = delta_step(self.state, key, chunks, retain=torch.ones(len(write), HEADS),
                                    erase=erase[:, None].float().expand(-1, HEADS),
                                    write=write[:, None].float().expand(-1, HEADS))
            if self.addressing == 'slots':
                rows = (write & (write_const < 0)).nonzero()[:, 0]
                self.age[rows, key_column[rows] - CONSTANTS] = self.clock
        read_column = self.column(read_id, read_const, torch.zeros_like(write))
        query = one_hot(read_column)[:, None, :].expand(-1, HEADS, -1)
        return read_cells(self.state, query).reshape(len(write), -1) / GAIN

    @staticmethod
    def metadata_bytes(addressing: str) -> int:
        return 0 if addressing == 'modulo' else ADDRESSES * 2 * 8


def recalled_byte(read: torch.Tensor, embedding: torch.Tensor) -> tuple:
    """``(byte, present)``: the byte whose embedding the read points at; absent for a zero read."""
    present = read.abs().sum(-1) > 1e-6
    similarity = torch.nn.functional.normalize(read, dim=-1) @ torch.nn.functional.normalize(embedding, dim=-1).T
    return torch.where(present, similarity.argmax(-1), 0), present
