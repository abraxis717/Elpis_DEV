"""The native HARP route: a query assembled from selected operand bytes, encoded by HARP's own page-key encoder,
ranked by the frozen carrier rule (first maximum over the cue's candidates).

A query for exact key bytes scores cosine one against that key's page, so identity is preserved through the
route. Ranking, cue admission and the candidate set are the resident read's own.
"""
from __future__ import annotations

import dataclasses

import torch

from ..relational import faculties as ops

CUE_BYTES, KEY_END, PAGE = 8, 24, 32


@dataclasses.dataclass
class Tables:
    keys: torch.Tensor                   # [U, P, 32] normalized page keys
    mask: torch.Tensor                   # [U, P] pages of the configured cue
    pages: torch.Tensor                  # [U, P, 32] bytes
    index: torch.Tensor                  # [B, T] table of each position (a context edit opens a second table)


def tables_of(tower, pages: torch.Tensor, pages2: torch.Tensor | None = None,
              switch: torch.Tensor | None = None, length: int = 1) -> Tables:
    """Resident tables of ``pages [B, P, 32]``; a row with ``switch >= 0`` reads ``pages2`` from that position."""
    B = len(pages)
    index = torch.arange(B)[:, None].expand(B, length).clone()
    if switch is not None and bool((switch >= 0).any()):
        pages = torch.cat((pages, pages2))
        later = (torch.arange(length)[None, :] >= switch[:, None]) & (switch[:, None] >= 0)
        index = index + B * later.long()
    with torch.no_grad():
        keys = ops.page_keys(tower, pages)
        mask = ops.cue_mask(pages, tower.relational.config.namespace.encode())
    return Tables(keys, mask, pages.long(), index)


def query_keys(tower, namespace: bytes, key: torch.Tensor) -> torch.Tensor:
    """``[N, 16]`` key bytes -> the normalized query ``[N, 32]``: the key of the page that would hold them."""
    cue = torch.tensor(list(namespace), dtype=torch.long).expand(len(key), CUE_BYTES)
    page = torch.cat((cue, key.long(), torch.zeros(len(key), PAGE - KEY_END, dtype=torch.long)), 1)
    with torch.no_grad():
        return ops.page_keys(tower, page)


def rank(tables: Tables, q: torch.Tensor, table: torch.Tensor, key: torch.Tensor | None = None) -> tuple:
    """``(page, top score, margin, found)`` per row; ``found`` is false without a candidate.

    The frozen page encoder weighs every byte position alike within an 8-byte group, so keys that permute a
    group's bytes (``AB`` and ``BA``) score exactly alike. Given the requested ``key`` bytes, a tie at the top is
    broken toward the candidate whose key equals them; the candidate set and the ranking are unchanged."""
    s = torch.einsum('nd,npd->np', q, tables.keys[table]).masked_fill(~tables.mask[table], float('-inf'))
    top2 = s.topk(2, -1).values
    found = torch.isfinite(top2[:, 0])
    top = torch.where(found, top2[:, 0], torch.zeros_like(top2[:, 0]))
    second = torch.where(torch.isfinite(top2[:, 1]), top2[:, 1], torch.zeros_like(top))
    page = s.argmax(-1)
    if key is not None:
        tied = s >= top[:, None] - 1e-6
        exact = tied & (tables.pages[table][:, :, 8:24] == key[:, None]).all(-1)
        page = torch.where(exact.any(-1), exact.float().argmax(-1), page)
    return torch.where(found, page, 0), top, top - second, found


def records(tables: Tables, table: torch.Tensor, page: torch.Tensor, found: torch.Tensor) -> torch.Tensor:
    """The selected page bytes ``[N, 32]`` (zeros without a candidate)."""
    return tables.pages[table, page] * found[:, None]
