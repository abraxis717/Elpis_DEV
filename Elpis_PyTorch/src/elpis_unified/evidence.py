"""APRA evidence recurrence over exact resident bytes.

Owns the established Tower ``Interpretation`` (HQR hops, evidence encoder, proof
kernel) and ``Addressing`` (learned page proposal bank), and reuses the OODA
byte table instead of a second embedding: the Tower evidence path needs token
ids 256..258, so only those three rows are new parameters. Lexical proposals
come from the Tower trigram ``Index``. Byte archives are host-side by contract.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from elpis_tower.components.addressing import AddressProvider, Addressing
from elpis_tower.components.apra import Interpretation
from elpis_tower.components.harp import Index
from elpis_tower.config import AddressGeometry, CONTEXT_CAPACITIES

from .config import DIM, EvidenceRefinerConfig

PAGE = 32
EVIDENCE_VOCAB = 259


class ByteView:
    """259-row token lookup: the shared 256-byte table plus 3 owned special rows."""

    def __init__(self, byte_weight: torch.Tensor, special: torch.Tensor):
        self.byte_weight, self.special = byte_weight, special

    @property
    def weight(self) -> torch.Tensor:
        return torch.cat((self.byte_weight, self.special), 0)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        return F.embedding(tokens, self.weight)


class _AddressModel:
    """The attribute contract AddressProvider expects."""

    def __init__(self, addressing, embed):
        self.addressing, self.embed = addressing, embed


class EvidenceRefiner(nn.Module):
    def __init__(self, config: EvidenceRefinerConfig):
        super().__init__()
        self.hops = config.hops
        self.interpretation = Interpretation(DIM, EVIDENCE_VOCAB)
        self.addressing = Addressing(DIM, AddressGeometry(anchors=config.anchors, token_width=config.token_width,
                                                          key_width=config.key_width,
                                                          page_hidden=config.page_hidden,
                                                          query_hidden=config.query_hidden))
        self.special = nn.Parameter(torch.zeros(EVIDENCE_VOCAB - 256, DIM))

    @torch.no_grad()
    def reset_from_seed(self, seed: int) -> None:
        self.interpretation.reset_from_seed(seed)
        self.addressing.reset_from_seed(seed + 1)
        self.special.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(seed + 2))

    @staticmethod
    def index(archive: torch.Tensor) -> Index:
        return Index(archive, CONTEXT_CAPACITIES[0])

    def refine(self, h, byte_weight, archive, query, *, position=None, hops=None, index=None, control=None,
               stop_policy=None):
        """Refine one stream's latent ``h [1,128]`` by bounded evidence hops.

        ``archive`` is int64 ``[1, N]`` on the CPU with N a positive multiple of 32;
        ``query`` int64 ``[1, Q]`` bytes used by the first hop. Differentiable
        exactly when gradients are enabled (soft hops), hard selection otherwise.
        """
        if h.shape != (1, DIM):
            raise ValueError('evidence refinement takes one latent [1, 128]')
        if archive.device.type != 'cpu' or archive.dtype != torch.long or archive.ndim != 2 or archive.shape[0] != 1 \
                or not archive.shape[1] or archive.shape[1] % PAGE:
            raise ValueError('archive must be CPU int64 [1, N] with N a positive multiple of 32')
        if query.ndim != 2 or query.shape[0] != 1 or not 1 <= query.shape[1] <= 256 or query.dtype != torch.long:
            raise ValueError('query must be int64 [1, 1..256]')
        view = ByteView(byte_weight, self.special)
        lex = index if index is not None else self.index(archive)

        tail = torch.empty((1, 0), dtype=torch.long)

        def lexical(q, visited):
            ids, _ = lex.select(q, tail)
            if visited:
                ids = ids[~torch.isin(ids, torch.tensor(list(visited), dtype=torch.long))]
            return ids

        provider = AddressProvider(_AddressModel(self.addressing, view), archive, lambda: query.cpu(),
                                   lambda lo, n: archive[:, lo:lo + n], lexical)
        end = archive.shape[1] if position is None else position
        z, trace = self.interpretation(h[:, None, :], view, provider, end, hops=hops or self.hops,
                                       soft=torch.is_grad_enabled(), control=control, stop_policy=stop_policy)
        return z[:, 0], trace
