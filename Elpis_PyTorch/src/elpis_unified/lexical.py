"""n-gram / PLE lexical fusion, placed where the PLE design puts it: on the
block input, before the ERSA mixer. The only state is the last
``max_order - 1`` byte ids per stream, owned by the recurrent state.

The row table uses sparse gradients (Tower PLE design), so it belongs to a
sparse optimizer group; see ``UnifiedTower.optimizer_groups``.
"""
from __future__ import annotations

import torch
from torch import nn

from elpis_tower.components.ngram import PLEConfig
from elpis_tower.components.ple import PLE
from elpis_tower.interfaces.model_config import ModelConfig

from .config import DIM, VOCAB, LexicalConfig


class LexicalFusion(nn.Module):
    def __init__(self, config: LexicalConfig):
        super().__init__()
        model = ModelConfig(vocab_size=VOCAB, d_model=DIM, n_layers=1, n_heads=1, max_seq_len=64)
        ple = PLEConfig(orders=config.orders, heads=config.heads, rows=config.rows, head_dim=config.head_dim,
                        layer=0, seed=config.seed, boundary=config.boundary)
        self.ple = PLE(model, ple, torch.float32)
        self.enabled = True

    @torch.no_grad()
    def reset_from_seed(self, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        for name, p in self.named_parameters():
            if name.endswith('norm.weight'):
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.02, generator=generator)

    def new_history(self, batch: int, device=None) -> torch.Tensor:
        return self.ple.addresser.new_history(batch, device)

    def next_history(self, x: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        return self.ple.addresser.next_history(x, history)

    def forward(self, z: torch.Tensor, x: torch.Tensor, history: torch.Tensor):
        addresses = self.ple.addresser.addresses(x, history)
        return z + self.ple(z, addresses), self.next_history(x, history)
