from __future__ import annotations
import torch
from torch import nn
import math
from elpis_tower.interfaces.model_config import ModelConfig, ConfigError
from elpis_tower.components.substrate.norm import RMSNorm
from elpis_tower.components.ngram import PLEConfig, NgramAddresser, table_sizes

class PLE(nn.Module):
    """The table, the gate and the value projection of one fusion point (``PLEConfig.layer``)."""

    def __init__(self, m: ModelConfig, p: PLEConfig, dtype):
        super().__init__()
        self.config = p
        self.addresser = NgramAddresser(p, m.vocab_size)
        self.table = nn.Embedding(self.addresser.total_rows, p.head_dim, sparse=True, dtype=dtype)
        self.key = nn.Linear(p.width, m.d_model, bias=False, dtype=dtype)
        self.value = nn.Linear(p.width, m.d_model, bias=False, dtype=dtype)
        self.query_norm = RMSNorm(m.d_model, m.norm_eps, dtype)
        self.key_norm = RMSNorm(m.d_model, m.norm_eps, dtype)
        self.enabled = True       # CONTROL: False removes the contribution exactly (the same model without PLE)
        self.store = None         # an immutable inference store (ple_store) that replaces the trainable rows
        self.report, self.last_gate = {}, None

    def attach_store(self, store) -> None:
        """Serve rows from an immutable store (inference only). Shape, dtype family and addressing must match."""
        if store is not None:
            if (store.rows, store.dim) != (self.addresser.total_rows, self.config.head_dim):
                raise ValueError("the store's table shape does not match this PLE")
            if store.addressing_digest != self.addresser.digest():
                raise ValueError("the store was built for different addressing")
        self.store = store

    def rows(self, addresses: torch.Tensor) -> torch.Tensor:
        if self.store is None:
            return self.table(addresses)
        if torch.is_grad_enabled() and self.training:
            raise RuntimeError("an immutable PLE store cannot be trained; detach it (attach_store(None)) to train")
        return self.store.read(addresses).to(device=self.value.weight.device, dtype=self.value.weight.dtype)

    def forward(self, x: torch.Tensor, addresses: torch.Tensor) -> torch.Tensor:
        e = self.rows(addresses).flatten(-2)                                       # [B, T, lookups * head_dim]
        score = (self.query_norm(x) * self.key_norm(self.key(e))).sum(-1, keepdim=True) / math.sqrt(x.shape[-1])
        gate = torch.sigmoid(score)
        self.last_gate = gate.detach()                  # this call's gates only (overwritten; for diagnostics)
        with torch.no_grad():
            g = gate.detach().float()
            self.report = {"gate_mean": float(g.mean()), "gate_min": float(g.min()), "gate_max": float(g.max()),
                           "gate_below_0.05": float((g < 0.05).float().mean()),
                           "gate_above_0.95": float((g > 0.95).float().mean()), "positions": g.numel()}
        return gate * self.value(e)

    def lookup_bytes_per_token(self) -> int:
        """Logical bytes of the rows one token reads (the store's precision when a store is attached)."""
        width = self.store.element_size if self.store is not None else self.table.weight.element_size()
        return self.config.lookups * self.config.head_dim * width


def ple_parameters(p: PLEConfig, d_model: int, vocab_size: int) -> dict:
    """Parameter counts: the table (resident; ``lookups`` rows read per token) and the fusion (always active)."""
    rows = sum(table_sizes(p))
    fusion = 2 * p.width * d_model + 2 * d_model
    return {"table": rows * p.head_dim, "table_rows": rows, "fusion": fusion,
            "active_per_token": p.lookups * p.head_dim + fusion, "vocab_size": vocab_size}
