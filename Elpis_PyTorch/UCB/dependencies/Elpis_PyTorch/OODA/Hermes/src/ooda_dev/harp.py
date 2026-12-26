"""HARP Observe module — the learned page encoder, query projection and evidence projection.

Vendored from the authenticated W5A / W5C lineage (recovered
ELPIS_OODA_W5C3B7_GRAPH_GUARD_COST/observe.py + attention.py; attention.py
itself extracted from authenticated HARP M0 model.py). Architecture invariants
from the W5C1 handover section 2:

* 32-byte pages; 32-dimensional learned page representations.
* Page encoding: byte embeddings + ordered byte positions (8 slots), grouped
  4x8 pooling, additive positional vector, 4-head attention, RMS norm,
  feed-forward (32->64->32, bias-free, SiLU), masked mean pooling.
* Evidence: code_proj(encode_page(...)).tanh() — 128-dimensional; introduces
  NO new learned parameter (byte table is derived from learned tensors).
* Keys use the first 24 bytes (prefix-aligned mask); values use all 32.
* Hierarchy forward: four groups of four candidate pages; group scores from
  normalized group-mean keys, leaf scores from per-page keys; product of
  softmaxes mixes evidence. Bounded candidate geometry (16 pages) enforced.

The module is jointly trainable: gradients flow through embed, page_att,
query_proj and code_proj (W5C1 gradient groups harp.embed / harp.page_att /
harp.query_proj / harp.code_proj).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


class Attention(nn.Module):
    """Exact Attention operator extracted from authenticated HARP M0 model.py."""

    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError('head geometry')
        self.heads = heads
        self.width = width
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, q, kv, bias=None):
        def split(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, self.width // self.heads).transpose(1, 2)

        y = F.scaled_dot_product_attention(split(self.q(q)), split(self.k(kv)), split(self.v(kv)),
                                           attn_mask=bias, dropout_p=0.)
        return self.o(y.transpose(1, 2).reshape(q.shape[0], q.shape[1], self.width))


class Observe(nn.Module):
    """The HARP (OBSERVE) module: learned page encoder + evidence + query projection."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, 32)
        self.pos = nn.Parameter(torch.zeros(4, 32))
        self.byte_pos = nn.Parameter(torch.ones(8, 32))
        self.page_att = Attention(32, 4)
        self.page_norm = nn.RMSNorm(32)
        self.page_ff = nn.Sequential(nn.Linear(32, 64, bias=False), nn.SiLU(), nn.Linear(64, 32, bias=False))
        self.query_proj = nn.Linear(128, 32, bias=False)
        self.code_proj = nn.Linear(32, 128, bias=False)

    def encode_page(self, ids, mask):
        x = self.embed(ids.long()).reshape(-1, 4, 8, 32)
        m = mask.reshape(-1, 4, 8)
        t = (x * self.byte_pos * m[..., None]).sum(2) / m.sum(2, keepdim=True).clamp_min(1)
        mask = m.any(2)
        z = t + self.pos
        u = self.page_norm(z)
        z = z + self.page_att(u, u, mask[:, None, None, :])
        z = z + self.page_ff(self.page_norm(z))
        return (z * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)

    def encode_evidence(self, ids):
        n = ids.shape[1]
        m = (torch.arange(32, device=ids.device)[None, :] < n).expand(len(ids), -1)
        return self.code_proj(self.encode_page(F.pad(ids, (0, 32 - n)), m)).tanh()

    def project_query(self, z):
        return F.normalize(self.query_proj(z), dim=-1, eps=1e-8)

    def forward(self, h, pages):
        """Four groups of four admitted pages; prefix-aligned keys, full values."""
        need(len(pages) == 16, 'bounded candidate geometry')
        mask = (torch.arange(32, device=pages.device)[None, :] < 24).expand_as(pages)
        k = F.normalize(self.encode_page(pages, mask), dim=-1).reshape(4, 4, 32)
        v = self.encode_evidence(pages).reshape(4, 4, 128)
        q = self.project_query(h)
        groups = F.normalize(k.mean(1), dim=-1)
        gs = q @ groups.T
        ls = torch.einsum('bd,gld->bgl', q, k)
        weights = gs.softmax(-1)[..., None] * ls.softmax(-1)
        self.last_choice = weights.detach().flatten(1).argmax(-1)
        self.last_group = gs.detach().argmax(-1)
        self.last_leaf = ls.detach().argmax(-1)
        return torch.einsum('bgl,gld->bd', weights, v), gs, ls


# Excluded HARP tensors when migrating an OrderHARP/prefix8 state dict
# (W5C1 handover section 2: codebook, router, task_delta are excluded).
MIGRATION_EXCLUDED = {'codebook', 'router', 'task_delta.0.weight', 'task_delta.0.bias',
                      'task_delta.1.weight', 'task_delta.1.bias', 'task_delta.3.weight'}