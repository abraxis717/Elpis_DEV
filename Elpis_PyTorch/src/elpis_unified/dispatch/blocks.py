"""The controller's transformer blocks, following Superintelligence-1 ``model.py`` at commit 078be52 (Apache-2.0,
https://github.com/CyberTofue/Superintelligence-1): RMSNorm, grouped key/value attention with QK normalization and a
per-head sigmoid gate, a value residual to the first block, SwiGLU, sandwich normalization and Block Attention
Residuals over completed blocks. Reimplemented here; no upstream file is copied.

Elpis adaptations, the only differences (``tools/r19_upstream.py`` checks the rest against upstream):

* tokens are a typed set of publications, not a sequence: no rotary positions and no causal mask; every valid token
  attends to every valid token (role embeddings are added by the controller);
* a Block Attention Residual with a single source returns it unchanged, without upstream's zero-weighted parameter
  term, so an unused parameter keeps ``grad is None``.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import R19Config


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = x.float()
        return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: R19Config, layer: int):
        super().__init__()
        w, h, k = cfg.width, cfg.heads, cfg.kv_heads
        self.heads, self.kv_heads, self.dim = h, k, w // h
        self.layer, self.use_value_residual = layer, cfg.value_residual and layer > 0
        self.q_proj = nn.Linear(w, h * self.dim, bias=False)
        self.k_proj = nn.Linear(w, k * self.dim, bias=False)
        self.v_proj = nn.Linear(w, k * self.dim, bias=False)
        self.o_proj = nn.Linear(h * self.dim, w, bias=False)
        self.g_proj = nn.Linear(w, h, bias=False) if cfg.gated else None
        self.q_norm = RMSNorm(self.dim) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.dim) if cfg.qk_norm else nn.Identity()
        if self.use_value_residual:
            self.v_lambda = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x: torch.Tensor, valid: torch.Tensor, v0: torch.Tensor | None) -> tuple:
        n, K, _ = x.shape
        q = self.q_proj(x).view(n, K, self.heads, self.dim).transpose(1, 2)
        k = self.k_proj(x).view(n, K, self.kv_heads, self.dim).transpose(1, 2)
        v = self.v_proj(x).view(n, K, self.kv_heads, self.dim).transpose(1, 2)
        if self.layer == 0:
            v0 = v
        elif self.use_value_residual and v0 is not None:
            lam = torch.sigmoid(self.v_lambda).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        q, k = self.q_norm(q), self.k_norm(k)
        repeat = self.heads // self.kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        vv = v.repeat_interleave(repeat, dim=1)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(self.dim)
        scores = scores.masked_fill(~valid[:, None, None, :], float('-inf'))
        y = torch.matmul(torch.softmax(scores, -1), vv.float()).to(x.dtype)
        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x).transpose(1, 2).unsqueeze(-1))
            y = y * gate
        y = y.transpose(1, 2).reshape(n, K, -1)
        return self.o_proj(y), v0


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, hidden, bias=False)
        self.up_proj = nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BlockAttnRes(nn.Module):
    """A learned softmax over completed blocks (and the partial sum), keys RMS-normalized."""

    def __init__(self, width: int):
        super().__init__()
        self.key_norm = RMSNorm(width)
        self.query = nn.Parameter(torch.zeros(width))

    def forward(self, blocks: list, partial: torch.Tensor | None) -> torch.Tensor:
        sources = blocks if partial is None else blocks + [partial]
        if len(sources) == 1:
            return sources[0]
        V = torch.stack(sources, dim=0)
        K = self.key_norm(V)
        logits = torch.einsum('d,mbtd->mbt', self.query.float(), K.float())
        return torch.einsum('mbt,mbtd->btd', logits.softmax(dim=0), V.float()).to(V.dtype)


class Block(nn.Module):
    def __init__(self, cfg: R19Config, layer: int):
        super().__init__()
        w = cfg.width
        self.attn_norm = RMSNorm(w)
        self.attn = Attention(cfg, layer)
        self.post_attn_norm = RMSNorm(w) if cfg.sandwich else nn.Identity()
        self.mlp_norm = RMSNorm(w)
        self.mlp = MLP(w, cfg.ffn)
        self.post_mlp_norm = RMSNorm(w) if cfg.sandwich else nn.Identity()
        if cfg.depth == 'attn_res':
            self.attn_res_a = BlockAttnRes(w)
            self.attn_res_m = BlockAttnRes(w)

    def forward(self, x, valid, v0, blocks: list | None = None):
        if blocks is not None:
            attn_in = self.attn_res_a(blocks, x)
            out, v0 = self.attn(self.attn_norm(attn_in), valid, v0)
            delta = self.post_attn_norm(out)
            partial = delta if x is None else x + delta
            mlp_in = self.attn_res_m(blocks, partial)
            return partial + self.post_mlp_norm(self.mlp(self.mlp_norm(mlp_in))), v0
        out, v0 = self.attn(self.attn_norm(x), valid, v0)
        x = x + self.post_attn_norm(out)
        return x + self.post_mlp_norm(self.mlp(self.mlp_norm(x))), v0


class Stack(nn.Module):
    """The controller's blocks and final norm; depth composition is ordinary residual or upstream AttnRes."""

    def __init__(self, cfg: R19Config):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([Block(cfg, i) for i in range(cfg.blocks)])
        self.final_attn_res = BlockAttnRes(cfg.width) if cfg.depth == 'attn_res' else None
        self.norm = RMSNorm(cfg.width)
        if cfg.init != 'upstream':
            return
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        for name, param in self.named_parameters():
            if name.endswith(('o_proj.weight', 'down_proj.weight')):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.blocks))

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        v0 = None
        if self.cfg.depth == 'attn_res':
            size = max(1, math.ceil(len(self.layers) / self.cfg.attn_res_blocks))
            blocks, partial = [x], None
            for i, layer in enumerate(self.layers):
                partial, v0 = layer(partial, valid, v0, blocks)
                if (i + 1) % size == 0 and (i + 1) < len(self.layers):
                    blocks.append(partial)
                    partial = None
            x = self.final_attn_res(blocks, partial)
        else:
            for layer in self.layers:
                x, v0 = layer(x, valid, v0)
        return self.norm(x)
