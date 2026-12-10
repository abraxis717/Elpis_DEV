"""Exact native evidence primitives extracted from pinned P4 dependencies.
No EvidenceLM, ErsaLM, or PLE imports. Class bodies retained byte-for-byte.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from elpis_tower.interfaces.model_config import ConfigError
MODES = ("off", "learned", "oracle")
RERANK = ("learned", "coarse", "all")
FINE_KEYS = ("reread", "stored")
FILL = -1.0e4

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

class SwiGLU(nn.Module):
    """``W_out (silu(W_gate x) * W_up x)``: the conventional baseline channel transformation."""

    def __init__(self, dim: int, hidden: int, dtype: torch.dtype):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False, dtype=dtype)
        self.up = nn.Linear(dim, hidden, bias=False, dtype=dtype)
        self.out = nn.Linear(hidden, dim, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.gate(x)) * self.up(x))

class _Channel(nn.Module):
    def __init__(self, m, dtype):
        super().__init__()
        self.ffn = SwiGLU(m.d_model, m.ffn_width, dtype)

    def forward(self, x):
        return self.ffn(x)

@dataclass(frozen=True)
class EvidenceConfig:
    block: int = 32                 # tokens per addressable block
    capacity: int = 1 << 20         # exact ring tokens; live blocks <= capacity // block
    per_block: int = 4              # coarse descriptors per block (a block's coarse match is their max)
    key_dim: int = 64
    key_dtype: str = "auto"         # stored descriptors: "auto" = bfloat16 on CUDA, float32 elsewhere
    coarse_top: int = 64
    evidence: int = 4               # reranked blocks injected into the working context
    fine_top: int = 8               # reranked blocks exposed (ranges, scores, hit/miss)
    overlap: int = 8                # left context the block encoder sees (never injected)
    encoder_dim: int = 64
    encoder_heads: int = 2
    encoder_layers: int = 2
    fine_dim: int = 32
    read_heads: int = 2
    read_head_dim: int = 32
    query_tile: int = 128           # most queries scored together
    tile_elements: int = 1 << 22    # bound of a tile's [batch, queries, blocks, per_block] coarse scratch
    mode: str = "learned"
    rerank: str = "learned"
    supersession: str = "max"       # "max": strongest newer match (bounded); "sum": all newer matches; "off"
    fine_keys: str = "reread"       # R8 execution option: "reread" (R5 reference) or "stored" (index tier)

    def __post_init__(self):
        for name in ("block", "capacity", "per_block", "key_dim", "coarse_top", "evidence", "fine_top", "overlap",
                     "encoder_dim", "encoder_heads", "encoder_layers", "fine_dim", "read_heads", "read_head_dim",
                     "query_tile", "tile_elements"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ConfigError(f"{name} must be a positive integer")
        if self.capacity % self.block:
            raise ConfigError("capacity must be a multiple of block")
        if not self.evidence <= self.fine_top <= self.coarse_top:
            raise ConfigError("evidence <= fine_top <= coarse_top is required")
        if self.encoder_dim % self.encoder_heads or (self.encoder_dim // self.encoder_heads) % 2:
            raise ConfigError("encoder_dim must be an even multiple of encoder_heads")
        if self.key_dtype not in ("auto", "float32", "bfloat16", "float16"):
            raise ConfigError("key_dtype must be auto, float32, bfloat16 or float16")
        if self.mode not in MODES or self.rerank not in RERANK:
            raise ConfigError(f"mode in {MODES}, rerank in {RERANK}")
        if self.supersession not in ("max", "sum", "off"):
            raise ConfigError("supersession must be max, sum or off")
        if self.fine_keys not in FINE_KEYS:
            raise ConfigError(f"fine_keys must be one of {FINE_KEYS}")

    @property
    def slots(self) -> int:
        return self.capacity // self.block

    @property
    def span(self) -> int:
        return self.overlap + self.block

    def replace(self, **changes) -> "EvidenceConfig":
        import dataclasses
        return dataclasses.replace(self, **changes)

class _EncoderLayer(nn.Module):
    def __init__(self, m, width: int, heads: int, dtype):
        super().__init__()
        self.heads = heads
        self.attn_norm = RMSNorm(width, m.norm_eps, dtype)
        self.qkv = nn.Linear(width, 3 * width, bias=False, dtype=dtype)
        self.attn_out = nn.Linear(width, width, bias=False, dtype=dtype)
        self.channel_norm = RMSNorm(width, m.norm_eps, dtype)
        self.channel = _Channel(m, dtype)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        n, span, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).view(n, span, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) * (d // self.heads) ** -0.5
        weights = torch.softmax(scores.masked_fill(~allowed[:, None], float("-inf")), dim=-1)
        x = x + self.attn_out((weights @ v).transpose(1, 2).reshape(n, span, d))
        return x + self.channel(self.channel_norm(x))

class CausalBlockEncoder(nn.Module):
    """Encodes a block from its exact token ids: the core's token embeddings (read, as in R3; projected down by
    a learned ``down`` map when ``encoder_dim < d_model``, R6) plus a learned zero-initialized correction ``delta``
    (so the evidence path can adapt while the core is frozen), a learned position inside the span,
    ``encoder_layers`` CAUSAL attention + channel layers. A token's state depends only on
    the tokens at or before it inside the span, so a partial block's states equal the complete block's states
    on the shared prefix (the local slot and the later index record agree). Output: ``[N, s + 1, width]``, the
    block's tokens preceded by the token before the block."""

    def __init__(self, m, e: EvidenceConfig, dtype):
        super().__init__()
        width = e.encoder_dim
        if width > m.d_model:
            raise ConfigError("encoder_dim cannot exceed d_model (the encoder reads the core's embeddings)")
        self.down = nn.Linear(m.d_model, width, bias=False, dtype=dtype) if width != m.d_model else None
        if width != m.d_model:                     # R6: a narrower encoder, as in R3 (re-encoding cost ~ width^2)
            m = m.replace(d_model=width, n_heads=1, n_kv_heads=None,
                          ffn_hidden=round(8 * width / 3))
        self.block, self.span, self.width = e.block, e.span, width
        self.delta = nn.Embedding(m.vocab_size, width, dtype=dtype)
        # causal n-gram mixing: each token's input also carries its three predecessors (statements are 2-4 tokens)
        self.shift = nn.ModuleList(nn.Linear(width, width, bias=False, dtype=dtype) for _ in range(3))
        self.position = nn.Parameter(torch.zeros(e.span, width, dtype=dtype))
        self.layers = nn.ModuleList(_EncoderLayer(m, width, e.encoder_heads, dtype) for _ in range(e.encoder_layers))
        self.out_norm = RMSNorm(width, m.norm_eps, dtype)
        self.register_buffer("causal", torch.tril(torch.ones(e.span, e.span, dtype=torch.bool)), persistent=False)

    def forward(self, embedded: torch.Tensor, windows: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """``embedded [N, span, d]`` (the core's embeddings of ``windows [N, span]``), ``valid [N, span]`` ->
        ``[N, s + 1, width]`` (invalid positions zero)."""
        if self.down is not None:
            embedded = self.down(embedded)
        x = (embedded + self.delta(windows)) * valid[..., None]
        mixed = x
        for back, linear in enumerate(self.shift, start=1):
            mixed = mixed + linear(F.pad(x[:, :-back], (0, 0, back, 0)))
        x = mixed + self.position
        eye = torch.eye(self.span, dtype=torch.bool, device=windows.device)
        allowed = (self.causal[None] & valid[:, None, :]) | eye[None]       # a token always sees itself
        for layer in self.layers:
            x = layer(x, allowed)
        tail = valid[:, -(self.block + 1):, None]
        return self.out_norm(x[:, -(self.block + 1):]) * tail

class EvidenceHead(nn.Module):
    """Coarse descriptors and query, the fine reranker and the readout of the injected working context."""

    def __init__(self, m, e: EvidenceConfig, dtype):
        super().__init__()
        d, w, f, r = m.d_model, e.encoder_dim, e.fine_dim, e.read_head_dim
        self.e = e
        # coarse
        self.pool = nn.Linear(w, e.per_block, bias=False, dtype=dtype)
        self.descriptor = nn.Linear(w, e.key_dim, bias=False, dtype=dtype)
        self.coarse_q = nn.Linear(d, e.key_dim, bias=False, dtype=dtype)
        self.coarse_scale = nn.Parameter(torch.full((1,), math.log(10.0), dtype=dtype))
        self.coarse_recency = nn.Parameter(torch.full((1,), -4.0, dtype=dtype))
        # fine
        self.fine_q = nn.Linear(d, f, bias=False, dtype=dtype)
        self.fine_k = nn.Linear(w, f, bias=False, dtype=dtype)
        self.fine_prev = nn.Linear(w, f, bias=False, dtype=dtype)
        self.fine_position = nn.Parameter(torch.zeros(e.block, f, dtype=dtype))
        self.fine_scale = nn.Parameter(torch.zeros(1, dtype=dtype))
        self.coarse_weight = nn.Parameter(torch.full((1,), 0.1, dtype=dtype))
        self.sup_threshold = nn.Parameter(torch.zeros(1, dtype=dtype))
        self.sup_sharpness = nn.Parameter(torch.zeros(1, dtype=dtype))
        self.sup_weight = nn.Parameter(torch.zeros(1, dtype=dtype))
        self.local_bias = nn.Parameter(torch.zeros(1, dtype=dtype))
        # readout
        self.heads, self.head_dim = e.read_heads, r
        self.q = nn.Linear(d, e.read_heads * r, bias=False, dtype=dtype)
        self.k = nn.Linear(w, r, bias=False, dtype=dtype)
        self.k_prev = nn.Linear(w, r, bias=False, dtype=dtype)
        self.v = nn.Linear(w, r, bias=False, dtype=dtype)
        self.key_position = nn.Parameter(torch.zeros(e.block, r, dtype=dtype))
        self.key_rank = nn.Parameter(torch.zeros(e.evidence + 1, r, dtype=dtype))     # newest 0 (the local block)
        self.select_scale = nn.Parameter(torch.ones(1, dtype=dtype))
        self.null = nn.Parameter(torch.zeros(e.read_heads, dtype=dtype))
        self.out = nn.Linear(e.read_heads * r, d, bias=False, dtype=dtype)

    # coarse ---------------------------------------------------------------------------------------------------
    def describe(self, states: torch.Tensor) -> torch.Tensor:
        """``[..., s + 1, w]`` encoded block -> ``[..., per_block, key_dim]`` unit descriptors."""
        states = states[..., 1:, :]
        weights = torch.softmax(self.pool(states), dim=-2)
        return F.normalize(self.descriptor(weights.transpose(-1, -2) @ states), dim=-1)

    def coarse_query(self, uq: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.coarse_q(uq), dim=-1)

    @staticmethod
    def match(cq: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """``cq [B, Q, D]``, ``keys [B, N, P, D]`` -> ``[B, Q, N]`` (max over a block's descriptors)."""
        if keys.shape[1] == 0:
            return cq.new_zeros(cq.shape[0], cq.shape[1], 0)
        return torch.einsum("bqd,bnpd->bqnp", cq, keys.to(cq.dtype)).amax(-1)

    def coarse_score(self, match: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
        slope = F.softplus(self.coarse_recency)
        return match * self.coarse_scale.exp() - slope * torch.log1p(distance.clamp(min=0).to(match.dtype))

    # fine and readout keys (once per encoded block) ----------------------------------------------------------
    def fine_keys(self, states: torch.Tensor) -> torch.Tensor:
        return self.fine_k(states[..., 1:, :]) + self.fine_prev(states[..., :-1, :]) + self.fine_position

    def read_keys(self, states: torch.Tensor):
        return (self.k(states[..., 1:, :]) + self.k_prev(states[..., :-1, :]) + self.key_position,
                self.v(states[..., 1:, :]))

    def read(self, uq, rk_all, rv_all, rows, tok_valid, block_valid, prior, rank):
        """Readout over the working context. ``rows [B, Q, M]`` index the encoded blocks ``rk_all/rv_all
        [B, U, s, r]``; ``tok_valid [B, Q, M, s]``; ``block_valid``, ``prior`` (block scores) and ``rank``
        (newest 0) ``[B, Q, M]``. Returns ``([B, Q, d], weights [B, Q, heads, M * s + 1])`` (last: null)."""
        heads, r = self.heads, self.head_dim
        batch, count, _ = uq.shape
        m, s = rows.shape[-1], rk_all.shape[2]
        q = self.q(uq).view(batch, count, heads, r)
        logits = torch.gather(torch.einsum("bqhr,busr->bqhus", q, rk_all), 3,
                              rows[:, :, None, :, None].expand(batch, count, heads, m, s))
        by_rank = torch.einsum("bqhr,kr->bqhk", q, self.key_rank)                      # small; gathered by rank
        by_rank = torch.gather(by_rank, 3, rank.clamp(max=self.key_rank.shape[0] - 1)[:, :, None, :]
                               .expand(batch, count, heads, m))
        logits = (logits + by_rank[..., None]) * r ** -0.5
        prior = torch.log_softmax(prior.masked_fill(~block_valid, FILL), dim=-1)
        prior = torch.where(block_valid, prior, torch.zeros_like(prior))
        logits = logits + self.select_scale * prior[:, :, None, :, None]
        allowed = (tok_valid & block_valid[..., None])[:, :, None]
        logits = logits.masked_fill(~allowed, float("-inf")).reshape(batch, count, heads, m * s)
        null = self.null.view(1, 1, heads, 1).expand(batch, count, heads, 1).to(logits.dtype)
        weights = torch.softmax(torch.cat((logits, null), dim=-1), dim=-1)
        taken = weights[..., :-1].view(batch, count, heads, m, s)
        # scatter the attention onto the encoded blocks (a gather in backward), then one product with the values
        spread = taken.new_zeros(batch, count, heads, rk_all.shape[1], s).scatter_add(
            3, rows[:, :, None, :, None].expand(batch, count, heads, m, s), taken)
        mixed = torch.einsum("bqhus,busr->bqhr", spread, rv_all)
        return self.out(mixed.reshape(batch, count, heads * r)), weights
