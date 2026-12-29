"""R19 configuration. ``depth='attn_res'`` is the upstream Block Attention Residual composition over the controller's
own blocks; ``'residual'`` is ordinary pre-norm residual composition."""
from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class R19Config:
    width: int = 64
    blocks: int = 2
    heads: int = 4                   # query heads
    kv_heads: int = 2                # key/value heads (grouped)
    hidden: int = 0                  # SwiGLU width; 0 = 2 * width
    depth: str = 'residual'          # 'residual' or 'attn_res' (upstream depth composition)
    update: str = 'replace'          # recurrent state: 'replace' by the state token or a 'gru' cell (retention)
    latch: bool = True               # retained objective: the first event's state, readable at every later event
    attn_res_blocks: int = 2         # completed-block groups for 'attn_res'
    value_residual: bool = True
    gated: bool = True
    qk_norm: bool = True
    init: str = 'upstream'           # 'upstream' (std 0.02) or 'default' (PyTorch linear init)
    sandwich: bool = True
    byte: int = 16                   # per-owner byte projection
    bank: int = 64                   # per-bank hidden width
    keys: int = 32                   # pointer key width
    max_reads: int = 16
    max_recalls: int = 2
    max_refines: int = 16
    max_revisions: int = 2
    max_events: int = 72
    controller: str = 'attention'    # 'attention' (SI blocks) or 'gru' (parameter-matched recurrent control)
    version: int = 1

    def __post_init__(self):
        if self.controller not in ('attention', 'gru') or self.update not in ('replace', 'gru') or self.depth not in ('residual', 'attn_res') or self.heads % self.kv_heads or self.width % self.heads:
            raise ValueError('invalid R19 configuration')

    @property
    def ffn(self) -> int:
        return self.hidden or 2 * self.width

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(values: dict) -> 'R19Config':
        return R19Config(**values)
