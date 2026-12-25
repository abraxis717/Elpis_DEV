"""Tower configuration. Every optional component is explicit and serializable."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .relational.config import RelationalConfig

# Geometry of the qualified OODA core (elpis_ooda.runtime); not configurable here.
DIM = 128
HEADS = 4
KEY_DIM = 32
VALUE_DIM = 32
RESERVED_COLUMNS = 3
VOCAB = 256


@dataclass(frozen=True)
class EvidenceRefinerConfig:
    """APRA evidence recurrence (Interpretation) with its address proposal bank (Addressing)."""
    anchors: int = 4
    token_width: int = 128
    key_width: int = 64
    page_hidden: int = 384
    query_hidden: int = 896
    hops: int = 4


@dataclass(frozen=True)
class LexicalConfig:
    """n-gram addressed PLE rows fused into the ERSA block input."""
    orders: tuple = (2, 3)
    heads: int = 4
    rows: int = 4096
    head_dim: int = 16
    seed: int = 0
    boundary: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "orders", tuple(self.orders))


@dataclass(frozen=True)
class GeometryConfig:
    """Sophontic protected conditioning of the ERSA state."""
    query: str = "ELPIS-TOWER-GEOMETRY-v1"
    max_gain: float = 0.125          # |gain| on the addressed subspace
    temporal_code: bool = True       # learned per-head code, zero initialised
    bound: float = 4.0               # conditioning never raises an addressed column's norm above max(current, bound)

    def __post_init__(self):
        if not 0.0 <= self.max_gain <= 1.0:
            raise ValueError("max_gain must lie in [0, 1]")
        if not 0.0 < self.bound < float("inf"):
            raise ValueError("bound must be positive and finite")


EXPERT_SITES = ("observe", "orient", "decide", "cross", "geometry", "decode")


@dataclass(frozen=True)
class ExpertConfig:
    """Shared routed expert bank applied as bounded residuals at declared sites."""
    sites: tuple = ("orient",)
    experts: int = 8
    hidden: int = 64                 # SwiGLU gate/value width of one expert
    routing: str = "top2"            # "top2", or "hybrid": expert 0 plus the best routed one
    cap: float = 0.125               # residual RMS bound relative to the transformed tensor

    def __post_init__(self):
        object.__setattr__(self, "sites", tuple(self.sites))
        if not self.sites or len(set(self.sites)) != len(self.sites) or not set(self.sites) <= set(EXPERT_SITES):
            raise ValueError(f"expert sites must be distinct members of {EXPERT_SITES}")
        if self.experts < 2 or self.hidden < 1 or self.routing not in ("top2", "hybrid") or not 0.0 < self.cap <= 1.0:
            raise ValueError("invalid expert geometry, routing or cap")


@dataclass(frozen=True)
class TowerConfig:
    seed: int = 40001
    evidence: EvidenceRefinerConfig | None = None
    lexical: LexicalConfig | None = None
    geometry: GeometryConfig = dataclasses.field(default_factory=GeometryConfig)
    experts: ExpertConfig | None = None
    relational: RelationalConfig | None = None          # faculty-specific relational learning (R12)

    @classmethod
    def full(cls, **changes) -> "TowerConfig":
        """Every optional component enabled (CPU-sized lexical table)."""
        return cls(**{"evidence": EvidenceRefinerConfig(), "lexical": LexicalConfig(rows=1024), **changes})

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        if out["lexical"] is not None:
            out["lexical"]["orders"] = list(out["lexical"]["orders"])
        if out["experts"] is not None:
            out["experts"]["sites"] = list(out["experts"]["sites"])
        if out["relational"] is not None:
            out["relational"]["sparse"] = list(out["relational"]["sparse"])
            out["relational"]["relationships"] = list(out["relational"]["relationships"])
            if out["relational"].get("second_hop") is None:
                out["relational"].pop("second_hop", None)
            if out["relational"].get("interface_calibration") is None:
                out["relational"].pop("interface_calibration", None)
            if out["relational"].get("memory") is None:  # R13 configurations serialize unchanged
                out["relational"].pop("memory", None)
            else:
                out["relational"]["memory"]["traces"] = list(out["relational"]["memory"]["traces"])
                if out["relational"]["memory"].get("value_retrieval", True):
                    out["relational"]["memory"].pop("value_retrieval", None)
            extension = out["relational"].pop("extension")
            if extension is not None:                    # R12 configurations serialize unchanged
                extension["relationships"] = list(extension["relationships"])
                if not extension.get("verify_top_k"):    # R13 extensions serialize unchanged
                    extension.pop("verify_top_k", None)
                out["relational"]["extension"] = extension
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "TowerConfig":
        unknown = set(data) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown tower configuration fields {sorted(unknown)}")
        kinds = {"evidence": EvidenceRefinerConfig, "lexical": LexicalConfig, "geometry": GeometryConfig,
                 "experts": ExpertConfig, "relational": RelationalConfig}
        return cls(**{k: (kinds[k](**v) if k in kinds and v is not None else v) for k, v in data.items()})
