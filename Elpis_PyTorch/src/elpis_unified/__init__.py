"""Unified Elpis Tower: the canonical PyTorch ownership and execution structure.

    from elpis_unified import UnifiedTower, TowerConfig

Importing this package does not import torch; attributes load on first use. The
implementation composes the established lineages instead of copying them:

    elpis_ooda / ooda_dev   qualified OODA core (ERSA, APRA, Decode), HARP Observe, Session
    elpis_tower             ERSA kernel, expert bank, evidence/addressing/lexical components
    elpis_unified           unified ownership, sessions, temporal/geometry successors, training
"""
__version__ = "0.2.0.dev0"

_EXPORTS = {
    "UnifiedTower": "tower",
    "TowerConfig": "config",
    "EvidenceRefinerConfig": "config",
    "LexicalConfig": "config",
    "GeometryConfig": "config",
    "ExpertConfig": "config",
    "save_tower": "checkpoint",
    "load_tower": "checkpoint",
    "parameter_inventory": "inventory",
    "TowerSession": "session",
}


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib
        return getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *_EXPORTS])
