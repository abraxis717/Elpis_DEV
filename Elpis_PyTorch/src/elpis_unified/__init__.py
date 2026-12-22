"""Unified Elpis Tower: the canonical PyTorch ownership and execution structure.

Importing this package does not import torch; the submodules do. The canonical
implementation composes the established lineages instead of copying them:

    elpis_ooda / ooda_dev   qualified OODA core (ERSA, APRA, Decode) and HARP Observe
    elpis_tower             ERSA kernel, packed expert bank, evidence/addressing components
    elpis_unified           unified ownership, session, temporal/geometry successors, training
"""
__version__ = "0.2.0.dev0"
