"""R20: relational binding and grounding over the R19 dispatcher (opt-in, ``tower.relational.r20``).

SI still chooses every operation. R20 changes what SI and the banks can see and how operands are addressed and
transformed: exact identity relations instead of first-byte features, relational publications, conditioned key
construction, a transformation step owned by Decide through APRA, a persistent objective and bounded recovery.
"""
from .banks import attach, R20Banks
from .config import R20Config

__all__ = ['R20Banks', 'R20Config', 'attach']
