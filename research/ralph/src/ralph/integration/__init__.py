"""Opt-in couplings between RALPH and the Elpis PyTorch Tower (R9E, R9F).

Nothing here is imported by ``ralph``, ``ralph.bunnynet`` or ``ralph.controller``, and nothing
here imports torch or ``elpis_tower``: the Tower is reached only through objects a caller
passes in (duck-typed, read-only). The Tower never imports RALPH. The baseline Tower therefore
runs without RALPH, and RALPH runs without the Tower.

* ``tower_contract``: the read-only observation contract (what is copied from a runtime
  Session, as plain Python, with no tensor references kept).
* ``tower_shadow``: the shadow observer and the neural-score adapter that refuses scores as
  statistical evidence unless a calibration is declared (R9E).
* ``tower_active``: the one permitted active operation, ``Session.select``, called only by
  ``TowerRetriever`` (clock checked, budgeted, archived evidence pages only), the declared
  record adapter and the policies compared in R9F.
* ``active_bench``: the seeded synthetic R9F suite, its oracle and its scoring.
"""

__all__ = ["tower_contract", "tower_shadow", "tower_active", "active_bench"]
