"""RALPH active development namespace (R9 series).

The frozen RALPH sources (``frozen/``) and the per-phase manifests (``phases/``) are
publication-pinned and are not modified or imported by this package. This namespace
holds new development:

* ``ralph.bunnynet``: BunnyNet, the Recurrent Sufficient Inference State (RSIS)
  subsystem: exact inference state, identifiability, estimators, provenance-aware
  bounds, revision and transactional governance;
* ``ralph.decision`` (the shared Bellman operator), ``ralph.contracts`` (actions,
  rewards, episode records), ``ralph.evidence`` (acquisition candidates and evidence
  sources), ``ralph.controller`` (the deterministic reference controller over BunnyNet)
  and ``ralph.scenarios`` (BN-C16 nonprospective mechanics fixtures);
* ``ralph.integration``: optional, opt-in couplings (the Tower observation contract and
  shadow observer). No module of this package imports torch or the Tower: the
  integration reaches a Tower Session only through an object the host passes in.

Standalone use needs only the Python standard library (``fractions``, ``hashlib``,
``hmac``); the numerical backend additionally uses numpy.
"""

__all__ = ["bunnynet"]
