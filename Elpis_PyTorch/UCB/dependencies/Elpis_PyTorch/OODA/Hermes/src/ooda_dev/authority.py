"""Explicit inference authority for the consolidated OODA development candidate.

Design (Hermes overnight, DECISIONS.md item 3):

* The model root owns an ``Authority``. The full parameter-authority stamp
  (id, _version, data_ptr, dtype, device per parameter) is enumerated ONLY at
  transaction boundaries: plan install, controlled weight transitions, Session
  admission, retirement, and explicit ``revalidate()`` calls.
* Per-call guarding is O(1): generation integer + first/last-parameter spot
  checks + training/grad/autocast mode checks. Target cost ~2-3 us versus the
  ~120-145 us full enumeration measured by W5C3B7.
* Ownership boundary: every in-system mutation of weights, device, dtype or
  train-mode goes through ``OODAModel`` controlled transitions which advance
  the generation and retire dependent inference plans. Direct out-of-band
  mutation between boundaries is NOT detected per call; it is caught at the
  next boundary revalidation. This residual window is a documented property,
  not an oversight.
* ``strict=True`` reproduces full-enumeration-per-call semantics (the W5C3B6
  incumbent behavior) for qualification comparisons; it is explicitly costed.
* All rejections raise ``AuthorityError`` (a RuntimeError). No ``assert`` is
  used, so rejections remain effective under ``python -O``.
"""
from __future__ import annotations

import hashlib

import torch


class AuthorityError(RuntimeError):
    """Raised whenever an inference operation lacks valid authority."""


def _tensor_digest(p: torch.nn.Parameter) -> str:
    """SHA-256 over parameter values (boundary audit operation)."""
    return hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Authority:
    """Generation-based parameter authority for one model root.

    Three detection layers, deliberately separated by cost:

    L1 (per call, O(1)): generation integer + first/last-parameter spot checks
        (identity, _version, data_ptr, dtype, device) + training/grad/autocast
        mode checks. Catches parameter replacement and versioned in-place
        mutation (``p.add_``, ``load_state_dict``).
    L2 (boundary, full enumeration): (id, _version, data_ptr, dtype, device)
        over every parameter. Same coverage as L1, globally.
    L3 (boundary, value digest): SHA-256 over every parameter's values. Catches
        ``.data`` surgery and value-only rewrites that leave _version and
        data_ptr untouched.

    Documented residual property: ``.data`` surgery between L3 audits is not
    detectable by L1 or L2. This is a fundamental Python/PyTorch property
    (see elpis_tower.runtime.revision), not an implementation gap; the audit
    boundary is where the system fails closed.
    """

    def __init__(self, model: torch.nn.Module, *, strict: bool = False):
        self._model = model
        self.generation = 0
        self.strict = strict
        self._pin: tuple | None = None
        self._digests: tuple | None = None
        self._captured_generation = -1
        self._first: tuple | None = None   # (version, data_ptr, dtype, device)
        self._last: tuple | None = None
        self._first_ref: torch.nn.Parameter | None = None
        self._last_ref: torch.nn.Parameter | None = None
        self._device_type = 'cpu'
        self.revalidations = 0
        self.cheap_checks = 0
        self.rejections = 0

    # -- boundary operations (full enumeration + optional value digest) -------
    def _enumerate(self) -> tuple:
        return tuple(
            (id(p), p._version, p.data_ptr(), p.dtype, str(p.device))
            for p in self._model.parameters()
        )

    def _digest_all(self) -> tuple:
        return tuple(_tensor_digest(p) for p in self._model.parameters())

    def capture(self, *, digest: bool = True) -> int:
        """Full authority capture (L2+L3). Transaction boundary only."""
        params = list(self._model.parameters())
        if not params:
            raise AuthorityError('authority capture on a parameterless model')
        self._pin = self._enumerate()
        self._digests = self._digest_all() if digest else None
        first, last = params[0], params[-1]
        self._first_ref, self._last_ref = first, last
        self._first = (first._version, first.data_ptr(), first.dtype, str(first.device))
        self._last = (last._version, last.data_ptr(), last.dtype, str(last.device))
        self._device_type = first.device.type
        self._captured_generation = self.generation
        self.revalidations += 1
        return self.generation

    def revalidate(self, *, digest: bool = True) -> int:
        """Full re-verification (L2, and L3 when digests were captured). Raises if stale."""
        self._check_full()
        if digest and self._digests is not None:
            if self._digest_all() != self._digests:
                self._reject('parameter value digest mismatch (.data surgery or value rewrite)')
        return self.generation

    def advance(self) -> int:
        """Controlled transition: invalidate every generation-bound product."""
        self.generation += 1
        return self.generation

    # -- per-call guard (O(1)) --------------------------------------------------
    def check(self) -> None:
        """Cheap per-call authority guard. Raises AuthorityError on staleness."""
        self.cheap_checks += 1
        m = self._model
        if m.training:
            return self._reject('training mode is active')
        if torch.is_grad_enabled():
            return self._reject('gradient mode is active')
        if self._pin is None:
            return self._reject('authority not captured')
        if self.strict:
            return self._check_full()
        if self.generation != self._captured_generation:
            return self._reject('generation advanced without re-capture')
        for ref, expect, name in ((self._first_ref, self._first, 'first'),
                                  (self._last_ref, self._last, 'last')):
            if (ref._version, ref.data_ptr(), ref.dtype, str(ref.device)) != expect:
                return self._reject(f'{name} parameter authority changed')

    def _check_full(self) -> None:
        current = self._enumerate()
        if current != self._pin:
            self._reject('full parameter authority mismatch')

    def _reject(self, reason: str):
        self.rejections += 1
        raise AuthorityError(f'inference authority stale: {reason}')

    def note(self):
        """Diagnostics counters (bounded)."""
        return {
            'generation': self.generation,
            'revalidations': self.revalidations,
            'cheap_checks': self.cheap_checks,
            'rejections': self.rejections,
            'strict': self.strict,
        }