"""Explicit typed-state interface for the unified cognitive backbone.

Establishes typed cognitive-state containers + typed transitions BEFORE active
integration, per the R2-review Sophontic supplement ("Establish an explicit
typed-state interface before active integration"). Every component state is a
typed, bounded, named field; every transition is a typed method that preserves
the recovered invariants of its source component. This module owns NO learned
parameters and performs NO weight mutation — it is the contract the integrated
backbone must satisfy, not a replacement for the qualified components.

Design constraints honoured (R3 §3):
  * No unbounded history — every container is fixed-shape / fixed-depth.
  * No autonomous weight mutation — this module holds no parameters.
  * Temporal stimulus regulates geometric conditions, not the reverse.
  * Fail-closed admissibility: every transition validates its preconditions and
    raises StateAdmissibilityError rather than silently degrading.

Source-of-truth mapping:
  TemporalState   <- ooda_dev TempPolicy.start/complete/predict/finalize invariants
  GeometricState  <- src/geometry/sophontic_ops.py conditioning coefficients
  ForecastState   <- Chronos publication freshness / expiration contract
  CognitiveState  <- OODAModel hidden-state reference + the three above
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import nn


class StateAdmissibilityError(RuntimeError):
    """Raised when a typed-state transition would violate a recovered invariant."""


def _need(ok: bool, msg: str) -> None:
    if not bool(ok):
        raise StateAdmissibilityError(msg)


# --------------------------------------------------------------------------
# Typed state containers (fixed-shape, bounded)
# --------------------------------------------------------------------------
@dataclass
class TemporalState:
    """Typed mirror of the TBCC/TEMP policy state. Bounded: pending depth is 6,
    history is the fixed 512-sample window owned by TempPolicy, never here."""
    tick: int = -1
    revision: int = -1
    ready: bool = False
    staged: bool = False
    has_forecast: bool = False
    forecast_age: Optional[int] = None
    matured: int = 0
    refreshes: int = 0

    def admissible(self) -> bool:
        # tick must be monotonic; a staged forecast implies a non-negative tick
        if self.tick < -1:
            return False
        if self.staged and self.tick < 0:
            return False
        if self.forecast_age is not None and self.forecast_age < 0:
            return False
        return True


@dataclass
class GeometricState:
    """Typed Sophontic geometric-conditioning state. The conditioning coefficients
    are produced by the qualified operators; this container only carries them with
    an admissibility envelope so cognition can be gated on geometric validity."""
    conditioning: Optional[torch.Tensor] = None   # [.,.] bounded conditioning tensor
    protected_retained: bool = False              # protected coordinates preserved
    orthogonal: bool = False                      # projection orthogonality holds
    epoch: int = 0

    def admissible(self) -> bool:
        if self.conditioning is not None:
            if not bool(torch.isfinite(self.conditioning).all()):
                return False
        return True


@dataclass
class ForecastState:
    """Typed Chronos forecast publication state. Freshness is explicit; an expired
    or missing forecast is representable (the OODA loop must remain operational
    without it — R3 §3)."""
    present: bool = False
    tick_published: int = -1
    tick_consumed: int = -1
    expired: bool = False
    ttl: int = 0

    def age_at(self, tick: int) -> Optional[int]:
        if not self.present:
            return None
        return tick - self.tick_published

    def admissible(self) -> bool:
        if self.present and self.tick_published < 0:
            return False
        if self.expired and not self.present:
            return False
        return True


@dataclass
class CognitiveState:
    """The unified typed cognitive state. Holds references to the component
    states; the OODA hidden state is referenced (not copied) to avoid duplication
    of the resident representation."""
    temporal: TemporalState = field(default_factory=TemporalState)
    geometric: GeometricState = field(default_factory=GeometricState)
    forecast: ForecastState = field(default_factory=ForecastState)
    hidden_ref: Optional[torch.Tensor] = None
    transition_count: int = 0

    def admissible(self) -> bool:
        return (self.temporal.admissible() and self.geometric.admissible()
                and self.forecast.admissible())

    def validate(self) -> "CognitiveState":
        _need(self.admissible(), "cognitive state admissibility violated")
        return self


# --------------------------------------------------------------------------
# Typed transitions (preserve recovered component invariants)
# --------------------------------------------------------------------------
def advance_temporal(state: CognitiveState, policy, x, t: int, revision: int = 0) -> bool:
    """Typed temporal-state advancement. Drives the qualified TempPolicy.start and
    mirrors its post-conditions into the typed state. Returns True iff a new
    forecast window opens (policy.start's `new` flag)."""
    _need(isinstance(policy, nn.Module), "temporal policy must be a module")
    _need(t == state.temporal.tick + 1 or state.temporal.tick == -1,
           "temporal tick must advance monotonically by one")
    _need(revision >= 0 and (state.temporal.revision < 0 or revision >= state.temporal.revision),
           "temporal revision must be non-decreasing")
    new = bool(policy.start(x, t, revision))
    state.temporal.tick = int(policy.tick)
    state.temporal.revision = int(policy.rev)
    state.temporal.ready = bool(policy.ready)
    state.temporal.staged = bool(policy.staged)
    state.temporal.has_forecast = bool(policy.has_q)
    state.temporal.matured = int(policy.matured)
    state.temporal.refreshes = int(policy.refreshes)
    state.temporal.forecast_age = (state.temporal.tick - int(policy.origin)
                                    if policy.has_q else None)
    state.transition_count += 1
    state.validate()
    return new


def temporal_cycle(state: CognitiveState, policy, x, t: int, revision: int = 0,
                   *, admitted: bool = True):
    """Typed full temporal cycle: start -> predict -> finalize. Mirrors the
    TempPolicy state machine exactly: start marks ready; predict stages a pending
    record and clears ready; finalize admits/rejects and clears staged. The policy
    only accepts a NEW start once ready AND staged are both clear, so this — not a
    bare start — is the faithful multi-tick advancement. Returns
    (new_window, v, age, r)."""
    _need(t == state.temporal.tick + 1 or state.temporal.tick == -1,
           "temporal tick must advance monotonically by one")
    _need(revision >= 0 and (state.temporal.revision < 0 or revision >= state.temporal.revision),
           "temporal revision must be non-decreasing")
    new = bool(policy.start(x, t, revision))
    _need(policy.ready and not policy.staged, "predict requires ready and unstaged")
    v, age, r = policy.predict()
    _need(policy.staged, "predict must stage a pending record")
    policy.finalize(admitted)
    state.temporal.tick = int(policy.tick)
    state.temporal.revision = int(policy.rev)
    state.temporal.ready = bool(policy.ready)
    state.temporal.staged = bool(policy.staged)
    state.temporal.has_forecast = bool(policy.has_q)
    state.temporal.matured = int(policy.matured)
    state.temporal.refreshes = int(policy.refreshes)
    state.temporal.forecast_age = (state.temporal.tick - int(policy.origin)
                                    if policy.has_q else None)
    state.transition_count += 1
    state.validate()
    return new, v, age, r


def stage_forecast(state: CognitiveState, policy, q) -> None:
    """Typed forecast staging. Mirrors TempPolicy.complete preconditions into the
    typed state so a malformed forecast is rejected fail-closed."""
    _need(policy.new and not policy.staged and not policy.has_q,
           "forecast staging requires a fresh, unstaged, unforecast window")
    q = torch.as_tensor(q, dtype=torch.float64)
    _need(q.shape == (16, 3) and bool(torch.isfinite(q).all()),
           "forecast must be finite [16,3]")
    _need(bool((q[:, 0] <= q[:, 1]).all()) and bool((q[:, 1] <= q[:, 2]).all()),
           "forecast quantile ordering lo<=mid<=hi violated")
    policy.complete(q)
    state.temporal.has_forecast = True
    state.temporal.forecast_age = 0
    state.transition_count += 1
    state.validate()


def publish_forecast(state: CognitiveState, tick: int, ttl: int) -> None:
    """Typed Chronos forecast publication. Records freshness explicitly; a
    repeated publication transition is representable (R2-review TEMP requirement)."""
    _need(tick >= 0, "publication tick must be non-negative")
    _need(ttl >= 0, "forecast TTL must be non-negative")
    state.forecast.present = True
    state.forecast.tick_published = int(tick)
    state.forecast.tick_consumed = int(tick)
    state.forecast.expired = False
    state.forecast.ttl = int(ttl)
    state.transition_count += 1
    state.validate()


def expire_forecast(state: CognitiveState, tick: int) -> bool:
    """Typed forecast expiration. Returns True iff the forecast just expired. The
    OODA loop stays operational regardless (forecast is never a byte-level
    dependency — R3 §3)."""
    if not state.forecast.present:
        return False
    age = tick - state.forecast.tick_published
    just_expired = (not state.forecast.expired) and age > state.forecast.ttl
    state.forecast.expired = bool(age > state.forecast.ttl)
    state.transition_count += 1
    state.validate()
    return just_expired


def condition_geometric(state: CognitiveState, conditioning: torch.Tensor,
                        *, orthogonal: bool, protected_retained: bool) -> None:
    """Typed geometric conditioning. Temporal stimulus regulates the geometric
    conditions under which cognition evolves (R3 §3) — this records the conditioning
    produced by the qualified Sophontic operators with its admissibility envelope."""
    conditioning = torch.as_tensor(conditioning)
    _need(bool(torch.isfinite(conditioning).all()), "geometric conditioning must be finite")
    state.geometric.conditioning = conditioning
    state.geometric.orthogonal = bool(orthogonal)
    state.geometric.protected_retained = bool(protected_retained)
    state.geometric.epoch += 1
    state.transition_count += 1
    state.validate()


def bind_hidden(state: CognitiveState, h: torch.Tensor) -> None:
    """Bind the OODA hidden-state reference (no copy — resident representation is
    owned by the model). References are typed-validated for finiteness."""
    _need(h is not None and bool(torch.isfinite(h).all()),
           "hidden state must be finite")
    state.hidden_ref = h
    state.validate()


def reset(state: CognitiveState) -> CognitiveState:
    """Typed reset: returns a fresh admissible state (bounded history preserved)."""
    return CognitiveState()