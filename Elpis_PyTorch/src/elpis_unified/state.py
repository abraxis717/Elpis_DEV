"""Typed recurrent state (successor of ``UCB/src/backbone/typed_state.py``).

Bounded containers with admissibility checks, the predecessor's typed
transitions, and a snapshot builder over a live session. They own no
parameters; the session and temporal lane remain the owners of the underlying
state.
"""
from __future__ import annotations

import dataclasses

import torch


class StateAdmissibilityError(RuntimeError):
    pass


@dataclasses.dataclass
class TemporalState:
    tick: int = -1
    revision: int = -1
    ready: bool = False
    staged: bool = False
    has_forecast: bool = False
    forecast_age: int | None = None
    matured: int = 0
    refreshes: int = 0

    def admissible(self) -> bool:
        return self.tick >= -1 and not (self.staged and self.tick < 0) \
            and (self.forecast_age is None or self.forecast_age >= 0)


@dataclasses.dataclass
class GeometricState:
    conditioning: torch.Tensor | None = None
    protected_retained: bool = False
    orthogonal: bool = False
    epoch: int = 0

    def admissible(self) -> bool:
        return self.conditioning is None or bool(torch.isfinite(self.conditioning).all())


@dataclasses.dataclass
class ForecastState:
    present: bool = False
    tick_published: int = -1
    tick_consumed: int = -1
    expired: bool = False
    ttl: int = 0

    def age_at(self, tick: int) -> int | None:
        return tick - self.tick_published if self.present else None

    def admissible(self) -> bool:
        return not (self.present and self.tick_published < 0) and not (self.expired and not self.present)


@dataclasses.dataclass
class CognitiveState:
    temporal: TemporalState = dataclasses.field(default_factory=TemporalState)
    geometric: GeometricState = dataclasses.field(default_factory=GeometricState)
    forecast: ForecastState = dataclasses.field(default_factory=ForecastState)
    hidden_ref: torch.Tensor | None = None
    transition_count: int = 0

    def admissible(self) -> bool:
        return self.temporal.admissible() and self.geometric.admissible() and self.forecast.admissible() \
            and (self.hidden_ref is None or bool(torch.isfinite(self.hidden_ref).all()))

    def validate(self) -> 'CognitiveState':
        if not self.admissible():
            raise StateAdmissibilityError('cognitive state admissibility violated')
        return self


def temporal_state(policy) -> TemporalState:
    return TemporalState(tick=policy.tick, revision=policy.rev, ready=policy.ready, staged=policy.staged,
                         has_forecast=policy.has_q, matured=policy.matured, refreshes=policy.refreshes,
                         forecast_age=policy.tick - policy.origin if policy.has_q else None)


# ------------------------------------------------------------------ transitions
def _need(ok, msg):
    if not bool(ok):
        raise StateAdmissibilityError(msg)


def _ordered(state: CognitiveState, policy, t: int, revision: int):
    _need(all(hasattr(policy, name) for name in ('start', 'predict', 'finalize')), 'temporal policy required')
    _need(t == state.temporal.tick + 1 or state.temporal.tick == -1, 'temporal tick must advance monotonically by one')
    _need(revision >= 0 and (state.temporal.revision < 0 or revision >= state.temporal.revision),
          'temporal revision must be non-decreasing')


def _mirror(state: CognitiveState, policy):
    state.temporal = temporal_state(policy)
    state.transition_count += 1
    state.validate()


def advance_temporal(state: CognitiveState, policy, x, t: int, revision: int = 0) -> bool:
    """Drive ``policy.start`` and mirror it; True iff a new forecast window opened."""
    _ordered(state, policy, t, revision)
    new = bool(policy.start(x, t, revision))
    _mirror(state, policy)
    return new


def temporal_cycle(state: CognitiveState, policy, x, t: int, revision: int = 0, *, admitted: bool = True):
    """start -> predict -> finalize, returning ``(new_window, v, age, r)``."""
    _ordered(state, policy, t, revision)
    new = bool(policy.start(x, t, revision))
    _need(policy.ready and not policy.staged, 'predict requires ready and unstaged')
    v, age, r = policy.predict()
    _need(policy.staged, 'predict must stage a pending record')
    policy.finalize(admitted)
    _mirror(state, policy)
    return new, v, age, r


def stage_forecast(state: CognitiveState, policy, q) -> None:
    _need(policy.new and not policy.staged and not policy.has_q,
          'forecast staging requires a fresh, unstaged, unforecast window')
    q = torch.as_tensor(q, dtype=torch.float64)
    _need(q.shape == (16, 3) and bool(torch.isfinite(q).all()), 'forecast must be finite [16,3]')
    _need(bool((q[:, 0] <= q[:, 1]).all()) and bool((q[:, 1] <= q[:, 2]).all()),
          'forecast quantile ordering lo<=mid<=hi violated')
    policy.complete(q)
    state.temporal.has_forecast, state.temporal.forecast_age = True, 0
    state.transition_count += 1
    state.validate()


def publish_forecast(state: CognitiveState, tick: int, ttl: int) -> None:
    _need(tick >= 0, 'publication tick must be non-negative')
    _need(ttl >= 0, 'forecast TTL must be non-negative')
    state.forecast = ForecastState(present=True, tick_published=int(tick), tick_consumed=int(tick), ttl=int(ttl))
    state.transition_count += 1
    state.validate()


def expire_forecast(state: CognitiveState, tick: int) -> bool:
    """True iff the forecast just expired. Never a byte-path dependency."""
    if not state.forecast.present:
        return False
    age = tick - state.forecast.tick_published
    just_expired = not state.forecast.expired and age > state.forecast.ttl
    state.forecast.expired = age > state.forecast.ttl
    state.transition_count += 1
    state.validate()
    return just_expired


def condition_geometric(state: CognitiveState, conditioning: torch.Tensor, *, orthogonal: bool,
                        protected_retained: bool) -> None:
    conditioning = torch.as_tensor(conditioning)
    _need(bool(torch.isfinite(conditioning).all()), 'geometric conditioning must be finite')
    state.geometric = GeometricState(conditioning=conditioning, orthogonal=bool(orthogonal),
                                     protected_retained=bool(protected_retained),
                                     epoch=state.geometric.epoch + 1)
    state.transition_count += 1
    state.validate()


def bind_hidden(state: CognitiveState, h: torch.Tensor) -> None:
    """Reference the hidden state (no copy)."""
    _need(h is not None and bool(torch.isfinite(h).all()), 'hidden state must be finite')
    state.hidden_ref = h
    state.validate()


def reset(state: CognitiveState) -> CognitiveState:
    return CognitiveState()


def snapshot(session) -> CognitiveState:
    """Typed, validated view of a ``TowerSession``'s temporal, geometric and
    cognitive state. The hidden state is referenced, not copied."""
    from .temporal import REFRESH
    tower, channel = session.model, session.temporal
    state = CognitiveState(hidden_ref=session.hidden, transition_count=session.commits + session.admissions)
    key = tower.geometry.key
    state.geometric = GeometricState(
        conditioning=key, epoch=session.conditionings,
        protected_retained=bool((key[:, :tower.geometry.reserved] == 0).all()),
        orthogonal=bool((key.norm(dim=-1) - 1).abs().max() < 1e-5))
    if channel is not None:
        policy = channel.policy
        state.temporal = temporal_state(policy)
        if policy.has_q:
            state.forecast = ForecastState(present=True, tick_published=policy.origin,
                                           tick_consumed=policy.tick, ttl=REFRESH - 1,
                                           expired=policy.tick - policy.origin > REFRESH - 1)
    return state.validate()
