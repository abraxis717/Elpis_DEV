#!/usr/bin/env python3
"""Typed-state interface qualification (explicit fail-closed checks).

Exercises every typed transition against the REAL qualified TempPolicy and the
typed admissibility envelope, and proves the rejection paths raise
StateAdmissibilityError rather than degrading silently. No bare assertions.

The TempPolicy history-shift invariant (x[:-1] == prev_x[1:]) is honoured by
feeding a rolling window from one long sequence, so multi-tick advancement is
faithful rather than a degenerate constant-history artifact.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[1]
SRC = str(WS / "src")
sys.path.insert(0, SRC)

from backbone.typed_state import (  # noqa: E402
    CognitiveState, StateAdmissibilityError, advance_temporal, bind_hidden,
    condition_geometric, expire_forecast, publish_forecast, reset, stage_forecast,
    temporal_cycle,
)
from temporal.temp_policy import TempPolicy  # noqa: E402

nchecks = 0
fails: list[str] = []


def check(cond, msg):
    global nchecks
    nchecks += 1
    if cond:
        print(f"[PASS] {msg}")
    else:
        fails.append(msg)
        print(f"[FAIL] {msg}")


def expect_raise(fn, substr, label):
    """Fail-closed: the transition MUST raise StateAdmissibilityError containing
    substr. Any other outcome (no raise / wrong type / wrong message) is a FAIL."""
    global nchecks
    nchecks += 1
    try:
        fn()
    except StateAdmissibilityError as exc:
        if substr in str(exc):
            print(f"[PASS] {label} -> StateAdmissibilityError({substr!r})")
        else:
            fails.append(f"{label}: wrong message {exc}")
            print(f"[FAIL] {label}: wrong message {exc}")
    except Exception as exc:  # wrong exception type = fail, never swallowed
        fails.append(f"{label}: wrong exception {type(exc).__name__}: {exc}")
        print(f"[FAIL] {label}: wrong exception {type(exc).__name__}")
    else:
        fails.append(f"{label}: no exception raised (silently degraded)")
        print(f"[FAIL] {label}: no exception raised")


def main():
    torch.manual_seed(0)
    # One long sequence; each tick feeds a rolling 512-window so the TempPolicy
    # history-shift invariant holds across ticks.
    seq = torch.randn(512 + 12, dtype=torch.float32) * 0.1

    def window(t):
        return seq[t:t + 512]

    # ---- 1. fresh state is admissible -------------------------------------
    state = reset(CognitiveState())
    check(state.admissible(), "fresh CognitiveState is admissible")
    check(state.transition_count == 0, "fresh state has zero transitions")

    # ---- 2a. single-tick start primitive on a fresh policy --------------
    policy = TempPolicy()
    new0 = advance_temporal(state, policy, window(0), t=0, revision=0)
    check(state.temporal.tick == 0, "advance_temporal sets tick=0")
    check(state.temporal.revision == 0, "advance_temporal sets revision=0")
    check(state.temporal.ready, "advance_temporal marks policy ready")
    check(isinstance(new0, bool), "advance_temporal returns a bool")
    check(new0 is True, "tick 0 opens a new forecast window (t%8==0)")

    # ---- 2b. full temporal cycle multi-tick advancement (fresh policy) ---
    cyc_state = reset(CognitiveState())
    cyc_policy = TempPolicy()
    for t in range(9):
        temporal_cycle(cyc_state, cyc_policy, window(t), t=t, revision=0)
    check(cyc_state.temporal.tick == 8, "temporal_cycle advanced tick to 8")
    check(cyc_state.transition_count == 9, "nine temporal cycles counted")
    check(cyc_state.temporal.ready is False, "after finalize, policy not ready")
    check(cyc_state.temporal.staged is False, "after finalize, policy not staged")

    # ---- 3. fail-closed: non-monotonic tick is rejected -------------------
    expect_raise(lambda: advance_temporal(state, policy, window(8), t=3, revision=0),
                 "monotonically", "non-monotonic tick rejected")

    # ---- 4. fail-closed: decreasing revision is rejected ------------------
    expect_raise(lambda: advance_temporal(state, policy, window(1), t=1, revision=-5),
                 "non-decreasing", "decreasing revision rejected")

    # ---- 5. typed geometric conditioning ---------------------------------
    cond = torch.randn(4, 4, dtype=torch.float32)
    condition_geometric(state, cond, orthogonal=True, protected_retained=True)
    check(state.geometric.epoch == 1, "condition_geometric increments epoch")
    check(state.geometric.orthogonal, "geometric orthogonal flag recorded")
    check(state.geometric.protected_retained, "protected-retained flag recorded")
    check(state.geometric.conditioning is cond, "conditioning tensor stored by reference")

    # ---- 6. fail-closed: non-finite conditioning is rejected --------------
    bad = torch.full((4, 4), float("nan"), dtype=torch.float32)
    expect_raise(lambda: condition_geometric(state, bad, orthogonal=True,
                                             protected_retained=True),
                 "finite", "non-finite conditioning rejected")

    # ---- 7. typed hidden-state binding ------------------------------------
    h = torch.randn(1, 128, dtype=torch.float32)
    bind_hidden(state, h)
    check(state.hidden_ref is h, "hidden state bound by reference (no copy)")

    # ---- 8. fail-closed: non-finite hidden state is rejected --------------
    expect_raise(lambda: bind_hidden(state, torch.full((1, 128), float("inf"))),
                 "finite", "non-finite hidden state rejected")

    # ---- 9. typed forecast publication + expiration -----------------------
    publish_forecast(state, tick=8, ttl=4)
    check(state.forecast.present, "forecast published")
    check(state.forecast.tick_published == 8, "publication tick recorded")
    check(not state.forecast.expired, "fresh forecast not expired")
    check(state.forecast.age_at(10) == 2, "forecast age computed")

    # repeated publication transition is representable (R2-review TEMP req)
    publish_forecast(state, tick=12, ttl=4)
    check(state.forecast.tick_published == 12, "repeated publication updates tick")

    # age 13-12=1 <= ttl 4 -> not expired; age 17-12=5 > 4 -> just expired
    just = expire_forecast(state, tick=13)
    check(not just and not state.forecast.expired, "forecast within TTL not expired")
    just = expire_forecast(state, tick=17)
    check(just and state.forecast.expired, "forecast past TTL reports just-expired")

    # ---- 10. fail-closed: negative TTL publication is rejected ------------
    expect_raise(lambda: publish_forecast(state, tick=20, ttl=-1),
                 "TTL", "negative TTL publication rejected")

    # ---- 11. OODA stays operational without a forecast (R3 §3) -----------
    state2 = reset(CognitiveState())
    advance_temporal(state2, TempPolicy(), window(0), t=0, revision=0)
    check(not state2.forecast.present, "state without forecast is representable")
    check(state2.admissible(), "forecast-less state is admissible (OODA operational)")

    # ---- 12. successful typed forecast staging (fresh window) -------------
    pS = TempPolicy()
    sS = reset(CognitiveState())
    advance_temporal(sS, pS, window(0), t=0, revision=0)   # tick 0 -> new True
    q_ok = torch.rand(16, 3, dtype=torch.float64)
    q_ok[:, 1] = q_ok[:, 0] + q_ok[:, 2] - q_ok[:, 1] + 0.5   # ensure lo<=mid<=hi
    q_ok[:, 0], q_ok[:, 1], q_ok[:, 2] = (
        torch.sort(q_ok, dim=1).values[:, 0],
        torch.sort(q_ok, dim=1).values[:, 1],
        torch.sort(q_ok, dim=1).values[:, 2],
    )
    stage_forecast(sS, pS, q_ok)
    check(sS.temporal.has_forecast, "successful staging marks has_forecast")
    check(pS.has_q, "policy complete() set has_q")

    # ---- 14. fail-closed: staging on a non-fresh window is rejected -------
    pN = TempPolicy()
    sN = reset(CognitiveState())
    temporal_cycle(sN, pN, window(0), t=0, revision=0)   # tick 0
    temporal_cycle(sN, pN, window(1), t=1, revision=0)   # tick 1 -> new False
    expect_raise(lambda: stage_forecast(sN, pN, torch.zeros(16, 3, dtype=torch.float64)),
                 "fresh", "stage_forecast on non-fresh window rejected")

    # ---- 14. fail-closed: bad quantile ordering is rejected ---------------
    pO = TempPolicy()
    sO = reset(CognitiveState())
    advance_temporal(sO, pO, window(0), t=0, revision=0)   # new True
    q_bad = torch.zeros(16, 3, dtype=torch.float64)
    q_bad[:, 0] = 1.0   # lo=1 > mid=0 -> ordering violation
    expect_raise(lambda: stage_forecast(sO, pO, q_bad),
                 "lo<=mid<=hi", "bad quantile ordering rejected")

    # ---- 15. reset yields a fresh bounded state ---------------------------
    fresh = reset(state)
    check(fresh.transition_count == 0, "reset yields zero-transition state")
    check(fresh.temporal.tick == -1, "reset yields tick=-1")
    check(fresh.admissible(), "reset state is admissible")

    overall = not fails
    print(f"\nTYPED STATE QUALIFICATION {'PASS' if overall else 'FAIL'} "
          f"({nchecks} checks, {len(fails)} failures)")
    if fails:
        for f in fails:
            print(f"  FAILED: {f}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())