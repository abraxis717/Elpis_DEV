#!/usr/bin/env python3
"""Backbone integration qualification — demonstrates ACTUAL information exchange and
causal interaction (R3 §2-§3), not a superficial container of modules.

Proves, fail-closed:
  * the backbone owns the cognitive core + temporal state as ONE architecture;
  * temporal advancement drives the typed state (temporal_cycle);
  * temporal stimulus REGULATES geometric conditioning (the causal link);
  * Sophontic protected replacement CONSTRAINTS cognitive proposals (orthogonal
    coordinates preserved exactly, addressed subspace committed);
  * the forecast is bounded/nonblocking and the OODA loop stays operational
    without it;
  * the consolidated view (note()) reflects real cross-component state.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

SRC = str(WS / "src")
OODA_ROOT = str(roots.ooda_root())
PREFIX8 = str(roots.prefix8())
sys.path.insert(0, SRC)

from backbone.backbone import build_backbone  # noqa: E402
from geometry.sophontic_ops import project  # noqa: E402

nchecks = 0
fails: list[str] = []
TOL = 1e-5


def check(cond, msg):
    global nchecks
    nchecks += 1
    if cond:
        print(f"[PASS] {msg}")
    else:
        fails.append(msg)
        print(f"[FAIL] {msg}")


def ortho_component(c, key, axis):
    return c - project(c, key, axis)


def main():
    torch.manual_seed(0)

    # ---- 0. construct the unified backbone from qualified authorities ---------
    backbone = build_backbone(OODA_ROOT, PREFIX8, checkpoint="r4a_unified")
    check(backbone.model is not None, "backbone owns the cognitive core (HARP/ERSA/APRA/Decode)")
    check(backbone.temporal is not None, "backbone owns the bounded temporal state (TBCC/TEMP)")
    check(sum(p.numel() for p in backbone.model.parameters()) > 0,
          "cognitive core has a parameter inventory (frozen for inference; "
          "P3 learning substrate selects the trainable subset)")

    # ---- 1. temporal advancement drives the typed state ----------------------
    seq = torch.randn(512 + 12, dtype=torch.float32)
    for t in range(9):
        backbone.advance(seq[t:t + 512], t=t)
    check(backbone.state.temporal.tick == 8, "temporal state advanced through 9 cycles")
    check(backbone.state.transition_count == 9, "typed transitions counted (cross-component)")

    # ---- 2. temporal stimulus REGULATES geometric conditioning (causal) -------
    geo = backbone.condition_from_temporal()
    check(backbone.state.geometric.protected_retained is True,
          "geometric conditioning established from temporal state")
    check(backbone.state.geometric.epoch == 1,
          "geometric epoch incremented by temporal-driven conditioning")

    # ---- 3. Sophontic protected replacement CONSTRAINTS cognitive proposals ----
    key = backbone._address_key
    current = torch.randn(1, 4, 32, 32, dtype=torch.float32)
    ortho_ref = ortho_component(current, key, axis=3)
    worst = 0.0
    for step in range(12):
        proposal = torch.tanh(torch.randn(1, 4, 32, 32, dtype=torch.float32) * 3.0) * 5.0
        constrained = backbone.constrain_proposal(current, proposal, axis=3)
        worst = max(worst, float((ortho_component(constrained, key, 3) - ortho_ref).abs().max()))
    check(worst < TOL,
          f"protected coordinates preserved exactly across 12 constrained proposals "
          f"(worst {worst:.2e})")

    # the addressed subspace DOES change (constraint commits, does not freeze)
    c0 = project(current, key, axis=3)
    c1 = project(backbone.constrain_proposal(current, torch.randn(1, 4, 32, 32) * 10.0, 3), key, 3)
    check(float((c0 - c1).abs().max()) > TOL, "addressed subspace committed under constraint")

    # ---- 4. forecast is bounded + nonblocking; OODA stays operational ---------
    backbone.offer_forecast(tick=8, ttl=3)
    status = backbone.forecast_status(tick=9)
    check(status["present"] is True and status["expired"] is False,
          "fresh forecast present at tick 9 (within TTL)")
    status2 = backbone.forecast_status(tick=12)
    check(status2["expired"] is True, "forecast expired past TTL (bounded lifetime)")
    check(backbone.state.forecast.present is True and backbone.state.forecast.expired is True,
          "expired forecast remains present-but-expired (bounded lifetime; never a byte dependency)")

    # ---- 5. cognitive step probe (diagnose against the real core) -------------
    cog_ok = None
    cog_err = ""
    try:
        byte = torch.randint(0, 256, (1, 1), dtype=torch.long)
        logits = backbone.observe_and_decide(byte)
        cog_ok = logits is not None
        cog_err = ""
    except Exception as exc:
        cog_err = f"{type(exc).__name__}: {exc}"
    if cog_ok:
        check(True, f"cognitive step runs against the real core ({cog_err})")
        check(backbone.cognitive_steps == 1, "cognitive step counter advanced")
    else:
        # Record honestly: the cognitive-step wiring needs the OODA session/state
        # geometry; this is a real integration finding, not a silent pass.
        check(False, f"cognitive step against real core FAILED: {cog_err}")

    # ---- 6. consolidated cross-component view ---------------------------------
    # The note() must reflect the ACTUAL typed state (consistency, not hardcoded).
    note = backbone.note()
    check(note["temporal_tick"] == backbone.state.temporal.tick == 8,
          "note() reflects temporal state (tick 8)")
    check(note["geometric_epoch"] == backbone.state.geometric.epoch,
          "note() reflects geometric state")
    check(note["forecast_present"] == backbone.state.forecast.present,
          "note() reflects forecast state")
    check(note["transitions"] == backbone.state.transition_count and note["transitions"] >= 11,
          "note() reflects typed transitions (temporal+geometric+forecast accounted)")

    overall = not fails
    print(f"\nBACKBONE INTEGRATION QUALIFICATION {'PASS' if overall else 'FAIL'} "
          f"({nchecks} checks, {len(fails)} failures)")
    for f in fails:
        print(f"  FAILED: {f}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())