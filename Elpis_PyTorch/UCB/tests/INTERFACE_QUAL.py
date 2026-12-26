"""P2 interface qualification: the 14 R3 §2 capabilities are exposed on the backbone.

Verifies the CognitiveBackbone exposes a coherent interface for all 14 R3 §2
capabilities and that session-bound capabilities delegate to the qualified OODASession
(canonical admission / exactly-once commit / protected-coordinate preservation) rather
than being reimplemented.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))

from backbone.backbone import CognitiveBackbone, build_backbone  # noqa: E402

nchecks = 0
fails = []


def check(name, cond):
    global nchecks
    nchecks += 1
    if cond:
        print(f"[PASS] {name}")
    else:
        print(f"[FAIL] {name}")
        fails.append(name)


SURFACE = {
    "initialization": ["build_backbone"],
    "external_context_admission": ["admit", "admit_initial"],
    "incremental_observation": ["observe_and_decide"],
    "resident_evidence_retrieval": ["observe_resident"],
    "cognitive_state_transition": ["observe_and_decide"],
    "hypothesis_refinement": ["prepare", "prepare_refined"],
    "temporal_state_advancement": ["advance"],
    "geometric_conditioning": ["condition_from_temporal"],
    "forecast_publication": ["offer_forecast", "forecast_status"],
    "byte_prediction": ["step_without_forecast"],
    "exactly_once_action_commitment": ["commit", "discard"],
    "reset_and_retirement": ["reset_active", "retire"],
    "differentiable_training_execution": ["train_forward"],
    "inference_execution": ["observe_and_decide", "step_without_forecast"],
}

# capabilities whose methods must delegate to the qualified OODASession
SESSION_BOUND = ("admit", "admit_initial", "observe_resident", "prepare",
                 "prepare_refined", "commit", "discard", "reset_active", "retire")


def main():
    # 1. exactly 14 capabilities
    check("interface audit has exactly 14 capabilities", len(SURFACE) == 14)

    # 2. every capability's methods exist and are callable on the class
    for cap, methods in SURFACE.items():
        for m in methods:
            if m == "build_backbone":
                check(f"{cap}::{m}", callable(build_backbone))
            else:
                check(f"{cap}::{m}", callable(getattr(CognitiveBackbone, m, None)))

    # 3. the audit method is exposed on the instance
    check("interface_surface() exposed",
          callable(getattr(CognitiveBackbone, "interface_surface", None)))

    # 4. session-bound capabilities delegate to the qualified authority (not
    #    reimplemented) — verified by source inspection of the delegation call
    for m in SESSION_BOUND:
        src = inspect.getsource(getattr(CognitiveBackbone, m))
        check(f"{m} delegates to qualified session", "self.session()" in src)

    # 5. the backbone-owned (non-session) capabilities do NOT call the session
    for m in ("advance", "condition_from_temporal", "offer_forecast",
              "step_without_forecast", "observe_and_decide"):
        src = inspect.getsource(getattr(CognitiveBackbone, m))
        check(f"{m} is backbone-owned (no session call)", "self.session()" not in src)

    print(f"\nINTERFACE QUAL: {nchecks} checks, {len(fails)} failures")
    if fails:
        print("FAILURES:", fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())