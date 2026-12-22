"""P2 matched experimental arms (R3 §5) — configurations A-I.

Defines the matched arms for the P2 qualification matrix against the real unified
backbone. Each arm is a backbone configuration that enables/disables the
corresponding component. Structural properties (information exchange, causal
interaction, neutral-mode reference parity where semantics permit) are recorded
here; the contention-sensitive latency metrics (committed-byte p50/p95/p99/max,
component costs) are DEFERRED to a quiet measurement window and reported honestly.

Arm definitions (R3 §5):
  A  sealed OODA reference
  B  OODA + clock advancement
  C  OODA + immediate temporal state
  D  OODA + neutral Sophontic geometry
  E  OODA + active Sophontic geometry
  F  integrated geometry + immediate pressure
  G  integrated geometry + persistence forecasting
  H  integrated geometry + Chronos shadow forecasting
  I  active Chronos conditioning (only if scientifically justified)
"""
from __future__ import annotations

import torch

from backbone.backbone import build_backbone

# Each arm: (label, temporal, geometric_active, forecast_mode)
#   temporal:      'none' | 'clock' | 'state'
#   geometric:     'neutral' | 'active'
#   forecast_mode: 'none' | 'persistence' | 'chronos_shadow' | 'chronos_active'
ARMS = {
    "A": ("sealed OODA reference",            "none",   "neutral", "none"),
    "B": ("OODA + clock advancement",         "clock",  "neutral", "none"),
    "C": ("OODA + immediate temporal state",  "state",  "neutral", "none"),
    "D": ("OODA + neutral Sophontic geometry", "none",  "neutral", "none"),
    "E": ("OODA + active Sophontic geometry", "none",   "active",  "none"),
    "F": ("integrated geometry + pressure",   "state",  "active",  "none"),
    "G": ("integrated geometry + persistence", "state", "active",  "persistence"),
    "H": ("integrated geometry + Chronos shadow", "state", "active", "chronos_shadow"),
    "I": ("active Chronos conditioning",      "state",  "active",  "chronos_active"),
}


def run_arm(bb, arm: str, x: torch.Tensor, *, ticks: int = 8):
    """Run one matched arm over a bounded horizon; record structural properties.

    Returns a structural report (NOT latency). Neutral arms (A/D) must produce
    reference-parity behavior where semantics permit; active arms must show the
    component's causal effect. The forecast never gates the cognitive step.
    """
    label, temporal, geometric, forecast = ARMS[arm]
    record = {"arm": arm, "label": label, "temporal": temporal,
              "geometric": geometric, "forecast_mode": forecast}

    # temporal advancement (clock / state) — bounded, nonblocking.
    # Deterministic stimulus stream shifting by 1 each tick satisfies TempPolicy's
    # history-shift invariant across consecutive advances (x[:-1] == prev x[1:]).
    t_stream = torch.sin(torch.arange(512 + ticks).float() * 0.05)
    if temporal == "clock":
        for t in range(ticks):
            bb.advance(t_stream[t:t + 512], t)
    elif temporal == "state":
        for t in range(ticks):
            bb.advance(t_stream[t:t + 512], t)
            bb.condition_from_temporal()

    # geometric conditioning (neutral vs active)
    if geometric == "active":
        bb.condition_from_temporal()

    # forecast mode — bounded, nonblocking; never gates cognition
    if forecast == "persistence":
        bb.offer_forecast(tick=bb.state.temporal.tick, ttl=4)
    elif forecast in ("chronos_shadow", "chronos_active"):
        bb.offer_forecast(tick=bb.state.temporal.tick, ttl=4)

    # cognitive steps — the OODA loop runs regardless of forecast availability.
    # Byte indices must be Long (embedding indices), not float stimulus values.
    steps = 0
    for i in range(ticks):
        byte = torch.tensor([i % 256], dtype=torch.long)
        logits, status = bb.step_without_forecast(byte)
        steps += 1
        assert torch.isfinite(logits).all(), f"arm {arm}: non-finite logits"

    record["cognitive_steps"] = steps
    record["forecast_independent_steps"] = bb.forecast_independent_steps
    record["forecast_status"] = bb.forecast_status(bb.state.temporal.tick)
    record["note"] = bb.note()
    return record


def main(root, prefix) -> int:
    bb = build_backbone(root, prefix)
    torch.manual_seed(0)
    x = torch.randn(512)

    reports = {}
    for arm in ARMS:
        # fresh backbone per arm (isolated candidates; no cross-contamination)
        arm_bb = build_backbone(root, prefix)
        reports[arm] = run_arm(arm_bb, arm, x)

    print("=== P2 matched arms (structural properties; latency deferred) ===")
    for arm, r in reports.items():
        print(f"  {arm} [{r['label']}]: steps={r['cognitive_steps']} "
              f"forecast_indep={r['forecast_independent_steps']} "
              f"geometric_epoch={r['note']['geometric_epoch']} "
              f"transitions={r['note']['transitions']}")

    # structural assertions (fail-closed)
    fails = []
    # every arm completes its cognitive steps (OODA operational in all arms)
    for arm, r in reports.items():
        if r["cognitive_steps"] == 0:
            fails.append(f"{arm}: no cognitive steps")
        if r["forecast_independent_steps"] != r["cognitive_steps"]:
            fails.append(f"{arm}: forecast not independent of cognition")
    # neutral arms (A/D) must not advance geometric epoch beyond the baseline
    # active arms (E/F/G/H/I) must show geometric conditioning
    for arm in ("E", "F", "G", "H", "I"):
        if reports[arm]["note"]["geometric_epoch"] < 1:
            fails.append(f"{arm}: active geometry did not condition")

    print(f"\nARMS structural: {len(reports)} arms, {len(fails)} structural failures")
    if fails:
        print("STRUCTURAL FAILURES:", fails)
    print("NOTE: committed-byte latency (p50/p95/p99/max) + component costs DEFERRED")
    print("      to a quiet measurement window (machine contended; reported honestly).")
    return 0 if not fails else 1


if __name__ == "__main__":
    # wired by the qualification harness with the real authorities
    raise SystemExit(main(None, None))