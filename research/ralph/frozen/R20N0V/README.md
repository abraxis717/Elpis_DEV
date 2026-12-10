# Elpis / RALPH C1 — R20M0H dual-occupancy regret and bounded authority discovery

**Phase:** `R20M0H_DUAL_OCCUPANCY_REGRET_AND_PINNED_AUTHORITY_DISCOVERY_R0`

**Boundary:** pre-prospective, exact synthetic reference + source-recovery admission. No claim of trained policy utility, Elpis native integration, or language-model benefit.

## What is new

R20M0G decomposed regret along **optimal** evidence-acquisition trajectories using `Q^pi` after a single optimal action. R20M0H independently decomposes the same total regret along **the frozen policy's own executed trajectories** using offline `Q*`:

```text
OPTIMAL OCCUPANCY: V*(s)-Vpi(s) = E_[pi*] sum_t [Qpi(st, a*(st)) - Vpi(st)]
POLICY  OCCUPANCY: V*(s)-Vpi(s) = E_[pi ] sum_t [V*(st) - Q*(st, api(st))]
```

These are distinct, exact finite-horizon performance-difference identities. Each has its own state occupancy measure; **do not compare depth buckets as if they covered the same states**. The on-policy contributions are nonnegative at each reachable state. Both formulas compute expected reward **from the current state**, without subtracting sunk costs. Offline exact Bayes calculations never enter the runtime policy.

The controlled mixed-cost fixture has `Vpi=0.420`, `V*=0.580`: R20M0G places 0.160 regret at depth 2 along optimal trajectories; R20M0H places the same 0.160 at depth 1 along the frozen policy's executed trajectories. This is an attribution comparison, not a trained RALPH result.

The second addition is a read-only discovery helper that searches **only** established project roots for the eight SHA-pinned R20L source members or the exact SHA-pinned R20L archive. It does not trust a filename: every admitted byte must match the previously published authority digest. Symlinks, Downloads paths and ancestor traversal are rejected. Directory and entry budgets are hard limited. If exactly one fully authenticated candidate is found, the runner may invoke the existing seed-11 trained mechanical qualification in volatile memory; if none or several are found, it reports HOLD rather than making an arbitrary choice. No persistent source installation is performed.

## Qualification route

Put **only this ZIP** under `/mnt/primesauce/Downloads`. Unzip in a fresh `/dev/shm` directory and run `run.sh`. It checks all R20M0–R20M0G inherited pins, the 223-test suite, both exact-occupancy identities, and the read-only bounded source scan. It reports `=== SEND BACK ===` even on errors.

The runner is foreground-only, single-thread CPU, no pip, no background processes, bounded inference and training, no persistent runtime writes, no checkpoints, no persistent authority mutation. Any native trained controller result is a *mechanical pilot*, not a prospective scientific qualification. The consumed R20L prospective bank is never opened.

Optional explicit authority overrides (only if there is an existing persistent retained source) are `ELPIS_R20L_SOURCE_TREE` or `ELPIS_R20L_ARCHIVE`; do not point them into Downloads. The normal run needs neither.

## Scientific boundaries

- The source code of the frozen R20L trainer is **not embedded**; the assistant could not retrieve its bytes. The native route is conditional and independently verified on Ouroboros.
- `R20M0H` does **not** qualify trained R20J/R20L scorer hashes or policy return.
- Exact `Q*` is only an offline reference and must never silently become an inference-time oracle.
- The six-source exact evaluator is not a replacement for learned 16-source read selection.
- If no source authority is found, the output is still a valid *mechanical exact-reference* qualification, not learned-policy progress.

**Next scientific milestone:** frozen trained read-Q calibration on a fresh, preregistered diagnostic bank, after authentic R20L source and trained-weight lineage have been admitted.
