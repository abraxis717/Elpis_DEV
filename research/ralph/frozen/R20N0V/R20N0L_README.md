# R20N0L — Frozen Public Root Viability Gate × Role Address Factorial

## Predecessor disposition

R20N0K: 523/523 mechanical PASS, **LEARNED_SYNTHETIC_INFORMATIVE_ADDRESS_UTILITY_NONQUAL** on the consumed prospective bank. Role completion gained +0.011018 mean reward, failing the +0.012 gate. On informative n=16: learned guard 0.323247, role completion 0.446493, public pair heuristic 0.692604. Root READ rate was approximately 0.631944. These figures are prior results, not reused for R20N0L qualification.

## Purpose

Disentangle **premature root EXIT** from **uninformative A/B source address choice** without changing model weights or invoking offline ExactVOI at inference. All interventions use public source attributes and observed state only. R20N0K showed that address-only role completion helps informative n=16, but does not close its pair gap. The new hypothesis is that root stopping and addressing have a nonlinear combined effect.

Four frozen scorer arms plus a public reference are evaluated on identical sampled worlds:

| Arm | Root gate | A/B read address | Remaining READ/EXIT scores |
| --- | --- | --- | --- |
| `learned_guard` | Learned | Learned | Learned |
| `root_gate` | Public viable-pair override of initial EXIT only | Learned best eligible | Learned |
| `role_address` | Learned | R20N0K role-completion heuristic | Learned |
| `joint` | Public viable-pair root override | R20N0K role-completion heuristic | Learned |
| `pair` | Deterministic public best A/B pair test | Public strongest A/B | Public two-read rule |

The public viability criterion is `abs((2 p_A−1)(2 p_B−1)) − cost_A − cost_B > 0.30`, where A and B are the most reliable public sources of each role. It is a **heuristic sufficient to justify a two-read plan only if that plan is actually executed**. It does not prove that forcing a single read under learned continuation is beneficial, nor is it a general action dominance theorem. The joint arm changes only the initial gate and the selected informative address when READ is chosen. Both learned continuations can diverge because evidence differs.

## Scientific guardrails

- Same exact historical R20N0I trained scorer (2,705 parameters, three seeds); six digests must verify before prospective `EVAL_BEGIN`.
- No training or checkpoints; no runtime oracle or hidden-world access by the policy; frozen weights RAM-only.
- All four learned arms use the N-only structural guard. All score/exit functions remain frozen after root override.
- Fresh R20N0L seeds: 6159111, 6259123, 6359137. All R20L and N0A–N0K prospective banks already consumed and must not be reused.
- 14 predeclared families, 96 matched episodes per family and seed; interventions and controls share each hidden world. Pair-wise differences must be clustered at episode/seed level; three-seed descriptive comparisons are not broad significance claims.
- Report root override rate, READ counts, reward, gap vs pair, joint non-additivity, per-family and per-seed metrics. Do not mistake diagnostic heuristic for reliable general READ/EXIT control.
- Promotion requires every condition in `docs/FROZEN_PROTOCOL_R20N0L.json` to hold. Do not edit promotion gates after seeing prospective data.
- Runtime filesystem: only `/dev/shm` extraction and volatile temporary files. `/mnt/primesauce/Downloads` remains transient handoff space. No inference model mutation, host checkpoint, project change, OS service alteration, pip installation, or reboot.

## Execution

Use `bash run_n0l.sh preflight` from a fresh extraction to test mechanics without opening the bank, or `bash run_n0l.sh run` only after preflight, on the same sealed source. Python selected by `ELPIS_PHASE_PYTHON`. The runner prints `=== SEND BACK ===` even on failure, with bank state based on `EVAL_BEGIN`. The ZIP is self-contained; no predecessor mailbox archive is required.
