# ELPIS PyTorch Development Authority

## Mission

Continue the existing Elpis unified cognitive backbone.
Do not independently reinvent the architecture.

The objective is a single jointly trainable PyTorch
model whose learned parameters harness the established
cognitive substrates.

## Source authority

- src/elpis_torch: original PyTorch backbone.
- Tower: modular neural architecture.
- OODA: cognitive runtime interfaces.
- OODA/Hermes: mechanically qualified OODA lineage.
- UCB: existing unified cognitive backbone.
- reference/HARP_R11B: resident HARP reference.
- reference/TBCC_R10F1C: temporal research reference.
- PROVENANCE.json: source conservation manifest.

UCB contains pinned dependency copies. Preserve them
until equivalence and relocation have been demonstrated.

## Architectural invariants

1. Observe = HARP.
2. Orient = ERSA.
3. Decide = APRA.
4. Act = Decode.
5. Preserve Boyd's orientation-centered OODA topology.
6. Schedule according to actual dependencies.
7. Do not impose global OODA phase barriers.
8. Full HARP prefill is initial context admission only.
9. Preserve resident context across byte predictions.
10. APRA performs recurrent latent refinement.
11. Sophontic geometry supplies geometric operators.
12. TBCC modulates geometry, not execution admission.
13. TBCC must not block byte-to-byte prediction.
14. Prefer learnable MoE substrates.
15. Maintain one model-owned parameter hierarchy.
16. Preserve gradient continuity where intended.
17. Do not weaken existing qualification contracts.

## Development sequence

R1: Dependency and relocation closure.
R2: Unified backbone mechanical closure.
R3: Parameter ownership and gradient qualification.
R4: Expert bank and learnable MoE integration.
R5: Controlled cognitive fine-tuning.
R6: Hardware and performance qualification.

Do not commence expensive training before R1-R4 pass.

## Qualification

Use existing standalone qualification runners.
Preserve existing tests and their acceptance thresholds.

Distinguish mechanical qualification, numerical parity,
cognitive utility and hardware performance.

Do not claim production qualification from synthetic
tests or CPU-only execution.

This tree has its own CI (`CI.md`). Run `qualification/run_ci.py --profile fast` while
implementing and `--profile regression` before delivery; `experimental` for the capability
under investigation; `extended` when historical contracts are affected. PyTorch-only work
does not run the surrounding repository's regression.

## Performance objectives

- Resident HARP context.
- Bounded Observe reentry for new external input.
- Sub-second Observe publication.
- Target sub-millisecond complete byte readout.
- Avoid synchronous TBCC latency on the decode path.
- No repeated full-context prefill during generation.

## Development environment

Target Python 3.11 and PyTorch >=2.8 for integrated work.

Deployment target:
NVIDIA RTX PRO 4000 Blackwell, 24 GB VRAM.

CPU development and reduced-scale qualification are
permitted, but do not imply Blackwell qualification.

## Reporting

Every phase must return a compact SEND BACK receipt:

PHASE
STATUS
SOURCE_CONSERVATION
CHANGED_FILES
QUALIFICATION_GATES
PASS_COUNT
FAIL_COUNT
BLOCKERS
PARAMETER_COUNT
TRAINABLE_PARAMETER_COUNT
LATENCY_METRICS (where applicable)
COMMIT_SHA
NEXT_PHASE

Preserve full evidence separately.
Do not publish model weights or datasets.

