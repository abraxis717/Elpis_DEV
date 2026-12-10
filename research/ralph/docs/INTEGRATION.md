# RALPH and the Elpis PyTorch Tower (R9E): shadow coupling and its qualification

Modules: `ralph.integration.tower_contract` (the read-only observation contract) and
`ralph.integration.tower_shadow` (shadow observer, neural-score boundary). Tests:
`tests/integration/` (BN-C17 to BN-C20 and the import/call boundaries). Measurements:
`qualification/r9e_cost_scaling.py`. Ledger references (§) are to [`MECHANISM_LEDGER.md`](MECHANISM_LEDGER.md).

R9F, the bounded opt-in active coupling (RALPH retrieves typed evidence through `Session.select`), is documented
separately in [`ACTIVE.md`](ACTIVE.md).

## 1. Ownership and direction of dependence

* The Tower never imports RALPH: no module under `research/pytorch/src/elpis_tower` names `ralph`
  (checked by AST over every Tower module). `smoke_r3.py` imports every Tower submodule, so a Tower-side
  interface module would have had to stand alone.
* **No file under `research/pytorch` was added or changed.** `research/pytorch/SOURCE_SHA256.json` lists
  every Tower source file and is itself pinned in `research/PYTORCH_RALPH_SHA256.txt`, so the optional
  `elpis_tower/interfaces/ralph_contract.py` was not created. The contract lives on the RALPH side.
* RALPH never imports torch or the Tower either: `ralph.integration` reaches a Session only through the
  object a host passes in (duck typing), and copies what it reads into plain Python. Importing the whole
  RALPH stack loads neither torch, `elpis_tower` nor numpy (numpy appears only in the float64 backend).
* The coupling is opt-in. The baseline Tower runs with RALPH absent from the path; RALPH runs without
  the Tower. There are no circular imports and no `sys.path` changes; the parity probe receives its
  search path from an explicit `PYTHONPATH`.

## 2. The observation contract

After a Session cycle has returned (`_in_cycle` false), the contract reads attributes only:
`session.trace` (path, steps, termination, proof status, commitment), `session.pred`, the clock
(`raw.position`, `raw.oldest`, `s.position`, `evidence_end`, `roles`) and `session.rev`, the model
revision tuple the Session took at construction (§2.13). Each record carries the SHA-256 of that tuple
(`model_binding`). The tuple holds object ids and storage pointers, so the binding is an identity
within one process. A hash establishes identity, not correctness.

It never calls a Session method (not even `check()`, which counts revision checks), never reads
`session.query` (part of the reuse authority, §2.12), never assigns a Session attribute and never
supplies the APRA `control` callback, which stays reserved for `LiveCommit.observe` (§2.2, §2.5). An AST
test enforces these rules, and the unit tests use a fake Session on which every method and `query` is a trap.
Closed sessions, observation inside a cycle and invalidated traces (after a scroll) are refused with
`ContractViolation`; so is a clock that moves while the observer reads. Neural scores
(`support_logits`, `stop_logits`) are copied with the status `UNCERTIFIED_NEURAL_SCORE`.
`proof_status` and `commitment` are copied as text: they are the Tower's proof-kernel commitment, and a
BunnyNet certificate is a different object; no mapping between them exists.

`ShadowObserver(limit)` keeps at most `limit` records (older ones are dropped and counted). It has no
parameters and registers nothing: the host decides when to call it, so no per-token Python verifier is
imposed on the Tower.

## 3. Neural scores are not statistical evidence (BN-C18)

`score_evidence(record, calibration, block_id)` turns one Tower score into a BunnyNet `EvidenceBlock`
only under a declared `ScoreCalibration`: z = scale · score + offset is declared to read a given design
row with a given noise variance and a bounded systematic perturbation (`BiasModel`), each with a
written justification. Then the status is `CALIBRATED_BY_DECLARATION`. The block is not ingested
anywhere; the caller decides whether to propose it to a governor.

* No calibration, or anything other than a `ScoreCalibration` in its place (`True`, `"CALIBRATED"`,
  `"VERIFIED_EXPLICIT"`, a dict with `verified=True`, a digest of the score, a `BlockProvenance`, a
  `BiasModel`), is refused with `UNCERTIFIED_EVIDENCE`. There is no Boolean certification field.
* A calibration cannot be CLEAN: a `BiasModel` is required, and BunnyNet then needs the declared
  assumption `BOUNDED_SYSTEMATIC_PERTURBATION`. The declared bias enters the admission radius
  exactly: in the unit test the radius is 3/2 with the declared bias 1/2 and 1 for the same numbers
  declared clean.
* The score's float value is converted exactly (`Fraction(float)`), never rounded.
* Every neural block's source id starts with `neural:`, so all neural-derived evidence can be revoked
  by source.
* **Miscalibration is not detected.** A stop-head logit submitted with an overconfident declaration
  (variance 1/100, bias radius 1/100) is admitted by BunnyNet, and the admitted claim is false in the
  test's world (estimate 2, truth 0, radius about 0.21). BunnyNet's guarantee is conditional on the
  declaration, which RALPH does not test against data. Revoking `neural:…` restores the previous state
  (the target becomes `NONIDENTIFIABLE_CERTIFIED` again). The boundary is enforced in the adapter only:
  a caller who builds an `EvidenceBlock` directly can mislabel anything.

## 4. Disabled-path parity (BN-C17)

`tests/integration/tower_parity_probe.py` runs in a fresh process per mode, with the same seeds:

| Mode | RALPH | Observer |
|---|---|---|
| `baseline` | never imported (asserted from `sys.modules` at the end) | none |
| Tower only | not even on `PYTHONPATH` | none |
| `disabled` | every RALPH layer imported before the Tower is built (20 modules) | none |
| `shadow` | imported | copies every cycle, then RALPH deliberates (one exact plan, one assessment) |
| `shadow_sparse` | imported | first and last cycle of each session only |

The Tower is a `DENSE_ACTIVE` hybrid Tower (dim 16, 1 layer, 299,717 parameters, seed 3) with random
weights. The probe digests what the Tower owns: parameter names and tensors, `state_dict` keys and
tensors, and for every Session cycle the logits, prediction, full trace (every step tensor), ERSA
cells, tails and position, the clock, roles and Session counters. It also digests the HARP `select`
result, seal and scroll, typed commitments, one joint training step (`forward_episode` and `loss`:
loss, 68 gradient tensors, updated parameters), the `torch.save` checkpoint bytes, and the
process-independent part of the model revision.

Sessions: the smoke-test session (instruction prefix, decode, tool input, select, seal, scroll, user
input, close); two typed-snapshot sessions (`Key ABCDE color: ` over a three-record archive); a session
with `ReusePolicy(stride=2)` and `StopPolicy(min_hops=1, threshold=0.55)` (four decodes, alternating
`REUSED_LATENT`); and three sessions with 1, 3 and 8 hops (§5). The typed fixture uses Tower seed 1,
**selected by a search over seeds 0 to 11** because its random weights happen to follow the
root-to-terminal chain and point at the witness. LiveCommit then stops APRA (`CONTROL_STOP`) after two of
three hops and the Session reports `VERIFIED_COMMIT` / `VERIFIED_EXPLICIT`. Seed 3 on the same fixture
ends `HOP_BUDGET` / `UNVERIFIED` (`OBJECTIVE_PATH_MISMATCH`). This covers both commitment branches; it is
path coverage, not competence.

Measured: the combined Tower digest is `a4fb643fe843d0b0e498483a44092a6cb776fe6607d6f96a484582123ccbe174`
in all five modes (checkpoint SHA-256 `facb770fbcf18946…`). Sensitivity: an observer that calls
`Session.check()` once per observation, or adds 10⁻³ in place to an ERSA cell, changes exactly the five
session digests and nothing else. Parameter delta: 0.

## 5. External clock invariance (BN-C19)

Internal reasoning actions must not advance the external token clock.

* **Tower-internal reasoning.** The same inputs with 1, 3 and 8 APRA hops on a 12-page archive give
  paths of 1, 3 and 8 hops per cycle and **identical** clocks: (raw position, recurrent position) =
  (393, 41), (394, 42), (426, 74), (435, 83) after prefill, one decode, 32 tool tokens and 9 user tokens.
  The R72 `UnifiedTower.reason` path writes ERSA cells without advancing `s.position`; its published port
  probe asserts that (§2.14) and is re-run unchanged.
* **RALPH-internal reasoning.** In shadow mode, after every observed cycle RALPH plans exactly (S3,
  17/20, 6 nodes) and runs one BunnyNet assessment: 25 deliberations, 0 clock moves, and the Tower
  digest equal to the baseline.
* **Observation.** Each observation compares the clock before and after reading; the clock sequences of
  all modes are identical.
* RALPH has no action that writes tokens: the contract calls no Session method. The only acquisition
  action it may take inside a Session is the read-only `Session.select` (R9F). `select` does not
  advance the clock, but it calls `check()` twice, which increments the diagnostic counter
  `revision_checks` (§2.6).

## 6. Cost and scaling (BN-C20)

Reproduce with `PYTHONPATH=src:../pytorch/src python -B qualification/r9e_cost_scaling.py --markdown`
(measured output: [`receipts/r9e_cost_scaling.json`](receipts/r9e_cost_scaling.json)). Single run, CPU,
one thread; times are medians and machine-dependent; transient memory is the tracemalloc peak of Python
allocations in one call (torch's allocator is not traced). The deterministic size and cost properties
are pinned by `test_bn_c20_cost_scaling.py`; timings are never asserted.

#### Exact state (one partition, clean scalar blocks)

| d | blocks n | state bytes | core scalars | core max bits | assess ops | assess ms | assess peak KiB | add ms |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 589 | 3 | 1 | 10 | 0.058 | 3.2 | 0.667 |
| 1 | 8 | 833 | 3 | 9 | 18 | 0.094 | 4.4 | 0.528 |
| 1 | 64 | 2853 | 3 | 17 | 18 | 0.068 | 3.8 | 0.858 |
| 2 | 1 | 621 | 6 | 1 | 47 | 0.058 | 4.0 | 0.326 |
| 2 | 8 | 870 | 6 | 9 | 86 | 0.117 | 5.4 | 0.353 |
| 2 | 64 | 2895 | 6 | 17 | 86 | 0.122 | 4.6 | 0.671 |
| 4 | 1 | 733 | 15 | 3 | 328 | 0.195 | 6.9 | 0.42 |
| 4 | 8 | 995 | 15 | 9 | 516 | 0.33 | 7.8 | 0.45 |
| 4 | 64 | 3039 | 15 | 17 | 516 | 0.364 | 7.4 | 0.766 |
| 8 | 1 | 1167 | 45 | 4 | 2388 | 0.973 | 17.5 | 0.676 |
| 8 | 8 | 1472 | 45 | 9 | 3560 | 1.624 | 19.9 | 0.723 |
| 8 | 64 | 3547 | 45 | 17 | 3560 | 1.82 | 19.3 | 1.019 |

#### Partition growth and merging (d = 2, two bias-bounded blocks per partition)

| partitions | state bytes | core scalars | assess ops | assess ms | radius | merged bytes | merged core | merged radius | sources no longer revocable |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 860 | 6 | 94 | 0.111 | 2.9284 | 860 | 6 | 2.9284 | 0 |
| 2 | 1236 | 12 | 114 | 0.129 | 2.1000 | 1138 | 6 | 2.1000 | 2 |
| 4 | 1991 | 24 | 154 | 0.177 | 1.5142 | 1696 | 6 | 1.5142 | 4 |
| 8 | 3503 | 48 | 234 | 0.245 | 1.1000 | 2810 | 6 | 1.1000 | 8 |
| 16 | 6586 | 96 | 394 | 0.39 | 0.8071 | 5080 | 6 | 0.8071 | 16 |

#### Float64 square-root state

| d | rows n | bytes | add µs | estimate µs |
|---|---|---|---|---|
| 2 | 1 | 72 | 186.56 | 20.83 |
| 2 | 64 | 72 | 14.77 | 24.45 |
| 2 | 1024 | 72 | 14.12 | 26.0 |
| 8 | 1 | 648 | 48.46 | 22.61 |
| 8 | 64 | 648 | 17.44 | 32.74 |
| 8 | 1024 | 648 | 16.62 | 34.95 |
| 32 | 1 | 8712 | 53.64 | 32.65 |
| 32 | 64 | 8712 | 27.69 | 138.44 |
| 32 | 1024 | 8712 | 27.89 | 153.54 |

#### Controller (exact plan versus one-step lookahead)

| candidates | status | exact nodes | exact ms | exact peak KiB | value | one-step nodes | one-step value |
|---|---|---|---|---|---|---|---|
| 1 | PLANNED | 1 | 0.42 | 23.3 | 0 | 1 | 0 |
| 2 | PLANNED | 5 | 0.79 | 35.0 | 143/200 | 3 | 0 |
| 3 | PLANNED | 11 | 1.58 | 35.2 | 24/25 | 4 | 0 |
| 4 | PLANNED | 35 | 3.48 | 62.2 | 24/25 | 6 | 0 |
| 5 | PLANNED | 71 | 7.29 | 114.9 | 24/25 | 7 | 0 |
| 6 | PLANNED | 215 | 17.16 | 232.7 | 24/25 | 9 | 0 |
| 7 | PLANNED | 431 | 36.22 | 469.7 | 24/25 | 10 | 0 |
| 8 | PLANNED | 1295 | 90.35 | 1034.0 | 24/25 | 12 | 0 |
| 9 | PLANNED | 2591 | 270.6 | 2197.7 | 24/25 | 13 | 0 |
| 10 | PLANNED | 7775 | 539.68 | 5345.1 | 24/25 | 15 | 0 |
| 11 | PLANNED | 15551 | 1160.34 | 11761.1 | 24/25 | 16 | 0 |
| 12 | RESOURCE_EXHAUSTED at 20001 > 20000 nodes | | | | | | |

#### Shadow observer on the Tower (24 decode cycles per row)

| hops | Tower cycle ms | observe ms | ratio | record bytes (max) | observe peak KiB |
|---|---|---|---|---|---|
| 1 | 4.95 | 0.113 | 0.0228 | 676 | 15.8 |
| 3 | 11.776 | 0.137 | 0.0116 | 1238 | 16.3 |
| 8 | 25.465 | 0.187 | 0.0073 | 2577 | 19.2 |

| limit | observed | retained | dropped | retained bytes |
|---|---|---|---|---|
| 8 | 100 | 8 | 92 | 9860 |
| 64 | 100 | 64 | 36 | 78817 |

Reading the tables:

* **Exact state.** The statistical core (W, c, q) has (d+1)(d+2)/2 scalars whatever the number of
  blocks: 3, 6, 15, 45. The canonical state still grows by about 36 bytes per block, because each
  block's provenance entry is kept for revocation and audit, and the largest numerator or denominator
  grows from 1 to 9 to 17 bits over 1, 8 and 64 blocks in this fixture. So the *statistics* are
  sufficient and constant-size; the *audit trail* is not. Assessment cost depends on d, not on n:
  18, 86, 516 and 3,560 operations, a factor of 4.8 to 6.9 per doubling of d.
* **Partitions.** Each partition adds 6 core scalars (d = 2), about 380 bytes and 20 assessment
  operations. Merging everything into one partition returns the core to 6 scalars at an unchanged
  radius (DIRECTIONS bias terms survive a merge; RHO terms would carry the certified resolution loss),
  but every merged source becomes unrevocable because raw evidence was not retained. The loss is
  reported before commit, and a later `RevokeSource` is refused with `UNSUPPORTED_UNCERTIFIED` (tested).
* **Float64 state.** 8(d+1)² bytes, constant in n; one-row timings include numpy's first-call warm-up.
* **Controller.** From three candidates on, exact planning nodes grow by a factor of about 2 or 3 per
  added candidate: 11 candidates take 15,551 nodes, 1.2 s and 11.5 MiB peak; 12 exceed the
  20,000-node bound, which the controller reports as `RESOURCE_EXHAUSTED`, not as infeasibility. One-step lookahead stays at 16 nodes or fewer
  but is worth 0 here: no single read admits the target, the S3 complementarity lesson at scale.
* **Observer.** 0.11 to 0.19 ms per observation against 5 to 25 ms per Tower decode cycle (0.7 % to
  2.3 %). Records grow with the hop count (676 to 2,577 bytes), and retention is bounded by `limit`.

## 7. Commands

From `research/ralph`:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src python -B -m unittest discover -s tests/integration -p 'test_*.py'
PYTHONPATH=src:../pytorch/src python -B tests/integration/tower_parity_probe.py --mode shadow
```

The parity test starts the probe itself with an explicit `PYTHONPATH` (`src` and `../pytorch/src`; the
Tower-only run gets `../pytorch/src` alone). Without torch it is skipped, and the runner reports skipped tests.

## 8. Claim boundaries

* Parity is exact equality of digests on one small geometry with random weights and synthetic fixtures
  on CPU in fresh processes. It is evidence that the coupling does not perturb the Tower on these paths,
  not a proof for every geometry, device or input. Accelerator determinism was not tested.
* Shadow mode is observation only. Nothing RALPH computes reaches the Tower in R9E. In R9F the only
  thing RALPH sends the Tower is a `select` query ([`ACTIVE.md`](ACTIVE.md)).
* `CALIBRATED_BY_DECLARATION` means declared, not validated. No calibration data exist for these
  random-weight Towers, and none is claimed.
* The model binding identifies a revision inside one process; it does not certify weights.
* BN-C20 numbers describe this implementation on this machine; they are not asymptotic statements.
