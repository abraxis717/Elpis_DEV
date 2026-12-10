# R9A mechanism ledger: Tower, RALPH and BunnyNet

This ledger is grounded in the published sources at the base commit
`839835a0230b3f7f73924d24d96b91b158f520c5`, which contains the publication commit
`67bdd4cfef75395a51fab46cd0609245ee2c266d`. Paths are relative to `research/pytorch/src/elpis_tower/`
unless they start with `research/`. Each claim names the symbol it rests on. Nothing in
this ledger describes intended behavior that the code does not implement.

The hybrid `Tower` (`architectures/hybrid/tower.py`) is the canonical Tower. The R72
`UnifiedTower` (`architectures/experimental/r72/unified.py`) is a separate experimental
architecture. It is listed here for clock and state semantics only; it is neither merged
with nor promoted to the hybrid Tower.

## 1. System boundaries

| System | Owns | Does not own |
|---|---|---|
| Elpis PyTorch Tower | Neural representation, retrieval index (HARP), neural recurrence (ERSA), token context and sequence (runtime `Session`), typed symbolic commitment (`LiveCommit` + `ProofKernel`) | Statistical inference state, acquisition policy |
| RALPH (`research/ralph/src/ralph/`) | Bounded deliberative control: acquire, revise, continue, stop, abstain | Any neural parameter, the Tower's context, index or recurrence |
| BunnyNet (`research/ralph/src/ralph/bunnynet/`) | Exact inference state (W, c, q per provenance partition), identifiability, estimators, bounds, revision dispositions, transactional certificates | Neural scores (they enter only through an explicit, refusing adapter) |

There is one neural backbone (the Tower). RALPH and BunnyNet add no learned parameters.

## 2. Tower mechanisms

Abbreviations: **I/O**: input/output contract. **State**: the kind of state and who mutates it. **Clock**: whether the token position advances. **Grad**: differentiability. **Qual**: the published qualification that exercises it. **Rel**: relevance to RALPH and BunnyNet. **Incompat.**: constraints an integration must respect.

### 2.1 `Tower.interpret` / `Tower.refine` (`architectures/hybrid/tower.py:63,67`)
- **I/O**: `interpret(z, provider, position, *, hops=4, control=None, stop_policy=None) -> (readout(z'), trace)`;
  `refine` returns `(z', trace)` by calling `self.interpretation(z, self.embed, provider, position, hops, soft=torch.is_grad_enabled(), control, stop_policy)`.
- **State**: stateless with respect to the context. Reads candidates through `provider`.
- **Clock**: does not advance. `Session._interpret` asserts `before == self._stamp()` ("APRA mutated context").
- **Grad**: soft (differentiable) mode exactly when gradients are enabled; hard mode otherwise.
- **Qual**: `qualification/integration/smoke_r3.py`, `smoke_r4.py`, `smoke_r5.py`.
- **Rel**: its `trace` is the observable that a RALPH shadow observer may copy (R9E).
- **Incompat.**: see 2.2 for `control`.

### 2.2 `Interpretation.forward` (`components/apra/__init__.py:104`)
- **I/O**: validates `z.shape == (1, 1, dim)`, `1 <= hops <= MAX_REASONING_HOPS (64)`, and `soft == torch.is_grad_enabled()`.
  It refuses `control` in soft mode and refuses `stop_policy` unless the call is frozen and in eval mode with `min_hops <= hops`.
  Returns `(z, dict(path, steps, termination, proof_status='UNVERIFIED'))`. Each step holds
  `candidate_ids, coarse_logits, path_logits, span_weights, support_logits, stop_logits, selected`, plus retrieval
  diagnostics in gradient mode.
- **Termination**: `CONTROL_STOP` (the `control(trace)` callback returned True), `LEARNED_STOP`
  (`StopPolicy.stops`, only without `control`), `HOP_BUDGET`, or `CANDIDATES_EXHAUSTED`.
- **State**: none persistent. `visited` and `seed` are local to the call. The candidate seed consists of owned bytes, never labels.
- **Rel**: `support_logits` and `stop_logits` are neural scores. They are not calibrated probabilities and not statistical evidence.
- **Incompat.**: the `control` callback is reserved for typed verification. `Session._interpret` wires it only to
  `LiveCommit.observe` when a typed snapshot exists. Any `CONTROL_STOP` must then carry `VERIFIED_EXPLICIT`, or the session
  raises "unverified stop". **RALPH must never be passed as `control`.**

### 2.3 `StopPolicy` (`components/apra/__init__.py:19`)
- **I/O**: `min_hops` is an int in `[1, 64]`; `threshold` lies in `(0.5, 1]`. `stops(logits, depth)` checks the softmax of a finite 2-logit vector.
- **Semantics**: the docstring reads "Explicit inference-only experimental policy; not a truth or proof gate".
- **Rel**: RALPH's stop and abstain decisions are separate and never feed or replace `StopPolicy`.

### 2.4 `Session._interpret` (`runtime/session.py:95`)
- **I/O**: builds `LiveCommit(self)`. `control = commit_gate.observe` only if `commit_gate.snapshot is not None`.
  With `reuse_policy` it calls `refine`, takes the readout, and may install a `ReasoningCarry`.
  Records `trace['commitment']`. Converts `CONTROL_STOP` with `VERIFIED_EXPLICIT` into `termination='VERIFIED_COMMIT'`, `proof_status='VERIFIED_EXPLICIT'`.
- **State**: mutates only Session-owned fields (`commit_gate`, `carry`, `reasoning_refreshes`, `_committed`). Re-entrancy is guarded by `_in_cycle`.
- **Clock**: does not advance (stamp check). Prediction is exposed through `Session.trace` after ingest.
- **Rel**: R9E observes `session.trace` after the Session finishes its own cycle, so the observer runs outside the cycle.

### 2.5 `LiveCommit.verify` / `LiveCommit.observe` (`components/commitment/__init__.py:32,63`)
- **I/O**: checks the live stamp (`_check`, `STALE_LIVE_COMMIT`), candidate sets, physical bytes (`LIVE_SOURCE_MISMATCH`)
  and the pointer span. It builds a certificate through `Snapshot.certificate` (`interfaces/snapshot_contract.py:66`) and
  checks it with `ProofKernel` (`components/proof_kernel/__init__.py:10`). Returns `VERIFIED_EXPLICIT`, `VERIFIED_WEAK` or a typed failure.
  `observe` returns True only for `VERIFIED_EXPLICIT`.
- **Grad**: none (integer and boolean).
- **Rel**: this is a symbolic proof-kernel certificate over typed records. **A BunnyNet certificate (statistical admission
  under declared assumptions) is a different object. No mapping exists between the two, and none is introduced.**

### 2.6 `Session.select` (`runtime/session.py:189`)
- **I/O**: takes a query of 3 to 256 tokens. Returns `(ids, visits, records)` from the HARP trigram index
  (`components/harp/__init__.py:36`, `select_regions:67`), at most `LIMIT = 32` records of `PAGE = 32` tokens
  (`interfaces/candidates.py`).
- **State / Clock**: read-only with respect to the context. It asserts `before == self._stamp()` ("read-only context") and
  does not advance the clock. It calls `check()` twice, and `check()` increments the diagnostic counter `revision_checks`.
- **Rel**: the one permitted acquisition action for RALPH inside a Tower session (R9F). It reads owned bytes and never mutates context.
- **Records**: each record is `(address, tokens[max(origin, address - 2) : min(address + 32, position)])`, so two tokens of
  left context, clipped at the origin. HARP also scores the unsealed tail (the active user turn), so records can lie
  outside the archived evidence `[raw.oldest, evidence_end)`. R9F's `TowerRetriever` refuses those records and any
  incomplete page; in the R9F matrix this was the typed query's own tail page, 5 to 6 records per policy over 150 tasks.

### 2.7 HARP `Index` (`components/harp/__init__.py:7`)
- **I/O**: `append(x, initial=False)` maintains trigram postings. `select(query, tail, oldest, ...)` ranks regions.
- **State**: owned by the Session (`session.index`). RALPH never calls `append`.
- **Grad**: none.

### 2.8 Addressing (`components/addressing/__init__.py:18,57`)
- `Addressing` scores pages (`encode_pages`, `score`). `AddressProvider(model, archive, query, read, lexical, ...)` is
  `latent_aware`, exposes `prior` and `semantic_trace`, and splits its budget half lexical, half semantic.
- **Grad**: the scores are differentiable; the selection is exact top-k (`components/exact_selection/__init__.py:7`, `exact_topk`) and not differentiable.
- **Rel**: neural relevance scores. They are uncertified for BunnyNet.

### 2.9 HQR (`components/hqr/core/{attention,rollout,transition}.py`)
- Conditional attention and address projection inside `Interpretation._hop`. Differentiable. No persistent state.

### 2.10 ERSA (`components/ersa/block.py`, `components/ersa/kernel.py`)
- `State(m, batch)` holds `cells`, `tails` and `position`. `delta_step(state, key, value, retain=..., ...)` is the recurrence. `ERSACells` is the
  compiled-cell variant.
- **Clock**: `LanguagePath.encode` (`architectures/language.py:26`) advances `s.position += x.shape[1]`.
- **Ownership**: ERSA owns neural recurrence. BunnyNet keeps no neural state, and the two states never alias.

### 2.11 Evidence and history (`components/memory/history.py`)
- `TokenHistory` (ring buffer with `EvictedError`) and `BlockIndex`. The Session uses `raw.read`, `raw.position` and `raw.oldest`.

### 2.12 Reuse (`components/reuse/__init__.py`)
- `ReusePolicy.refresh(age, byte)`. `ReasoningCarry(delta, path, position, authority).predict(m, z)`. The authority tuple
  (`Session._reuse_authority`) includes `id(query)`, `query.data_ptr()` and `query._version`.
- **Incompat.**: an observer must not touch `session.query`, or reuse authority changes.

### 2.13 Runtime snapshot and revision
- `interfaces/snapshot_contract.py` (`Snapshot`, `certificate`, `resolve`). `runtime/revision.py:model_revision(model)`
  gives a model identity tuple. R9E binds each shadow record to the SHA-256 of `session.rev`, the tuple the Session took
  at construction. The tuple holds object ids and storage pointers: an identity within one process, not a weight certificate.

### 2.14 R72 `UnifiedTower` (`architectures/experimental/r72/unified.py:21`)
- `reason(z, s, bank, hops, *, write=True, ..., commit=True, ...)` writes ERSA cells (`ReasoningState`) **without
  advancing `s.position`**. The R72 port smoke probe asserts `s.position == 4`. `enroll(pages, valid)` builds the bank.
- 623,100 parameters, 196 tensor digests, 39 gradient tensors (`qualification/integration/smoke_r72_port.py`).
- **Distinct** from the hybrid Tower. Not used by RALPH integration.

## 3. RALPH phases AE–AP (`research/ralph/phases/r20n0ae` … `r20n0ap`)

All of these phases study **discrete, finite-state Bayesian decision problems** (enumerated world states,
binary truths, finite source-dependency hypotheses and reward tables). BunnyNet studies **continuous
linear-Gaussian models** with exact rational sufficient statistics. The two are not conflated: no phase
result is reused as a BunnyNet claim, and no BunnyNet bound is presented as a phase result.

| Phase | Module | Semantics (from source and `protocol.json`) |
|---|---|---|
| AE | `n0ae_correlated_reference.py` | Exact posterior over world states with correlated sources (C2a). Terminal rewards +1, −1, UNKNOWN 0.30. `exact_plan` dynamic programming with a node budget. |
| AF | `n0af_c2a_misspecification_audit.py` | Value lost when the correlation model is misspecified (grouped exact versus marginal naive). |
| AG | `n0ag_latent_partition_reference.py` | Finite `DependencyHypothesis` partitions with a prior; joint posterior over the partition and the world. Exact plan. |
| AH | `n0ah_latent_dependency_value_audit.py` | Value of updating beliefs over the latent partition. |
| AI | `n0ai_identifiability_audit.py` | Information planner (entropy reduction over H) versus value planner (expected reward); identifiability ceiling. |
| AJ | `n0aj_calibration_anchor_reference.py` | Calibration probes with known +1 truth (`AnchoredScene`, `anchor_likelihood`); exact plan. |
| AK | `n0ak_calibration_value_diagnostic.py` | Value of optional calibration reads after probe cost. |
| AL | `n0al_probe_frontier.py` | Cost and quality frontier: explicit probe price versus read-slot opportunity cost. |
| AM | `n0am_task_relevance.py` | I(Y;Z), I(H;Z), immediate EVSI; synergy between two probes. |
| AN | `n0an_probe_value_attribution.py` | `limited_plan` with a probe budget; decision value versus information. |
| AO | `n0ao_probe_complementarity_audit.py` | Expected reward from allowing a second calibration read after the first (complementarity). |
| AP | `n0ap_native_seam_survey.py` | Read-only filesystem census. No authenticated R20L parent was found. |

**The shared operator**, used by AE/AG/AJ `exact_plan` and AN `limited_plan`, is the finite-horizon Bellman recursion

    Q(a | b) = -C(a) + sum_o P(o | b, a) V(b (+) o),     V(b) = max( terminal(b), max_a Q(a | b) ).

R9D factors this recursion once (`research/ralph/src/ralph/decision.py`). It is tested differentially against the
frozen AE, AG and AJ implementations through duck-typed adapters that live in the tests and run in a subprocess with
an explicit `PYTHONPATH` (`tests/controller/phase_differential_check.py`). The core package never imports phase
modules.

Discrete versus continuous lessons carried over (as hypotheses to test, not as results):
most informative ≠ most task-relevant (AI/AM); calibration anchors can beat correlated observations (AJ/AK);
complementarity (AO); abstention can beat an unsupported commitment (AE terminal UNKNOWN). BN-C16 re-tests each in the
linear-Gaussian setting.

## 4. Integration constraints derived from this ledger

1. RALPH is never passed as the APRA `control` callback (2.2, 2.5).
2. Shadow observation reads `Session.trace` after the Session cycle returns. It copies tensors to plain Python and never holds references (2.4, 2.12).
3. The only active acquisition action inside a Session is `Session.select`, which is read-only with respect to the context and
   does not advance the clock; it does increment `revision_checks` (2.6).
4. Neural scores (2.2, 2.8) reach BunnyNet only through an explicit adapter, which marks them uncertified unless a
   declared calibration exists. Without one, BunnyNet refuses them (BN-C18).
5. No module under `elpis_tower` imports `ralph`. `smoke_r3.py` imports every `elpis_tower` submodule
   (`pkgutil.walk_packages`), so any interface module there must stand alone.
6. Disabled-path invariance covers parameters, names, `state_dict` keys, outputs, gradients, recurrent states, the clock,
   commitment semantics and checkpoints (BN-C17).
7. `research/pytorch/SOURCE_SHA256.json` pins every Tower source file and is itself pinned in
   `research/PYTORCH_RALPH_SHA256.txt`. R9E therefore adds no Tower-side module: the observation contract is RALPH-side
   and duck-typed (`research/ralph/src/ralph/integration/tower_contract.py`), and an observer must not call `check()`
   either, because that changes `revision_checks`. Results: [`INTEGRATION.md`](INTEGRATION.md).
8. R9F enables item 3 and nothing else: `ralph.integration.tower_active.TowerRetriever` is the only caller of a Session
   method in RALPH (a static test enforces it). A used Session and its untouched twin stay equal in every owned section,
   `revision_checks` differs by exactly 2 per select, and the same continuation gives identical outputs afterwards.
   The 20-seed replication repeats these checks on 20 further archives (43,961 selects). Results: [`ACTIVE.md`](ACTIVE.md).
