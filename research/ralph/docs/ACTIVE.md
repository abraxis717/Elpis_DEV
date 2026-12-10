# R9F: bounded opt-in active coupling (RALPH acquires typed evidence through the Tower)

R9E coupled RALPH to the Elpis PyTorch Tower in shadow mode only. R9F enables one explicitly
permitted controller action in a bounded synthetic task. RALPH may retrieve archived pages
through `Session.select`, interpret them under declared source models, and commit or abstain
through BunnyNet. It then measures whether this improves:

* evidence acquisition;
* task completion;
* contradiction handling;
* calibrated abstention;
* reasoning-budget allocation;
* avoidance of redundant retrieval.

The answers below are measured on one seeded suite against a random-weight Tower Session.
Negative results are reported with the same weight as positive ones. Nothing here is a
competence claim about the Tower, and nothing justifies large-scale training or architectural
expansion.

## 1. What is permitted, and what is not

| | |
|---|---|
| Tower operation | `Session.select` only. It reads HARP's trigram ranking over owned pages, asserts an unchanged context stamp, and does not advance the token clock. It adds 2 to the diagnostic counter `revision_checks`, because it calls `check()` twice (MECHANISM_LEDGER 2.6). |
| Caller | `TowerRetriever` in `src/ralph/integration/tower_active.py`. This is the only place that calls a Session method, and a static test enforces that (`test_integration_boundaries.py`). |
| Encoding | The host passes an `encode(bytes) -> token tensor` callable, so RALPH still imports neither torch nor the Tower. |
| Per-call checks | The clock (`raw.position`, `raw.oldest`, `s.position`, `evidence_end`, `roles`) is compared before and after; a change raises `ContractViolation`. A closed Session or one inside a cycle is refused. There is a per-task select budget. |
| What counts as evidence | Only complete ASCII 32-byte pages inside the archived extent `[raw.oldest, evidence_end)` that match the declared grammar. Records of the active user turn or a pinned instruction prefix, and partial tail pages, are counted as `refused` and never read. In the suite these are 5 to 6 per policy run, all of them the typed query's own tail page. |
| Never done | Writing tokens, touching tensors, recurrent cells, the index or source records, using the APRA `control` callback, reading neural scores, or influencing neural refinement. |

The declared grammar is:

```
MEASUREMENT  "<ENT> val: <integer> src: <SS><k>"   reading k of source SS about ENT
ALIAS        "Key <ALIAS> links to <ENT>"          readings filed under ALIAS are about ENT
```

Every page of the qualification archive is also a typed record of the Tower's own restricted
fixture grammar (`elpis_tower/interfaces/role_contract.record`). Of the 1,466 pages, 1,384 are
TERMINAL, with the page's name as identity, and 82 are REFERENCE; there are 0 mismatches.

A reading means z = θ(ENT) + η + ε under a `SourceDeclaration` (variance, and either no
systematic offset or an offset bound |η| ≤ B, plus a written justification). Declarations are
inputs, not findings. A source without a declaration is exploratory only and never enters
BunnyNet.

RALPH's steps are recorded in the R9D action vocabulary (`ralph.contracts.Act`):

* `ACQUIRE("select:<name>")` costs one unit of the select budget;
* `REVISE("RevokeSource:<src>")` is a BunnyNet transition;
* `COMMIT` exists only through `BunnyNet.admit` followed by `commit_answer`;
* otherwise `ABSTAIN`.

Every certified commit in the matrix left exactly one `ANSWER COMMITTED` entry in the BunnyNet
audit log.

## 2. Policies compared

All six policies use the same retrieval primitive and the same record adapter.

| policy | retrieval | duplicate copies | sources | contradiction handling | coverage statement |
|---|---|---|---|---|---|
| `single_pool` | one select | each copy is a separate block | declared | none | BunnyNet fixed time |
| `follow_pool` | one select plus every alias found | each copy is a separate block | declared | none | BunnyNet fixed time |
| `empirical` | as `follow_pool` | deduplicated | all, declarations ignored | none | mean ± 2 s/√n if n ≥ 2: a heuristic, **not certified** |
| `ralph_no_check` | stop as soon as the design is admitted (value-blind); follow aliases only while it is not | deduplicated by (source, index); conflicting copies mean abstain | declared | none | BunnyNet fixed time |
| `ralph_check_abstain` | as `ralph_no_check` | as `ralph_no_check` | declared | pairwise consistency test; any inconsistent pair means abstain | BunnyNet fixed time (see §3) |
| `ralph_resolve` | as `ralph_no_check`, but the stop rule uses union look 1 | as `ralph_no_check` | declared | test, then a star in the inconsistency graph is revoked through BunnyNet; any other pattern means abstain | BunnyNet `UNION_SCHEDULE` over a pre-declared family (see §3) |

The retrieval stop rule is design-determined: it runs a BunnyNet admission on placeholder
zeros, so it depends on designs, covariances and provenance and never on values. A test checks
that two archives with the same layout and different values give the same select sequence.

The R9D exact Bellman planner is not used here. It needs declared candidate designs, and the
yield of a select (how many readings an alias holds) is not known before the select. The R9F
acquisition rule is R9D's "stop when admitted" rule specialised to retrieval with unknown
yield.

## 3. The consistency test and what each RALPH variant certifies

**Test.** For two sources i and j with single-source BLUE estimates t, variances V and bias
bounds B, the declarations give E[tᵢ − tⱼ] ∈ [−(Bᵢ + Bⱼ), Bᵢ + Bⱼ] and Var = Vᵢ + Vⱼ, since
the partitions are independent. An edge is raised when
(|tᵢ − tⱼ| − Bᵢ − Bⱼ)² > k²(Vᵢ + Vⱼ) with k² = pairs / α_test and α_test = 1/20. This is a
Chebyshev bound with Bonferroni correction over pairs, evaluated in exact rationals. Under the
declarations, the chance of any false edge is at most α_test. Exact boundary cases are tested,
for example Δ = 12 gives no edge and Δ = 13 gives an edge.

**`ralph_check_abstain`.** The only estimator it ever reports is the all-sources one. The test
can only remove commitments, so P(commit and miss) ≤ P(miss) ≤ α under the declarations of the
sources used. This is a per-task bound on false claims. It does not bound the false-claim rate
among commits.

**`ralph_resolve`.** The estimator is one member of a family fixed before the data look:

* look 1 is all sources;
* look 2 + i is all sources but `family_order[i]`, with bias-declared sources first, then by name.

The family is a function of which sources were retrieved, which is value-blind. The chosen
member is admitted with BunnyNet's `UNION_SCHEDULE` at its look index (α_t = 6α/(π̄² t²)), so
the union bound covers the data-dependent choice.

* If every source honours its declaration, every member is valid and P(false claim) ≤ α.
* Under the declared adjudication assumption that at most one source violates its declaration,
  a star around an honest source needs a false edge between two honest sources. So a wrong
  revocation has probability at most α_test.
* A violating source that raises no edge is used, and nothing bounds the resulting error. This
  is the undetected-fault case measured below.

## 4. The suite (`src/ralph/integration/active_bench.py`)

The suite uses seed 9 and 150 tasks; each task asks for θ(ENT) ∈ [200, 800] to within u_max at
α = 1/4. The pages of all tasks are shuffled into one archive of 1,466 pages (46,912 bytes,
sha256 `5e869a9e…`).

| source | declaration | generator |
|---|---|---|
| CA, CB | clean, variance 4 | noise uniform on {−2..2} (variance 2): honest and conservative |
| FS, FB | variance 1, offset ≤ 2 | per-task offset in {−2..2}, noise in {−1, 0, 1}; in a faulty task one of them, chosen at random, has offset ±[3, 30] |
| XQ | none | per-task offset in [−20, 20], noise in {−1, 0, 1} |

Hazards occur with these probabilities:

* faulty source: 0.35. Of the 150 tasks, 48 are faulty and in 32 of them the faulty source has
  readings;
* alias: 0.4, with a chain of two aliases in a quarter of alias tasks;
* mirrored copies of one or two readings: 0.3;
* a conflicting copy (same reading, different value): 0.05.

At most one source per task violates its declaration, so the adjudication assumption holds by
construction. This generator is a world in which it is true.

The **oracle** knows the faulty source and sees every honest declared reading. A task is
feasible when that evidence is admitted at fixed time. It is a reference point for
abstentions, not a policy anyone could run.

## 5. Results on a real Tower Session

Source: `qualification/r9f_active_matrix.py`, with outputs `docs/receipts/r9f_active_matrix.json`
and `.md`. Tower geometry from R9E, seed 3, random weights, CPU, one thread.

In these tables:

* "supported correct" counts correct commits by a certified policy that neither double-counted
  a copied reading nor used an undeclared source;
* "false" means a commit whose stated interval excludes θ;
* "abst. feas." means abstentions on oracle-feasible tasks;
* timings are wall clock on this container and are not pinned.

### u_max = 3 (134 of 150 tasks oracle-feasible; 111 at union look 1)

| policy | commit | correct | supported correct | false | abstain | abst. feas. | selects | BunnyNet evals | revocations | ms/task |
|---|---|---|---|---|---|---|---|---|---|---|
| single_pool | 121 | 101 | 75 | 20 | 29 | 16 | 150 | 268 | 0 | 5.2 |
| follow_pool | 138 | 112 | 79 | 26 | 12 | 0 | 232 | 287 | 0 | 6.8 |
| empirical | 80 | 61 | (uncertified) | 19 | 70 | 62 | 232 | 0 | 0 | 2.3 |
| ralph_no_check | 130 | 109 | 109 | 21 | 20 | 6 | 175 | 444 | 0 | 9.1 |
| ralph_check_abstain | 112 | 109 | 109 | **3** | 38 | 22 | 175 | 812 | 0 | 11.4 |
| ralph_resolve | 94 | 91 | 91 | **3** | 56 | 40 | 209 | 856 | 12 | 13.3 |

### u_max = 6 (147 of 150 tasks oracle-feasible; 147 at union look 1)

| policy | commit | correct | supported correct | false | abstain | abst. feas. | selects | BunnyNet evals | revocations | ms/task |
|---|---|---|---|---|---|---|---|---|---|---|
| single_pool | 147 | 124 | 95 | 23 | 3 | 1 | 150 | 294 | 0 | 5.5 |
| follow_pool | 149 | 122 | 85 | 27 | 1 | 0 | 232 | 298 | 0 | 7.1 |
| empirical | 121 | 84 | (uncertified) | 37 | 29 | 27 | 232 | 0 | 0 | 2.4 |
| ralph_no_check | 143 | 119 | 119 | 24 | 7 | 6 | 152 | 435 | 0 | 8.2 |
| ralph_check_abstain | 125 | 119 | 119 | **6** | 25 | 24 | 152 | 792 | 0 | 10.8 |
| ralph_resolve | 134 | **128** | **128** | **6** | 16 | 15 | 152 | 811 | 10 | 10.8 |

### Honest world and fault world (correct / false / abstain)

The honest world is the 118 tasks without a retrieved faulty source; the fault world is the
other 32.

| u_max | world | single_pool | follow_pool | empirical | ralph_no_check | ralph_check_abstain | ralph_resolve |
|---|---|---|---|---|---|---|---|
| 3 | honest | 94/0/24 | 107/0/11 | 57/18/43 | 101/0/17 | 101/0/17 | 85/0/33 |
| 3 | fault | 7/20/5 | 5/26/1 | 4/1/27 | 8/21/3 | 8/3/21 | 6/3/23 |
| 6 | honest | 116/0/2 | 117/0/1 | 74/32/12 | 111/0/7 | 111/0/7 | 111/0/7 |
| 6 | fault | 8/23/1 | 5/27/0 | 10/5/17 | 8/24/0 | 8/6/18 | 17/6/9 |

### Faulty tasks by |offset|

The 32 fault-world tasks fall into four offset bins: 3, 3, 14 and 12 tasks. In each cell,
"undetected" means the faulty source's readings were used without an edge; "contradiction"
means an edge, followed by abstention (check variant) or by a non-star pattern (resolve);
"revoked" means the faulty source was revoked; "not retrieved" means the faulty source's
readings were never in hand.

| u_max | \|offset\| | ralph_no_check | ralph_check_abstain | ralph_resolve |
|---|---|---|---|---|
| 3 | 3–5 | 2 undetected → correct, 1 not retrieved → correct | same | same |
| 3 | 6–11 | 3 undetected → 2 correct, 1 **false** | same | 2 undetected → correct, 1 undetected → abstain |
| 3 | 12–19 | 10 undetected → **false**, 2 undetected → abstain, 2 not retrieved → correct | 8 contradiction, 2 undetected → **false**, 2 undetected → abstain, 2 not retrieved → correct | 5 contradiction, 4 revoked → abstain, 3 undetected → **false**, 2 undetected → abstain |
| 3 | 20–30 | 10 undetected → **false**, 1 undetected → abstain, 1 not retrieved → correct | 11 contradiction, 1 not retrieved → correct | 8 revoked → abstain, 3 contradiction, 1 not retrieved → correct |
| 6 | 3–5 | 2 undetected → correct, 1 not retrieved → correct | same | same |
| 6 | 6–11 | 1 undetected → correct, 1 undetected → **false**, 1 not retrieved → correct | same | same |
| 6 | 12–19 | 12 undetected → **false**, 2 not retrieved → correct | 7 contradiction, 5 undetected → **false**, 2 not retrieved → correct | 5 contradiction, 2 revoked → correct, 5 undetected → **false**, 2 not retrieved → correct |
| 6 | 20–30 | 11 undetected → **false**, 1 not retrieved → correct | 11 contradiction, 1 not retrieved → correct | 7 revoked → correct, 1 revoked → abstain, 3 contradiction, 1 not retrieved → correct |

At u_max = 3 the two checking variants differ on three fault tasks:

* In AUOIV (FS, −10), check-and-abstain commits a false claim with the undetected fault, while
  resolve's union-look-1 radius is too wide, so it abstains.
* In PSAGQ (FB, −12), check-and-abstain stops after one select and is correct without the
  faulty source. Resolve's stricter stop rule follows the alias, brings in FB and commits a
  false claim with it undetected.
* In WEUAA (FB, +15), check-and-abstain is correct without FB. Resolve follows the alias, finds
  a single CA–FB edge and abstains as unresolved.

In the honest world, neither checking policy raised a false alarm: 0 revocations and 0
contradiction abstentions over 118 tasks, of which 102 (u_max = 3) and 98 (u_max = 6) had two
or more declared sources tested.

### Validity and efficiency at u_max = 3

| policy | commits relying on double-counted copies | commits using undeclared sources | aliases followed | selects with no new reading |
|---|---|---|---|---|
| single_pool | 28 | 0 | 0 | 2 |
| follow_pool | 38 | 0 | 82 | 5 |
| empirical | 0 | 28 | 82 | 6 |
| ralph_no_check / check_abstain | 0 | 0 | 25 | 4 |
| ralph_resolve | 0 | 0 | 59 | 5 |

At u_max = 6 the RALPH variants follow 2 aliases in total, against 82 for `follow_pool`.

### Tower footprint (active mode)

Session A, which RALPH used for 2,243 selects across both settings, and its never-touched twin
B agree on clock, ERSA state, prediction, trace, token history, HARP index, address bank and
query. `revision_checks` differs by 4,486 = 2 × 2,243, and every other counter is equal. The
same continuation applied to A and B afterwards gives identical logits, predictions, traces and
select records: one decode step, a 32-token tool ingest and a harness select.

The torch-free fixture used by the unit tests returns exactly the Tower's evidence pages for
all 232 entity and alias queries of the suite (`r9f_fixture_probe.py`).

A raw select on this archive costs about 1 ms (0.77 ms in the recorded run; 0.8 to 1.2 ms
across runs).

The Tower's own typed path cannot answer these tasks. For the active typed query the Session
reports `HOP_BUDGET` / `UNVERIFIED` / `UNSUPPORTED_TYPED_GEOMETRY`, because the archive is far
beyond LiveCommit's 512-position typed geometry. There is therefore no Tower-native baseline
for this task, and no neural score enters any statistical statement.

## 6. Reading the results

**Evidence acquisition and task completion (positive, bounded).** RALPH's deduplicated,
declared-only evidence gives the most supported correct commits at both tolerances:

* u_max = 3: 109 against 75 and 79 for the pooling policies;
* u_max = 6: 119 to 128 against 85 and 95.

The pooling policies' raw "correct" counts are higher in the honest world (107 against 101 at
u_max = 3). However, 28 to 42 of their commits counted a mirrored reading twice. Their
variance was understated, so the certificate was not supported by the declarations even where
the interval happened to cover θ.

**Contradiction handling (positive, with a residual failure mode).** In the fault world, both
checking variants reduce false claims:

* u_max = 3: from 21 to 3;
* u_max = 6: from 24 to 6.

Faults of 20 or more are always caught. The remaining false claims come from undetected faults
of size 6–19, where the faulty source had too few independent readings beside it for the test
to reach its threshold. Detection is limited by evidence, not by the arithmetic.

**Resolution versus abstention (regime-dependent; partly negative).** Resolution pays for its
coverage accounting on every task, because the union schedule gives look 1 only about 0.61 α:

* At u_max = 3 every one of the 12 revocations still ended in abstention, because the
  leave-one-out member at look ≥ 2 has k ≥ 5.1. `ralph_resolve` then has 18 fewer supported
  correct commits than `ralph_check_abstain` and 34 more selects, since its stricter stop rule
  follows more aliases.
* At u_max = 6, nine of its ten revocations end in a correct commit (one still abstains), and
  `ralph_resolve` has the most supported correct commits of all (128 against 119), with equal
  false claims (6).

Neither variant dominates. Choosing between them needs the tolerance regime.

**Calibrated abstention (valid and conservative, not sharp).** With all declarations honoured
(the honest world) no certified policy made a false claim in 236 task-settings, against a
nominal per-task bound of α = 1/4. The empirical heuristic made 18 and 32. Chebyshev bounds
with declared variances 1.5 to 2 times the generator's (CA/CB 4 against 2, FS/FB 1 against
2/3) are therefore valid here but far from tight.
The cost shows as abstentions on oracle-feasible tasks:

* u_max = 3: 6 for `ralph_no_check`, 22 for check-and-abstain, 40 for resolve;
* u_max = 6: 6, 24 and 15.

**Reasoning-budget allocation (cost reported, no saving claimed).** The RALPH variants spend
more internal computation than the pooling policies:

* 435 to 856 exact BunnyNet evaluations against 268 to 298;
* 8.2 to 13.3 ms per task against 5.2 to 7.1 ms in the recorded run.

These evaluations are the design checks that decide when to stop retrieving, the per-source
estimates for the test, and the admission with its re-verification. The extra computation buys
fewer selects and fewer unsupported commitments; it is not cheaper.

**Redundant retrieval (positive).**

* At u_max = 3, `ralph_no_check` and `ralph_check_abstain` use 175 selects against 232 for
  `follow_pool` (−25%) and follow 25 aliases instead of 82.
* At u_max = 6 they use 152 selects against 232 (−34%) and follow 2 aliases.
* Selects that returned no new reading are rare for every policy (2 to 6), so the saving comes
  from not issuing selects once the design is admitted, not from avoiding empty ones.
* More retrieval is not free of risk. In PSAGQ (§5), `ralph_resolve`'s extra alias follow
  brought in the faulty source's readings, which then went undetected.

**What this does not show.**

* There is one seed and one synthetic world in which the declarations of honest sources are
  correct and conservative and the single-violation assumption holds by construction.
* Real declarations are themselves uncertain, and BunnyNet does not test them.
* Tasks were not resampled, so differences of a few tasks between policies are within what
  another seed could change.
* The Tower contributes HARP retrieval and owned bytes only. Its random weights play no role in
  the outcomes.
* None of this licenses the controller to influence neural refinement, or justifies
  large-scale training or architectural expansion.

## 7. Commands

From `research/ralph`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests/integration -p 'test_*.py'
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src:../pytorch/src python -B qualification/r9f_active_matrix.py \
  --out docs/receipts/r9f_active_matrix.json --markdown docs/receipts/r9f_active_matrix.md
```

The tests are:

* `test_r9f_active.py`: retriever contract, adapter, every policy on hand-built cases, the
  exact test boundary and adjudication;
* `test_r9f_bench.py`: suite determinism and bookkeeping, oracle and scoring, and every policy's
  contract on 40 tasks;
* `test_r9f_tower_matrix.py`: fixture retrieval parity and a 12-task real-Session matrix in
  subprocesses; skipped without torch;
* `test_integration_boundaries.py`: `select` is the only Session call, in one place.

## 8. Claim boundaries

* A `SourceDeclaration` is an input. BunnyNet certifies under it, and nothing here tests it. A
  violated declaration that the consistency test cannot see (§5, faults of 6–19) produces false
  claims.
* The adjudication assumption (at most one violating source) is declared, not checked. With two
  colluding faulty sources a star can point at an honest one.
* The coverage statements are per-task bounds under the declarations. They are not bounds on
  the false-claim rate among commits, and they are distribution-free and therefore conservative.
* `ralph_resolve` uses look indices of BunnyNet's union schedule as member indices of a family
  declared before the data look. The union bound is the same for any pre-declared index set.
  A finite-family allocation would cost less, but BunnyNet's `CoverageSpec` does not offer one
  and it was not added in this phase.
* The empirical policy's statements are not certified, and its numbers are included only as a
  common heuristic for comparison.
* The archive, sources, faults and tasks are synthetic and seeded. The Tower is a random-weight,
  CPU, one-geometry instance. The results are evidence about this bounded task only.
