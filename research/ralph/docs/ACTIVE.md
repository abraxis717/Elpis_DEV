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

The answers below were first measured on one seeded suite (seed 9) against a random-weight
Tower Session. They were then replicated on 20 further seeds, fixed before the replication was
run (§5, last subsection). Where the replication disagrees with seed 9, the replication is the
better estimate, and §6 says so. Negative results are reported with the same weight as positive
ones. Nothing here is a competence claim about the Tower, and nothing justifies large-scale
training or architectural expansion.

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

The honest world is the 118 tasks in which no source with readings in the archive violates its
declaration. The fault world is the other 32: a faulty source has readings in the archive,
whether or not a policy retrieves them.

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

### Replication on seeds 10–29

Seed 9 is one draw. `qualification/r9f_replication.py` reruns the unchanged matrix on seeds 10
to 29, fixed before the replication was first run; seed 9 is not included. Each seed has its own
archive (1,385 to 1,590 pages), tasks and faults, generated with the same settings. Within a
seed every policy sees the same tasks, so the comparisons are paired. Outputs:
`docs/receipts/r9f_replication.json` and `.md`.

Every seed passed the matrix's own checks:

* every page is a typed record of the Tower grammar;
* Session A and its untouched twin differ only in `revision_checks`, by exactly 2 per select
  (43,961 RALPH selects in total);
* the shared continuation is identical.

Sums over the 20 seeds: 3,000 tasks per setting, of which 2,236 are in the honest world and 764
in the fault world. 2,797 tasks are oracle-feasible at u_max = 3 and 2,984 at u_max = 6. Per-seed
ranges are in the `.md` receipt.

| u_max | policy | supported correct | correct | false (honest / fault) | abstain on feasible | selects | BunnyNet evals |
|---|---|---|---|---|---|---|---|
| 3 | single_pool | 1,439 | 2,016 | 552 (6 / 546) | 288 | 3,000 | 5,539 |
| 3 | follow_pool | 1,436 | 2,216 | 660 (5 / 655) | 0 | 4,505 | 5,869 |
| 3 | empirical | (uncertified) | 1,231 | 443 (386 / 57) | 1,201 | 4,505 | 0 |
| 3 | ralph_no_check | 2,150 | 2,150 | 583 (1 / 582) | 112 | 3,427 | 8,997 |
| 3 | ralph_check_abstain | 2,147 | 2,147 | 201 (1 / 200) | 460 | 3,427 | 16,640 |
| 3 | ralph_resolve | 1,723 | 1,723 | 151 (0 / 151) | 923 | 4,006 | 17,294 |
| 6 | single_pool | 1,754 | 2,359 | 612 (6 / 606) | 19 | 3,000 | 5,942 |
| 6 | follow_pool | 1,511 | 2,318 | 675 (5 / 670) | 0 | 4,505 | 5,986 |
| 6 | empirical | (uncertified) | 1,741 | 830 (663 / 167) | 425 | 4,505 | 0 |
| 6 | ralph_no_check | 2,292 | 2,292 | 588 (1 / 587) | 113 | 3,027 | 8,753 |
| 6 | ralph_check_abstain | 2,290 | 2,290 | 212 (1 / 211) | 491 | 3,027 | 16,100 |
| 6 | ralph_resolve | 2,485 | 2,485 | 193 (0 / 193) | 315 | 3,027 | 16,501 |

Paired comparisons, as the number of seeds (of 20) in which the statement holds:

| statement | u_max = 3 | u_max = 6 |
|---|---|---|
| `ralph_no_check` has more supported correct commits than both pooling policies | 20 | 20 |
| `ralph_check_abstain` has more supported correct commits than both pooling policies | 20 | 20 |
| `ralph_resolve` has more supported correct commits than both pooling policies | 19 | 20 |
| `ralph_no_check` has at least as many raw correct commits as the better pooling policy | **4** | **1** |
| `ralph_resolve` has at least as many raw correct commits as the better pooling policy | **0** | 19 |
| check-and-abstain has fewer fault-world false claims than `ralph_no_check` | 20 | 20 |
| resolve has fewer fault-world false claims than `ralph_no_check` | 20 | 20 |
| no certified policy makes an honest-world false claim | **14** | **14** |
| the empirical heuristic makes an honest-world false claim | 20 | 20 |
| `ralph_no_check` and `ralph_resolve` each use fewer selects than `follow_pool` | 20 | 20 |
| every RALPH variant uses more BunnyNet evaluations than every pooling policy | 20 | 20 |
| no RALPH commit relies on a double-counted copy, and both pooling policies have such commits | 20 | 20 |
| resolve has more supported correct commits than check-and-abstain | **0** | 20 |
| check-and-abstain abstains on more feasible tasks than `ralph_no_check` | 20 | 20 |

False alarms: in honest tasks neither checking variant ever revoked a source or abstained for
a contradiction. That is 0 in 2,009 (check-and-abstain) and 2,023 (resolve) tested tasks at
u_max = 3, and 0 in 1,923 at u_max = 6. No honest source was revoked in a fault task either.

Fault outcomes by size, summed over the 20 seeds. "Retrieved" means the faulty source's
readings were in hand. "Detected" means an edge followed by abstention, or the revocation of
the faulty source. No false claim came from a task whose faulty source was not retrieved.

| u_max | \|offset\| | faults | check-and-abstain: retrieved / detected / false | resolve: retrieved / detected / false | `ralph_no_check` false |
|---|---|---|---|---|---|
| 3 | 3–5 | 80 | 71 / 0 / 21 | 77 / 0 / 12 | 21 |
| 3 | 6–11 | 172 | 159 / 10 / 110 | 166 / 10 / 85 | 120 |
| 3 | 12–19 | 228 | 215 / 137 / 68 | 224 / 149 / 54 | 198 |
| 3 | 20–30 | 284 | 265 / 246 / 1 | 278 / 258 / 0 | 243 |
| 6 | 3–5 | 80 | 69 / 0 / 20 | 69 / 0 / 14 | 20 |
| 6 | 6–11 | 172 | 155 / 11 / 113 | 155 / 11 / 102 | 124 |
| 6 | 12–19 | 228 | 208 / 131 / 70 | 208 / 131 / 69 | 199 |
| 6 | 20–30 | 284 | 257 / 236 / 8 | 257 / 236 / 8 | 244 |

What the replication changes:

* **Seed 9 was a favourable draw for contradiction handling.** Its 3 residual fault-world false
  claims for check-and-abstain at u_max = 3 lie below the replication's per-seed range of 7 to
  14. Over the 20 seeds checking removes about two thirds of the fault-world false claims
  (582 → 200 at u_max = 3, 587 → 211 at u_max = 6), not the seven eighths seen at seed 9
  (21 → 3).
* **"Faults of 20 or more are always caught" held at seed 9 only.** Over the replication, 246
  of 265 (u_max = 3) and 236 of 257 (u_max = 6) retrieved faults of size 20–30 were detected,
  and 1 and 8 still produced false claims.
* **Faults of size 3–5 were never detected.** They produced false claims in 21 of 71
  (u_max = 3) and 20 of 69 (u_max = 6) retrieved cases. Seed 9 had none.
* **"No false claim in the honest world" held at seed 9 only.** Over the replication the RALPH
  variants made 1, 1 and 0 honest-world false claims per tolerance in 2,236 honest tasks, and
  the two pooling policies 6 and 5. The RALPH case is one task, at seed 21, and it is a chance
  miss under honoured declarations:
  * three of its four clean readings drew the extreme noise −2;
  * FB's offset is −2, at its declared bound;
  * the interval, 248.5 ± 2.488, ends 0.012 below θ = 251.

  The per-task bound α = 1/4 allows such misses.
* At u_max = 3, `ralph_resolve` beats both pooling policies on supported correct commits in
  19 of 20 seeds, not in all of them.

## 6. Reading the results

Each finding gives the seed-9 numbers first, then the replication (sums over seeds 10–29).
Where they disagree, the replication is the better estimate.

**Evidence acquisition and task completion (positive for supported commits, negative for raw
commits).** RALPH's deduplicated, declared-only evidence gives the most supported correct commits
at both tolerances:

* seed 9, u_max = 3: 109 against 75 and 79 for the pooling policies;
* seed 9, u_max = 6: 119 to 128 against 85 and 95;
* replication: 2,150, 2,147 and 1,723 (u_max = 3) and 2,292, 2,290 and 2,485 (u_max = 6),
  against at most 1,439 and 1,754. Every RALPH variant leads in every seed, except resolve in
  one seed at u_max = 3.

Raw "correct" counts tell a different story. The pooling policies usually have more:

* `ralph_no_check` matches or beats the better pooling policy in only 4 (u_max = 3) and 1
  (u_max = 6) of 20 seeds (sums 2,150 against 2,216, and 2,292 against 2,359);
* only `ralph_resolve` at u_max = 6 leads on raw correct commits (19 of 20 seeds).

The pooling policies' extra correct commits are not supported. In every seed some of their
commits counted a mirrored reading twice (752 to 1,055 such commits per policy and tolerance
in the replication). Their variance was understated, so the certificate did not follow from
the declarations even where the interval happened to cover θ.

**Contradiction handling (positive and bounded, with residual failure modes).** Both checking
variants reduce fault-world false claims against `ralph_no_check`, in every seed:

* seed 9: from 21 to 3 (u_max = 3) and from 24 to 6 (u_max = 6);
* replication, check-and-abstain and resolve: from 582 to 200 and 151 (u_max = 3), and from
  587 to 211 and 193 (u_max = 6).

The test raised no false alarm in about 2,000 tested honest tasks per setting. What it misses
depends on the size of the fault. For check-and-abstain in the replication:

| \|offset\| | detected among retrieved faults | false claims left |
|---|---|---|
| 3–5 | never (0 of 71, 0 of 69) | 21 and 20 (about 30% of retrieved cases) |
| 6–11 | rarely (10 of 159, 11 of 155) | 110 and 113 |
| 12–19 | about 63% (137 of 215, 131 of 208) | 68 and 70 |
| 20–30 | about 92% (246 of 265, 236 of 257) | 1 and 8 |

At seed 9, faults of 20 or more were always caught and faults of 3–5 caused no false claim. The
replication shows that neither holds in general. Detection is limited by evidence, not by the
arithmetic. A fault that is small relative to the declared spread, or a faulty source with few
independent readings beside it, cannot reach the Bonferroni threshold at α_test = 1/20. With
checking, 26% (u_max = 3) and 28% (u_max = 6) of fault-world tasks still end in a false claim
under check-and-abstain, against 76% and 77% without it.

**Resolution versus abstention (regime-dependent; partly negative).** Resolution pays for its
coverage accounting on every task, because the union schedule gives look 1 only about 0.61 α.

At u_max = 3:

* At seed 9, every one of the 12 revocations still ended in abstention, because the
  leave-one-out member at look ≥ 2 has k ≥ 5.1.
* `ralph_resolve` then has 18 fewer supported correct commits than `ralph_check_abstain`, and
  34 more selects, because its stricter stop rule follows more aliases.
* The replication confirms this in every seed: all 282 revocations ended in abstention, with
  1,723 against 2,147 supported correct commits (−20%) and 4,006 against 3,427 selects.

At u_max = 6:

* At seed 9, nine of its ten revocations end in a correct commit (one still abstains).
* `ralph_resolve` has the most supported correct commits of all (128 against 119), with equal
  false claims (6).
* The replication confirms this in every seed: 2,485 against 2,290 supported correct commits
  (+8.5%), and 176 of 225 revocations end in a correct commit. Its fault-world false claims
  summed to 193 against 211.

Neither variant dominates. Choosing between them needs the tolerance regime.

**Calibrated abstention (valid under the declarations, conservative, not sharp).** With all
declarations honoured (the honest world), the RALPH variants made no false claim at seed 9. In
the replication they made 1, 1 and 0 per tolerance in 2,236 tasks, against a nominal per-task
bound of α = 1/4 (the one case is a chance miss, described in §5).

The empirical heuristic made 18 and 32 honest-world false claims at seed 9, and 386 and 663 in
the replication.

Chebyshev bounds with declared variances 1.5 to 2 times the generator's (CA/CB 4 against 2,
FS/FB 1 against 2/3) are therefore valid here but far from tight. The cost shows as abstentions
on oracle-feasible tasks:

* seed 9, u_max = 3: 6 for `ralph_no_check`, 22 for check-and-abstain, 40 for resolve;
* seed 9, u_max = 6: 6, 24 and 15;
* replication: 112, 460 and 923 of 2,797 feasible tasks at u_max = 3, and 113, 491 and 315 of
  2,984 at u_max = 6.

When a declaration is violated the bound does not apply, and the fault-world rates above are
what remains.

**Reasoning-budget allocation (cost reported, no saving claimed).** The RALPH variants spend
more internal computation than the pooling policies, in every seed:

* seed 9: 435 to 856 exact BunnyNet evaluations against 268 to 298, and 8.2 to 13.3 ms per
  task against 5.2 to 7.1 ms in the recorded run;
* replication: 1.5 to 3.1 times the pooling policies' evaluations at u_max = 3, and 1.5 to 2.8
  times at u_max = 6. Timings are not aggregated, because the seeds ran concurrently.

These evaluations are the design checks that decide when to stop retrieving, the per-source
estimates for the test, and the admission with its re-verification. The extra computation buys
fewer selects and fewer unsupported commitments; it is not cheaper.

**Redundant retrieval (positive against `follow_pool`, not against `single_pool`).**

* Seed 9: at u_max = 3, `ralph_no_check` and `ralph_check_abstain` use 175 selects against 232
  for `follow_pool` (−25%) and follow 25 aliases instead of 82. At u_max = 6 they use 152
  selects (−34%) and follow 2 aliases.
* Replication: 3,427 against 4,505 selects (−24%) at u_max = 3 and 3,027 (−33%) at u_max = 6,
  fewer in every seed, with 427 and 27 aliases followed against 1,505. Resolve uses 4,006
  selects (−11%) at u_max = 3.
* `single_pool` never follows an alias and issues one select per task (3,000). RALPH issues 14%
  more at u_max = 3 and 1% more at u_max = 6, and in exchange reaches evidence filed under
  aliases.
* Selects that returned no new reading are rare for every policy (2 to 6 at seed 9). The saving
  therefore comes from not issuing selects once the design is admitted, not from avoiding empty
  ones.
* More retrieval is not free of risk. In PSAGQ (§5), `ralph_resolve`'s extra alias follow
  brought in the faulty source's readings, which then went undetected.

**What this does not show.**

* There is one synthetic world: one generator, seed 9 and 20 replication seeds. In it the
  declarations of honest sources are correct and conservative, and the single-violation
  assumption holds by construction.
* Real declarations are themselves uncertain, and BunnyNet does not test them.
* The seeds share every generator setting. The replication therefore measures draw-to-draw
  variation, not robustness to other worlds, and its paired seed counts are descriptive, not a
  significance test.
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
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B qualification/r9f_replication.py --work /tmp/r9f_seeds \
  --out docs/receipts/r9f_replication.json --markdown docs/receipts/r9f_replication.md
```

The replication sets each seed's `PYTHONPATH` itself; `--work` holds the per-seed outputs and is
not committed.

The tests are:

* `test_r9f_active.py`: retriever contract, adapter, every policy on hand-built cases, the
  exact test boundary and adjudication;
* `test_r9f_bench.py`: suite determinism and bookkeeping, oracle and scoring, and every policy's
  contract on 40 tasks;
* `test_r9f_tower_matrix.py`: fixture retrieval parity and a 12-task real-Session matrix in
  subprocesses; skipped without torch;
* `test_r9f_replication.py`: the replication script on two seeds of 12 tasks, with its sums,
  paired counts, false alarms and fault tables recomputed independently from the per-seed
  outputs; skipped without torch;
* `test_integration_boundaries.py`: `select` is the only Session call, in one place.

## 8. Claim boundaries

* A `SourceDeclaration` is an input. BunnyNet certifies under it, and nothing here tests it. A
  violated declaration that the consistency test cannot see produces false claims (§5: faults
  of 3–19 mostly, and some of 20–30).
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
* The replication covers 20 further seeds of the same generator, chosen before it was run. Its
  per-seed counts describe variation between draws. They are not a significance test, and they
  say nothing about other generators, declarations or fault models.
