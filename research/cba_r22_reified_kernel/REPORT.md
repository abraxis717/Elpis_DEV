# CBA R22: a reified typed kernel for the Bible formalization

**Independent assessment and implementation-ready proposal**

| | |
|---|---|
| Assignment | Independent research and implementation assessment of the CBA Lean formalization (snapshot R21c, archive `CBA_DEV_R21_CLAUDE_20261214T135618Z`) |
| Scope | `RESEARCH_DESIGN_ONLY` |
| Status of every formal object in this package | `FORMAL_SPECIFICATION`, `UNRATIFIED_CANDIDATE`. Nothing here ratifies an interpretation, applies one, ranks anything, or makes Scripture executable. Christ is not modelled as a computational object; the kernel represents human-authored candidate readings of the text. |
| Lineage touched | None. The qualified R21c modules, identifiers, schema version (`CBA-1.0`) and hashes are used read-only. Every new artefact is append-only. |
| Reproduction | `tools/build_all.sh <ARCHIVE_ROOT> <WORK_DIR>` → `data/BUILD_RECEIPT.json` (§4.2). |

How to read this report: §1 gives the decision, §2 the evidence, §3 the formal kernel, §4 the prototype and its execution status, §5 compatibility, §6 the R22 handover, and §7 the residual risks. Appendix A lists prior art; Appendix B maps the files.

---

## 1. Executive decision

**Decision.** Implement three append-only work packages next, in this order. Nothing in the qualified lineage changes.

1. **WP1: reified typed syntax with a verified bridge from the serialized AST.** The prototype is done and validated at corpus scale. It consists of:
   * an intrinsically typed, de Bruijn-indexed Lean syntax for exactly the CBA-1.0 formula fragment;
   * a Lean-side checker (`elaborate`) for the serialized AST;
   * a **general** soundness theorem (`elaborate_sound`) and an exact faithfulness theorem (`elaborate_erase`);
   * **translation validation** of every historical claim declaration against the unmodified lineage.

   This replaces "a replay of 2,877 successful definitions" with one theorem about the translation plus 2,803 kernel-checked equations between the historical `Prop` and the reified formula.
2. **WP2: reified content and speech acts, with proof certificates.** Force becomes a constructor over quoted content instead of part of a predicate name. Acts are recorded and never closed under consequence beyond ∧-elimination. Cross-act inference exists only as an explicit `Certificate` whose premises are hypotheses with provenance, never axioms.
3. **WP3: identity, scope and vocabulary as sidecar premises.** This covers coreference and distinctness candidates, textual-addressee scope facts, and predicate adapters with named argument roles. All are append-only records that become *hypotheses* of theorems, never key renames, key merges or global axioms.

**Why these three.** All denominators are given in §2.

* **The registry is mostly not relational.** Of 2,877 claims:
  * 1,235 (42.9 %) are opaque;
  * 1,931 (67.1 %) are a single ground atom;
  * 2,176 of the 2,482 used predicates (87.7 %) occur in exactly one claim;
  * "structured" (1,642 claims) overstates relational content: only **920 claims (32.0 %)** are linked relational formulas.
* **Conditional content is almost entirely inert.**
  * Of 799 guarded universal rules, **763 (95.5 %) can never fire** on any atom asserted positively by another claim. Only 8 can; 28 are outside the metric.
  * Only **14** consequent→guard edges connect any two rules.
  * The dominant unwitnessed guard is `cba.rel.v1.person_addressed` (495 guard occurrences). It is asserted positively in 5 claims, all in 2JN/3JN/PHM.
* **Force and modality live in names.** Examples: `prescribedAction`, `abstentionPreferableForBrother`, `earlierPrescribedLove`, `attributed_accusation`. So the logic neither licenses nor blocks cross-modality inference; only name distinctness does. This affects 613 directive, 553 reported-speech, 167 prohibition, 78 prophecy, 45 question, 44 warning, 33 promise and 2 permission claims.
* **Identity is implicit and module-local.**
  * 24 person/group surface names are split over 69 keys (Paul 8, "audience" 7, Jesus 6).
  * The Romans module reuses `CBA.Thess01.Paul` without any declared identity decision.
  * The semantics neither identifies nor distinguishes referents: every negation-free formula holds in a one-point "collapse" model (`collapse_satisfies`).
* **The WP1 prototype already works at corpus scale.**
  * 2,803 of 2,877 claims have a historical declaration in the export. All 2,803 are validated by `rfl`/`Iff.rfl`, each depending only on `propext`.
  * The other 74 claims (the CG1 pilot) have no Lean declaration in the export. Here they are `NOT_COMPILED` / `NOT_VALIDATED`.

**What this does not do.** It does not make any interpretation truer, prove it, or move it toward application. It makes the existing candidate interpretations:
* *inspectable as syntax*;
* *checkable as translations*;
* *composable only under explicit, reviewable premises*.

**Answer to the final question.** Implement a reified, intrinsically typed syntax with a Lean-side elaborator and a general soundness theorem, validated claim by claim against the unmodified historical declarations (WP1). Then represent force and quoted content as syntax with certificate-only inference (WP2), and identity, scope and vocabulary as sidecar premises (WP3). Together these make the formalization:
* **more expressive**: content, force, scope, coreference and distinctness become representable;
* **more rigorous**: a translation theorem replaces a replay, and the trusted base is explicit;
* **more reusable**: named roles and adapters replace one-use predicate names;
* **more faithful to relational structure**: rules connect through stated premises, distinctness can be stated, and guards can be witnessed.

None of this changes a qualified byte, identifier or hash.

**Three working assumptions I challenge:**

1. *"structured" measures relational structure.* It does not. 322 structured claims are a single (possibly negated) one-use atom, 8 combine atoms that share no entity, and the rule graph has 14 edges. Replace it with the four measures in §2.3.
2. *Guarded universals implement scope.* They *declare* scope, but nothing instantiates it. A guarded rule therefore holds vacuously in every model where nobody is addressed (`m5a44a_vacuous`), and vacuity cannot currently be detected. Scope must be *witnessed* by textual scope facts (WP3).
3. *A successful replay shows a correct translation.* A replay shows that the emitted Lean elaborates, not that it means what the AST says. WP1's theorem plus per-claim validation closes that gap and makes the remaining trusted steps explicit (§3.8).

---

## 2. Evidence-based audit

### 2.1 Method

* **Integrity.**
  * All 436 members of `EXPORT_INDEX.json` were re-hashed.
  * The seven pins match (`MANIFEST_SHA256` `280af889…4d05`, `REGISTRY_SHA256` `9ff29262…f246`, `R20_TO_CONTINUATION_DELTA_SHA256` `67dfa490…2aa0`, `CANONICAL_SOURCE_SHA256` `d672e208…b598`, `FRAMEWORK_COMPILER_SHA256` `1b6b2410…9fce`, `AUTHORIZATION_SHA256` `35a4b457…5d5f`, `GOVERNANCE_DISPOSITION_SHA256` `8b666b76…d1e7`).
  * The Lean 4.36.0 binary matches `LEANHASH` (`db7f559d…0c00`) as pinned in `framework.py`.
  * Machine check: `tools/verify_pins.py`; result in `data/PIN_CHECK.json`.
* **Independent lineage rebuild.**
  * The 35 qualified modules were copied unmodified into a scratch directory and compiled; all compile.
  * The 10 historical negative controls all fail, as they should.
  * The 11,514 `#print axioms` entries use only `propext`/`Quot.sound` (receipt section `lineage`).
  * The R21c receipt reports 11,574 aggregate audited declarations. I do not reconcile the difference of 60 here. The R4C oracle module `BackendOracle.lean`, which the claim lineage does not import and which I did not rebuild, contains 64 `#print axioms` commands. The difference affects no conclusion below.
  * Scripts in the archive were inspected but not executed.
* **Measurement.**
  * Mechanical metrics over the registry AST: `tools/registry_stats.py`, `tools/corpus_metrics.py`.
  * A bounded sample over the requested windows plus all genealogy claims: `tools/sample_audit.py`, 373 claims and 265 verses.
  * Targeted reading of the source windows named in the findings; no other reading campaign.

### 2.2 Corpus metrics (denominators: 2,877 claims · 2,489 predicates · 1,554 constants)

| Measure | Value | Share |
|---|---:|---:|
| claims `structured` / `opaque` (registry field) | 1,642 / 1,235 | 57.1 % / 42.9 % |
| claims that are one ground atom | 1,931 | 67.1 % |
| claims with ≥ 1 binder | 815 | 28.3 % |
| claims using `eq` (all source-warranted inequalities) | 5 | 0.2 % |
| claims containing `not` / `or` / `exists` | 76 / 2 / 12 (occurrences: 88 / 2 / 13) | |
| predicates nullary | 1,198 of 2,489 | 48.1 % |
| used predicates occurring in exactly one claim | 2,176 of 2,482 | 87.7 % |
| used constants occurring under witnesses of one book only | 1,481 of 1,534 | 96.5 % |
| person/group surface names split over several keys | 24 names / 69 keys | |
| same-local-name, same-signature predicate groups across namespaces | 108 groups / 297 predicates (12 non-nullary groups / 33 predicates) | |
| guarded universal rules (∀… with an implication body, curried guards) | 799 in 797 claims | |
| live / dormant / unanalysed rules (definition §2.3) | 8 / 763 / 28 | 1.0 % / 95.5 % / 3.5 % |
| dormant even at predicate level (guard predicate never asserted positively elsewhere) | 513 | 64.2 % of rules |
| consequent→guard edges between rules of different claims | 14 (8 rules feed, 9 are fed) | |
| claims sharing ≥ 1 non-context constant with another claim | 1,227 | 42.6 % |

Claim kinds: directive 613, reportedSpeech 553, theologicalAssertion 470, assertion 225, prohibition 167, narrative 112, analogy 111, prophecy 78, purpose 68, prayer 56, exhortation 55, earlierAttributedTeaching 48, question 45, warning 44, blessing 38, parable 38, promise 33, rhetoricalComparison 32, wisdom 21, exemplar 20, praise 17, precedent 11, genealogy 8, legalProvision 6, textualRelation 6, permission 2.

Sources: `data/REGISTRY_STATS.json`, `data/CORPUS_METRICS.json`, `data/CONSOLIDATION_CANDIDATES.json`.

### 2.3 A better measure than `structured`

`structured` records only that a formula is not opaque. I propose reporting four mechanical measures each round. None is a quality score, and none should be a target.

| Measure | Definition (exact, in `tools/corpus_metrics.py`) | R21c value |
|---|---|---|
| **Relational class** per claim | `O` the registry marks the claim `opaque` · `W1` one atom, possibly negated, with no binder or equality, whose predicate occurs in no other claim · `S1` the same, with a predicate shared with another claim · `P` connectives but no entity (variable or constant) occurring twice · `R` at least one entity in two argument positions. A sixth class in the code, `W0` (one nullary atom marked `structured`), is empty in R21c. | R 920 · S1 392 · W1 322 · P 8 · O 1,235 |
| **Entity linkage** | claim shares ≥ 1 non-`context` constant with another claim | 1,227 / 2,877 |
| **Guard witness rate** | a guarded rule is *live* if some disjunctive alternative of its (curried) guard has every atom unifiable with a *positive* atom of another claim. Positive means reachable from a claim's root through ∧/∃ only. Unification ignores variable consistency, an over-approximation, so *dormant* is a sound negative. | 8 live / 799 |
| **Rule connectivity** | ordered pairs (r₁, r₂) from different claims such that a consequent atom of r₁ unifies with a guard atom of r₂ | 14 |

The registry's `opaque` label is not purely syntactic. 1,190 of the 1,235 opaque claims are one nullary atom, but 45 carry argument structure: 33 are one 3-place atom (e.g. `CBA.Philippians01.1.thanksgiving`) and 7 are guarded universals (e.g. `CBA.Pastoral01.1TI.3.overseerQual_one_wife`). Class `O` follows the label, so these 45 are not counted as relational.

On the sample (373 claims), the relational class is R 142, W1 101, S1 77, O 52, P 1. A change that raises `structured` without raising R, linkage, live rules or connectivity adds no relational structure.

### 2.4 Findings

Each finding gives: **where** (path · IDs · witness), the **AST**, the **Lean semantics** of the historical declaration, what is **lost**, the **minimal change** with its change class (append-only / adapter / schema change), and the **countermodel or mutation** that demonstrates it. Lean names refer to `lean/CBAKernel/Fixtures.lean` unless stated otherwise. Keys are shortened to their last segment in ASTs.

#### A1. The meaning of a historical declaration is not a Lean object; a replay is not a translation proof (→ WP1)

* **Where.**
  * `workspaces/base/framework.py` (emitter, pinned `1b6b2410…`) and `workspaces/base/Framework.lean`.
  * Example: `M5.A44A` → `CBA.Generated.Baseline.under_C_M5_A44A_dab4e2ea8d`, witness MAT 5:44 `708b1944…`.
* **AST.** `∀a:person. ∀b:person. addressed(a) → (enemy(a,b) → prescribedLove(a,b))`
* **Lean semantics (historical, verbatim).**
  `def C_M5_A44A_dab4e2ea8d (D) (r0 : Rel D [.person]) (r1 r2 : Rel D [.person,.person]) : Prop := ∀ v0, ∀ v1, r0 v0 → r1 v0 v1 → r2 v0 v1`.
  * Predicate keys enter only through positional parameters in `under_`.
  * Binder names are replaced by `v0`, `v1`.
  * The formula exists only as a Lean term, not as data.
* **Loss.**
  * No theorem can quantify over "all claims" or "all formulas".
  * The AST→Lean correspondence rests entirely on the Python emitter.
  * Structural properties (well-sortedness, scope, guard shape, argument order) cannot be stated in Lean.
* **Minimal change (append-only).**
  * Kernel modules `CBAKernel.{Syntax,Raw,Erase,Bridge}`.
  * Generated bridge modules, one `validated_<n>` theorem per claim.
* **Evidence.**
  * `elaborate_sound` (general);
  * `elaborate_erase` and `m5a44a_roundtrip` (exact round trip);
  * 2,803 `validated_*` theorems;
  * rejection controls `reject_{shadowing,unknown_predicate,arity,sort,eq_sort,free_variable}`;
  * mutations Mut01–07 and Mut12 (§4.4).

#### A2. OBA 1:4: a concessive ("though … even from there") flattened into a material conditional

* **Where.** `workspaces/r7/RecoveredOBA.lean`; `CANON.OBA.04.broughtDown`; witness OBA 1:4 `9b9d12e8…`.
* **AST.** `imagined_exaltation_case(oracle, Edom, eagleStarsExaltation) → predicts_event(oracle, broughtDown, oracleHorizon) ∧ content_action(…) ∧ content_divine_actor(…, LORD) ∧ content_group_patient(…, Edom)`
* **Lean semantics.** A material implication. The registry's own interpretation reads "*Even in* the imagined extreme height, the LORD predicts bringing Edom down", but the formula predicts nothing when the imagined case is false.
* **Loss.** The prediction is not entailed. `oba04_prediction_not_entailed`: in the one-point model where every relation is false, the historical claim holds and `predicts_event` fails.
* **Minimal change (append-only sidecar + one new vocabulary entry).**
  * Sidecar `R22.OBA.04.unconditionalPrediction`: the prediction asserted unconditionally, plus `cba.r22.v1.concessive_case(oracle, broughtDown, eagleStarsExaltation)`, whose roles are `[discourse, predicted_event, concessive_case]`.
  * The imagined case is *not* asserted.
  * The historical claim is unchanged; the sidecar is an alternative candidate reading, not a ratification.
* **Evidence.** `oba04_after_accepted`, `oba04_after_entails_prediction`, `oba04_after_excludes_countermodel`.

#### A3. 1 Cor 15:13–20: an argument whose structure is not a formal object

* **Where.**
  * `workspaces/r19/CorinthiansFirst01.lean`.
  * `CBA.CorinthiansFirst01.15.resurrectionConditional` (1CO 15:13 `3f8fa8e8…`, 15:16 `34530a7e…`), `….worthlessConditional` (15:14), `….futilityConditional` (15:17).
  * 15:15 and 15:20 occur only in the opaque claims `….15.conditionalArgument` and `….15.resurrectionOrder`.
* **AST.**
  * `¬resurrectionOfDeadInArgument(1CO) → ¬ChristRaisedInArgument(1CO, Christ)`
  * `¬ChristRaised… → preachingWorthless…(1CO, Paul_and_associates) ∧ faithWorthless…(1CO, Corinthian_addressees)`
  * `¬ChristRaised… → faithFutile… ∧ stillInSins…`
* **Lean semantics.**
  * Three independent material implications.
  * The `…InArgument` suffix is the only marker that the content is argument-internal, so scope lives in the name.
  * The chain and the modus tollens with 15:20 are not represented.
* **Loss.** The inferential relation between verses is not checkable, and the premise that closes the argument (15:20) is missing as a structured object.
* **Minimal change (append-only).**
  * Candidate `R22.1CO.15.20.christRaised`.
  * Derived claims `R22.1CO.15.13-17.chain` and `R22.1CO.15.13+20.modusTollens`, each carried by a `Certificate`.
* **Evidence.**
  * `cert1Co15`: `[P13, P14, P17] ⊨ ¬R → (W ∧ F ∧ Fu ∧ S)`.
  * `cert1Co15_historical` applies the certificate to the unmodified declarations.
  * `certModusTollens`: `[P13, P20] ⊨ ¬¬R`.
  * The constructive conclusion is `¬¬R`. Concluding `R` needs classical double-negation elimination, i.e. `Classical.choice`, which the lineage axiom policy excludes. That is a governance decision, not a technicality.
  * Controls: Mut11 (drop the 15:17 premise → the certificate fails to type-check) and Mut02 (reverse 15:13 → validation fails).

#### A4. MAT 8:2–3: content cannot compose across the request and the reply

* **Where.**
  * `workspaces/r21a/MatthewHealing01.lean`.
  * `R21.MAT.8.2.request` (MAT 8:2 `d877275e…`) and `R21.MAT.8.3.willing` (MAT 8:3 `65f03291…`).
* **AST.**
  * 8:2: `action_target(Matthew, cleanseLeper, leper) ∧ (content_willing(leperSpeech, Jesus, cleanseLeper) → content_capable(leperSpeech, Jesus, cleanseLeper))`
  * 8:3: `reported_willing(Matthew, Jesus, cleanseLeper) ∧ action_target(…)`
* **Lean semantics.** The request's content and the reply live under *different predicates and contexts*: `content_willing`/`content_capable` in `leperSpeech`, `reported_willing` in `Matthew`. So not even content-level modus ponens applies.
* **Loss.** The narrative link (the leper's "if you are willing, you can" answered by "I am willing") is not representable. `mat8_noncomposition`: both declarations hold while `content_capable` fails.
* **Minimal change (append-only sidecar + adapter).**
  * Content acts `R22.MAT.8.2.leperConditionalContent` and `R22.MAT.8.3.willingContent`, over a shared content vocabulary `cba.r22.content.v1.{willing,able}` with roles `[agent, action]`.
  * The mapping from `content_willing`/`reported_willing` is an adapter candidate, not an identification.
* **Evidence.**
  * `certMat8`: `[W → A, W] ⊨ A` at the content level.
  * `mat8_no_attribution`: both acts occur, nobody is represented as asserting `A`, and `A` itself may fail. Composition creates no act, attribution or truth.

#### A5. MAT 14:20 / 15:37 / 16:9–10: two episodes the semantics cannot tell apart

* **Where.**
  * `workspaces/r21c/Matthew1417Draft01.lean`.
  * `CBA.GospelContinuation1417.{14.satisfaction, 15.satisfaction, 16.priorEpisodes}`; witnesses MAT 16:9 `9e63c1bf…` and 16:10 `bb50cfa5…`.
* **AST (16.priorEpisodes).** `reportedPersonInvokesPriorEpisode(context16Leaven, Jesus, disciples, feeding14, leavenExchange) ∧ (… feeding15 …)`
* **Lean semantics.** `feeding14` and `feeding15` are distinct *keys*, but nothing makes their *referents* distinct.
* **Loss.** The text names two episodes (16:9 and 16:10), but `feedings_collapse` shows all three declarations hold in a model where the two feedings co-refer.
* **Minimal change (append-only).** Distinctness candidate `R22.GC.16.distinctFeedings` = `¬(feeding14 = feeding15)`, warranted by 16:9–10. No global unique-name assumption is introduced.
* **Evidence.**
  * `feedings_distinct` (two distinct invoked episodes follow) and `distinct_excludes_collapse`.
  * Positive control: `twoMen_excludes_collapse`. MAT 8:28 already carries a warranted inequality, one of the registry's 5 `eq` uses.
  * Mutations: Mut09 (deriving distinctness without the premise fails) and Mut01 (swapping the two same-sort episode arguments breaks validation).

#### A6. MAT 5:44 and the whole corpus: guarded rules are vacuous until scope is witnessed

* **Where.** `workspaces/base/Baseline.lean`; `M5.A44A`; witness MAT 5:44 `708b1944…`. Corpus: `data/CORPUS_METRICS.json → guard_witness`.
* **AST.** `∀a b. addressed(a) → (enemy(a,b) → prescribedLove(a,b))`
* **Lean semantics.** The rule holds in every model in which nobody is `addressed`.
* **Loss.**
  * `m5a44a_vacuous`: the declaration holds and yields no instance.
  * Corpus-wide, 763 of 799 guarded rules are dormant. Only 8 can fire, all in 2JN; for example, `CANON.JN2.watch` fires on `person_addressed(2JN, lady)`, which `CANON.JN2.address` asserts.
  * Most guards are addressee relations, asserted almost nowhere:
    * `cba.rel.v1.person_addressed` (495 unwitnessed guard occurrences)
    * `CBA.Foundations01.addressed` (67)
    * `CBA.Pastoral01.statedRole` (58)
    * `CBA.Relations01.ROM12.addressed` (48)

  This is *conservative by design*: applicability is deliberately left open. But it means that scope is declared and never instantiated, vacuity cannot be detected, and rules never interact.
* **Minimal change (append-only).**
  * *Textual* scope facts, e.g. `R22.M5.A44A.addresseeExists` = `∃a:person. addressed(a)`, warranted by "I tell you".
  * They name text-internal addressees only, never real persons, so they authorize no application.
* **Evidence.** `addressee_accepted` and `m5a44a_instance` (an instance follows once scope is witnessed). Mut03: dropping the guard breaks validation.

#### A7. Force and modality fused into predicate names (MAT 5:43–48, MAT 7:17–19, ROM 14:21, the epistles)

* **Where.**
  * MAT 5:43–48 (`Baseline`):
    * `M5.A43A/B`: `earlierPrescribedLove`/`earlierPrescribedHate`, i.e. attribution plus prescription in one name;
    * `M5.A48`: `prescribedFatherExemplar(a)`; the Father is not an argument;
    * `M5.A45A`: `filialPurpose()`, opaque purpose;
    * `M5.A45B`: `divineSunOnEvilAndGood() ∧ divineRainOnRighteousAndUnrighteous()`, "structured" but nullary.
  * ROM 14:21: `CBA.Romans01.14.preferAbstain`, `…abstentionPreferableForBrother(ROM, x, y, a)`.
  * The epistles: `CBA.Philippians01.prescribedAction(ctx, person, action)` (149 uses), `prohibitedAction` (51), `prescribedDirectedAction` (112).
  * MAT 7:17–19 is encoded **twice with no link**:
    * `CBA.Sermon01.MAT7.{treeFruit,treeIncompatibility,cutTree}()` (opaque, nullary);
    * `R21.MAT.7.{17.good,17.bad,18.good,18.bad,19.tree}` (structured).
    * In the structured version, 7:18 "cannot bear" becomes plain negation: `∀t. analogy_tree_quality(t, good) → ¬analogy_bears_quality(t, bad)`.
* **Lean semantics.** Every force is an independent, uninterpreted relation symbol. Neither "prescribed ⇒ permitted" nor its failure is a theorem; both are simply absent. Modal impossibility and mere non-occurrence coincide.
* **Loss.**
  * No reasoning about force: a prescription and a prohibition of the same content are not recognizable as such.
  * Preference and prohibition are distinguished only lexically.
  * Purposes and exemplars have no content object.
  * The speaker is often missing: `prescribedAction` has no speaker argument, which survives only in claim metadata.
* **Minimal change.** WP2: `Force × Content` (append-only), plus adapter records per legacy predicate family. The adapter needs the claim's `speaker` metadata, a field-level mapping that requires human review (adapter class).
* **Evidence (countermodels, `Content.lean`).**
  * `force_not_factive`
  * `force_independent` (any two distinct forces)
  * `report_not_endorsement`
  * `preference_not_prohibition`
  * `attitudes_not_closed`
  * `closure_nonexplosion`
  * `rom1421_preference_not_prohibition`
  * Mut08

#### A8. MAT 9:34: an accusation whose content is not a proposition

* **Where.** `workspaces/r21b/MatthewResponses02.lean`; `R21.MAT.9.34.accusation`; MAT 9:34 `7c00ac15…`.
* **AST.** `attributed_accusation(Matthew, Pharisees, Jesus, expelThroughDemonPrince)`
* **Lean semantics.** A 4-place relation whose accused content is an `action` constant.
* **Loss.** The accused content cannot be negated, compared or quoted. A report of a report cannot be expressed.
* **Minimal change (append-only).** Nested content act `R22.MAT.9.34.accusationReport`: narrator `report` ⟨Pharisees (`group`, the registry sort) `assert` ⟨`expels_through_demon_prince(Jesus)`⟩⟩.
* **Evidence.**
  * `mat934_report_not_endorsement`: the historical claim holds, the nested report occurs, there is no endorsement, and the accused content is false in the model.
  * Mut08 (report ⇒ endorsement unprovable).
  * Mut04 (a same-signature alias breaks validation).
  * Mut05 (Pharisees → scribes breaks validation).
  * Mut07 (wrong claim id breaks validation).

#### A9. JON 3:4 / 3:10: a warning is not a prediction of fact

* **Where.** `workspaces/r7/RecoveredJON.lean`; `CANON.JON.3.4.warning` (JON 3:4 `a938149d…`) and `CANON.JON.3.10.relent` (JON 3:10 `2da15325…`).
* **AST.** `reported_city_overturn_warning(narrative, Jonah, Nineveh, fortyDays)`; `narrated_divine_relents_disaster(narrative, LORD, Nineveh)`.
* **Lean semantics.** The warned content is spread over the arguments of one relation. The "disaster" relented from is not connected to it.
* **Loss.** The text's relation between warning and outcome cannot be stated. Encoding the warning as an asserted prediction would make 3:10 contradict it; the registry rightly avoids that, but only by making the content opaque.
* **Minimal change (append-only).** Content act `R22.JON.3.4.warningContent` with content `overturned_within(Nineveh, fortyDays)`.
* **Evidence.** `jonah_warning_consistent`: both historical claims hold, the warning act occurs, and its content is false. This is consistent without inserting the "if-repent" condition the registry explicitly refuses to insert.

#### A10. Identity: mentions are fragmented, and one reuse is undeclared (→ WP3)

* **Where.** `data/CORPUS_METRICS.json → surface_name_groups`, `constant_book_span`.
* **Examples.**
  * Jesus has 6 keys: `luke10.Jesus_as_reported`, `CBA.Foundations01.{MAT22,LUK10}.Jesus`, `CBA.Sermon01.MAT7.Jesus`, `R21.MAT.Jesus`, `CBA.GospelContinuation1417.Jesus`.
  * Luke 10:25–37 is encoded in four disjoint namespaces: `CBA.Foundations01` (19 claims), `CG1` (7), `EX` (1), `EXAMPLE` (1), including `cg1.LUK10.samaritan` vs `CBA.Foundations01.LUK10.Samaritan`.
  * `CBA.Romans01.*` reuses `CBA.Thess01.Paul` ("Paul as individually identified speaker") in 13 ROM-witnessed claims. 53 constants span more than one book.
* **Lean semantics.**
  * Keys are mentions; `I.entity` assigns referents with no constraint, so there is no unique-name assumption. That is correct.
  * But coreference and distinctness can only be written as raw `eq` atoms (5 uses), and nothing records *why* or *by whom* they were decided.
* **Loss.** Cross-module relational structure (who does what across books) is unreachable, and the Romans reuse is an undeclared identity decision.
* **Minimal change (append-only sidecar).**
  * `coreference_candidate` / `distinctness_candidate` records with witnesses and status.
  * Used through `transport_const`, never by merging keys.
* **Evidence.** `collapse_satisfies`, `mentions_undetermined`, `improper_transfer` (truth does not transfer between keys without a coreference premise), `transport_const` (it does with one), and Mut05.

#### A11. Vocabulary: one-use names, and identical signatures that are not aliases

* **Where.** `data/CONSOLIDATION_CANDIDATES.json`.
* **Examples.**
  * `prescribedAction [context, person, action]` in `James01`/`JohnFirst01`/`Philippians01`, with identical descriptions (32/6/149 uses).
  * `prohibitedAction` ×3, `prescribedDirectedAction` ×3, `addressed [person, group]` ×5.
  * Context-only arity variants: `brotherRelation` vs `brother_relation`.
  * Luke 10:35: `promisesExtraExpense` vs `CG1.parable_promises_additional_repayment`.
* **Lean semantics.** Distinct keys denote independent relations. Identical signatures and descriptions create no logical connection (`same_signature_not_alias`).
* **Loss.** Reuse is impossible without renaming, and renaming is forbidden. 87.7 % of used predicates occur in exactly one claim.
* **Minimal change (adapter).**
  * Vocabulary adapter records with **named argument roles**, an explicit argument permutation, and an equivalence premise, used through `transport_pred`.
  * Each group is reviewed separately.
  * Never rename, delete or merge keys.
* **Evidence.** `same_signature_not_alias`, `transport_pred`, Mut04.

#### A12. Time and genealogy (GEN 5; a prophetic passage)

* **Where.** `CG1.GEN5.{3.father, 5.death, sequence}`: CG1 pilot, **no Lean declaration in the export**.
* **AST.** `narrated_father_of(GEN5, Adam, Seth)`, `narrated_died(GEN5, Adam)`, `narrated_precedes(GEN5, SethBirth, AdamDeath)`.
* **Lean semantics.** `narrated_precedes` is uninterpreted; its registry description says "no global ordering or transitivity axiom supplied".
* **Loss.**
  * The events `SethBirth`/`AdamDeath` are not linked to the `father_of`/`died` facts (those have no event argument).
  * Lifespans (GEN 5:5) are not represented.
  * `precedes_cycle_consistent`: even a 2-cycle is consistent.
* **Minimal change.**
  * Event-argument adapters (neo-Davidsonian: birth and death events with participant roles), plus a per-context `StrictOrderPremise`.
  * Quantities and arithmetic come later, in a research module.
* **Evidence.** `precedes_cycle_consistent`, `precedes_asymm` (under the premise only).
* **Prophetic control (Obadiah).** `cba.oba.v1.{predicts_event, content_action, content_divine_actor, content_group_patient}` is an existing, organically grown reified-content pattern. It is the best in-corpus model for WP2 and should be generalized, not replaced. OBA 12–14 prohibitions are guarded by `disaster_case`.

#### A13. Evidence (question D): four values exist, but they are not connected to anything

* **Where.** `workspaces/foundation_CHAD_R3A/EvidencePair.lean` (`CHAD.E`, Belnap/FDE).
* **Loss.** The evidence algebra is related neither to the classical `Prop` semantics nor to claim syntax.
* **Prototype (research only, `Evidence.lean`).**
  * `ev` evaluates the ground, quantifier-free, implication-free, equality-free fragment.
  * Theorems: `ev_classical` (classical valuations agree with `denote`), `fde_nonexplosion`, `unknown_not_false`, `fde_material_mp_fails`.
  * Implication is deliberately left without an FDE meaning, because material implication in FDE does not support modus ponens.
  * Provenance store: `value_duplicate`, `attestation_not_endorsement`, `value_not_independence`. The lattice value cannot distinguish duplicate from independent evidence, so that distinction must live in provenance, outside the lattice.
* **Change class.** Later research, not a work package (§6.6).

#### A14. Payoff-sign geometry (question G)

* **Prototype (`Structure.lean`).**
  * `payoff_insufficient`: no function of the payoff deltas reproduces the coercion evidence on the matched pair G001.
  * `g001_matched`: equal sign classes, different evidence.
  * `sign3_scale`: sign classes are invariant under positive rescaling.
* **Meaning.** The abstraction proves what a scalar model cannot express: matched-payoff discrimination requires a non-payoff channel. No moral score is defined or implied.
* **Change class.** Later research.

### 2.5 Sample audit by window (relational class; 373 distinct claims)

A claim is counted in every window it has a witness in, so the rows can sum to more than 373. The genealogy row covers every `kind = genealogy` claim in the registry.

| window | claims | R | S1 | W1 | P | O |
|---|---:|---:|---:|---:|---:|---:|
| MAT 5:43–48 | 9 | 5 | 0 | 0 | 1 | 3 |
| MAT 7:17–19 | 8 | 5 | 0 | 0 | 0 | 3 |
| MAT 8 | 46 | 23 | 17 | 6 | 0 | 0 |
| MAT 9 | 42 | 16 | 22 | 4 | 0 | 0 |
| MAT 14 | 18 | 7 | 2 | 9 | 0 | 0 |
| MAT 15 | 10 | 3 | 3 | 3 | 0 | 1 |
| MAT 16 | 5 | 1 | 1 | 1 | 0 | 2 |
| MAT 17 | 7 | 0 | 2 | 5 | 0 | 0 |
| LUK 10:25–37 | 28 | 3 | 2 | 17 | 0 | 6 |
| ROM 7:15–19 | 4 | 3 | 0 | 0 | 0 | 1 |
| ROM 14:3 | 3 | 2 | 0 | 0 | 0 | 1 |
| ROM 14:21 | 2 | 1 | 0 | 0 | 0 | 1 |
| ROM 15:2 | 2 | 1 | 0 | 0 | 0 | 1 |
| 1CO 12:22 | 2 | 1 | 0 | 0 | 0 | 1 |
| 1CO 15:13–17 | 4 | 3 | 0 | 0 | 0 | 1 |
| 2CO 2:6–8 | 6 | 3 | 0 | 2 | 0 | 1 |
| 2CO 8:12–14 | 6 | 1 | 0 | 3 | 0 | 2 |
| 2CO 9:7 | 4 | 3 | 0 | 0 | 0 | 1 |
| GAL 6:1–5 | 9 | 6 | 0 | 0 | 0 | 3 |
| GAL 6:10 | 2 | 2 | 0 | 0 | 0 | 0 |
| 1TI 5:19 | 1 | 1 | 0 | 0 | 0 | 0 |
| 2TI 2:2 | 2 | 1 | 0 | 0 | 0 | 1 |
| 1PE 3:15–16 | 7 | 5 | 0 | 0 | 0 | 2 |
| 1PE 5:1–3 | 8 | 7 | 0 | 0 | 0 | 1 |
| JON 1 | 24 | 1 | 6 | 13 | 0 | 4 |
| JON 2 | 12 | 0 | 0 | 5 | 0 | 7 |
| JON 3 | 13 | 1 | 3 | 8 | 0 | 1 |
| JON 4 | 16 | 0 | 4 | 6 | 0 | 6 |
| OBA 1 | 67 | 38 | 10 | 19 | 0 | 0 |
| genealogy claims (all books) | 8 | 0 | 6 | 0 | 0 | 2 |
| **sample (distinct claims)** | **373** | **142** | **77** | **101** | **1** | **52** |

What the table shows:
* **Where structure is good, it comes from reified content and shared vocabulary.** OBA 1 is 38 / 67 R through the `predicts_event` + `content_*` pattern. MAT 8–9 rely on shared narrative relations such as `narrated_performed` and `event_patient`.
* **Where it is poor, it comes from one-use names.** LUK 10:25–37 is 17 / 28 W1, JON 1–4 is 32 / 65 W1, and JON 2 (the psalm) is mostly opaque.
* **The epistolary windows are mostly R, but with dormant guards.** Their formulas are guarded universals whose guards (`person_addressed`, `addressed`) are never witnessed (§2.4 A6). "R" therefore reports formula shape, not live connectivity. That is why §2.3 pairs it with the guard and connectivity measures.

---

## 3. Minimal semantic kernel

### 3.1 Design choice

**Intrinsic typing + de Bruijn indices + inert binder-name annotations**, with a **hybrid** bridge: the raw AST is checked *extrinsically* by `elaborate`, and the typed syntax is *intrinsic*.

* Intrinsic typing makes ill-sorted formulas unrepresentable and `denote` total, so theorems carry no well-formedness side conditions.
* De Bruijn indices remove capture and freshness obligations. Binder names are kept as annotations that `denote` ignores, so the serialized AST is reproduced exactly (`elaborate_erase`).
* *Locally nameless* (Charguéraud 2012) pays off when formulas are substituted into open formulas under binders. CBA needs only closed renamings of keys, so it is not needed here.
* *PHOAS* (Chlipala 2008) gives cheap semantics but loses structural printing, and with it the exact round trip.
* The historical `Domain`, `Rel`, `Interpretation`, `PredicateKey`, `ConstantKey` and `SortTag` are reused **unchanged**. The kernel is a conservative layer over `CBA.Framework`, not a replacement for it.

### 3.2 Typed syntax and semantics (condensed from `lean/CBAKernel/Syntax.lean`)

```lean
abbrev Ctx := List SortTag
inductive Var : Ctx → SortTag → Type where
  | zero {Γ s} : Var (s :: Γ) s
  | succ {Γ s t} : Var Γ s → Var (t :: Γ) s
inductive Term (Γ : Ctx) : SortTag → Type where
  | var {s} : Var Γ s → Term Γ s
  | const (k : ConstantKey) : Term Γ k.sort            -- a mention, not a referent
inductive Args (Γ : Ctx) : List SortTag → Type where
  | nil : Args Γ []
  | cons {s ss} : Term Γ s → Args Γ ss → Args Γ (s :: ss)
inductive Formula : Ctx → Type where
  | atom (p : PredicateKey) : Args Γ p.sorts → Formula Γ
  | eq : Term Γ s → Term Γ s → Formula Γ
  | not : Formula Γ → Formula Γ
  | and | or | imp | iff : Formula Γ → Formula Γ → Formula Γ
  | all (x : String) (s : SortTag) : Formula (s :: Γ) → Formula Γ   -- x is an inert annotation
  | ex  (x : String) (s : SortTag) : Formula (s :: Γ) → Formula Γ
def denote (I : Interpretation D) : Formula Γ → Env D Γ → Prop
  | .atom p as, ρ => as.apply I ρ (I.relation p)
  | .eq a b, ρ    => a.eval I ρ = b.eval I ρ
  | .not φ, ρ     => ¬ denote I φ ρ
  | .and φ ψ, ρ   => denote I φ ρ ∧ denote I ψ ρ        -- or, imp, iff likewise (classical)
  | .all _ s φ, ρ => ∀ x : D s, denote I φ (.cons x ρ)
  | .ex _ s φ, ρ  => ∃ x : D s, denote I φ (.cons x ρ)
abbrev Holds (I : Interpretation D) (φ : Formula []) : Prop := denote I φ .nil
```

### 3.3 Serialized AST, checker and named reference semantics (condensed from `Raw.lean`)

```lean
inductive RTerm | var (x : String) | const (k : String)
inductive RFormula                      -- one-to-one with the CBA-1.0 JSON formula object
  | atom (p : String) (args : List RTerm) | eq (a b : RTerm) | not (φ : RFormula)
  | and | or | imp | iff (φ ψ : RFormula) | all | ex (x : String) (s : SortTag) (φ : RFormula)
structure Sig where preds : List (String × List SortTag); consts : List (String × SortTag)
abbrev NCtx := List (String × SortTag)           -- named context, innermost first
def elaborate (Sg : Sig) : (Γn : NCtx) → RFormula → Option (Formula (NCtx.sorts Γn))
  -- unknown predicate/constant, arity or sort mismatch, ill-sorted eq, free variable,
  -- and shadowing (a binder rebinding a name in scope) all yield `none`
def NSem (Sg : Sig) (I : Interpretation D) : RFormula → NEnv D → Prop
  -- direct, name-based Tarskian semantics of the raw AST; ill-formed pieces denote False
```

### 3.4 WP1 theorems (all proved; axioms: `propext` at most, see §4.3)

```lean
-- General preservation: for EVERY accepted serialized formula, in every domain, interpretation
-- and environment, the typed denotation equals the named reference semantics.
theorem elaborate_sound : ∀ (φ : RFormula) (Γn : NCtx) (ψ : Formula (NCtx.sorts Γn)),
    elaborate Sg Γn φ = some ψ → ∀ ρ, (NSem Sg I φ (toNEnv Γn ρ) ↔ denote I ψ ρ)
-- Exact syntactic faithfulness: erasing the elaboration gives back the input, binder names,
-- argument order, identifiers and sorts included.
theorem elaborate_erase : ∀ φ Γn ψ, elaborate Sg Γn φ = some ψ → ψ.erase (NCtx.names Γn) = φ
theorem elaborate_injective (h₁ : elaborate Sg Γn φ₁ = some ψ) (h₂ : elaborate Sg Γn φ₂ = some ψ) : φ₁ = φ₂
-- Translation validation of one historical declaration (Bridge.lean)
structure Validated (I : Interpretation D) (c : Candidate) (ident : String) (Sg : Sig) (raw : RFormula) : Prop where
  ident_eq : c.metadata.ident = ident                         -- ID preservation
  typed    : ∃ ψ, elaborate Sg [] raw = some ψ ∧ (c.content ↔ Holds I ψ)
theorem Validated.reference (h : Validated I c ident Sg raw) : c.content ↔ NSem Sg I raw []
-- generated, one per claim, e.g.
theorem validated_C_M5_A44A_dab4e2ea8d (D) (I : Interpretation D) :
  Validated I (CBA.Generated.Baseline.under_C_M5_A44A_dab4e2ea8d D I) "M5.A44A" sig_… raw_… := ⟨rfl, _, rfl, Iff.rfl⟩
```

**Strongest realistic preservation theorem.** The strongest statement that is still honest combines three parts:
* `elaborate_sound` (all formulas);
* `elaborate_erase` (no information loss);
* per-claim `Validated` (the *historical* Lean term equals the reified one, definitionally).

A single theorem "the Python emitter is correct" is not realistic, because the emitter is not a Lean object. Translation validation (Pnueli et al. 1998; Necula 2000) is the right tool. It certifies each output rather than the program.

### 3.5 Content, force and certificates (WP2, condensed from `Content.lean`)

```lean
inductive Force | report | assert | question | prescribe | permit | prohibit | warn
                | promise | predict | hypothesize | purpose | endorse
inductive Content | prop (φ : Formula []) | act (speaker : ConstantKey) (f : Force) (ctx : ConstantKey) (body : Content)
structure ActModel (D : Domain) where
  I : Interpretation D
  occurs  : ConstantKey → Force → ConstantKey → Content → Prop   -- which acts occur; NO closure
  prefers : ConstantKey → ConstantKey → Content → Content → Prop -- comparative preference, its own relation
structure Certificate where
  premises : List (Formula []); conclusion : Formula []
  sound : ∀ D (I : Interpretation D), (∀ p ∈ premises, Holds I p) → Holds I conclusion
```

**Inference rules (the only ones).**
* **R1 (certificate):** if `C : Certificate` and all of `C.premises` hold under `I`, then `C.conclusion` holds (`Certificate.apply`). Premises are hypotheses, not axioms.
* **R2 (∧-elimination closure, optional):** a model may close the acts of one speaker, force and context under ∧-elimination (`ConjClosed`). Even then, `closure_nonexplosion` shows that prescribing and prohibiting the same atomic content yields no act about any other atomic content, so there is no deontic explosion.
* **There is no necessitation, and no force-to-force rule.** Each invalid inference below has a countermodel in Lean.

| Invalid inference | Countermodel |
|---|---|
| act(f, φ) ⇒ φ (any force is factive) | `force_not_factive` |
| act(f, X) ⇒ act(g, X) for f ≠ g (e.g. prescribe ⇒ permit, warn ⇒ predict, report ⇒ assert) | `force_independent` |
| report(n, assert(s, X)) ⇒ endorse(n, X), or ⇒ assert(s, X) | `report_not_endorsement` |
| prefers(s, A, B) ⇒ prohibit(s, B) | `preference_not_prohibition`, `rom1421_preference_not_prohibition` |
| act(f, φ) ∧ act(f, φ → ψ) ⇒ act(f, ψ) (closure under consequence) | `attitudes_not_closed` |
| prescribe(φ) ∧ prohibit(φ) ⇒ prescribe(ψ) (explosion), even under ∧-closure | `closure_nonexplosion` |

`prescribe ⇒ permit` is *not* adopted. In standard deontic logic it is the D axiom, and it would have to be argued from the text case by case, not assumed (cf. Chellas 1980 on non-normal modal systems; Ross 1941). Nesting `act` inside `Content` *is* quotation, so a report of a report is representable (A8).

### 3.6 Identity, coreference and vocabulary (WP3, `Identity.lean`)

```lean
-- statements abbreviated; exact forms in Identity.lean
-- transport along a coreference PREMISE (never a global axiom)
theorem transport_const (hab : I.entity ⟨a, s⟩ = I.entity ⟨b, s⟩) (φ : Formula Γ) (ρ) :
    denote I (φ.substConst a b s) ρ ↔ denote I φ ρ
theorem transport_pred (hpq : I.relation ⟨p, ss⟩ = I.relation ⟨q, ss⟩) (φ : Formula Γ) (ρ) :
    denote I (φ.substPred p q ss) ρ ↔ denote I φ ρ
theorem improper_transfer (hab : a ≠ b) : ∃ D I, Holds I (p a) ∧ ¬ Holds I (p b)   -- no premise, no transfer
theorem mentions_undetermined (hab : a ≠ b) : (∃ D I, I.entity a = I.entity b) ∧ (∃ D I, I.entity a ≠ I.entity b)
theorem same_signature_not_alias (hpq : p ≠ q) : ∃ D I, Holds I (p as) ∧ ¬ Holds I (q as)
def Entails (Δ) (φ ψ : Formula []) := ∀ D I, Δ I → Holds I φ → Holds I ψ
def DefEquiv (Δ) (φ ψ) := Entails Δ φ ψ ∧ Entails Δ ψ φ
```

**Six relations kept apart** (question E). From weakest logical commitment to strongest:

| Relation | Formal content | Logical force |
|---|---|---|
| α-equivalence | same `Formula` up to binder annotations; `denote` ignores annotations by definition | none needed (definitional) |
| key renaming | `substConst` / `substPred` | only with a coreference/alias premise (`transport_*`) |
| argument permutation | adapter with role map π (planned `transport_adapter`) | only with an adapter premise |
| definitional equivalence | `DefEquiv Δ φ ψ` | relative to stated premises Δ |
| entailment | `Entails Δ φ ψ`, `Certificate` | relative to stated premises |
| thematic similarity | hyperedge of kind `similar` | **none**: navigation only |

**Typed hypergraph.**
* Nodes are claims, sidecar records and constant keys.
* A hyperedge is `{kind, members : List (Role × NodeId), certificate? : Option Certificate}`.
* Only an edge whose `certificate` is present and whose premises are among its members has logical force, via R1.
* Edges such as `sameSourceWindow`, `refinementOf` (e.g. linking `CBA.Sermon01.MAT7.*` to `R21.MAT.7.*`) and `similar` are navigation, not inference.

### 3.7 Four-valued evidence (question D, research module `Evidence.lean`)

* `ev V : Formula Γ → Option CHAD.E` is defined on ground atoms, ¬, ∧ and ∨ via the unchanged historical Belnap algebra. Everything else returns `none`, which deliberately **includes implication**: FDE material implication fails modus ponens (`fde_material_mp_fails`).
* `ev_classical` states that for classical valuations, `ev` is two-valued and *designated* exactly when `denote` holds in the induced interpretation. That is the bridge between FDE, the classical `Prop` and the reified syntax.
* Four distinctions are kept apart:
  * **object negation** (`.not φ`, inside the formula) vs **negative evidence** (`Record.supports = false`, about the formula);
  * **unknown** (`u`, `unknown_not_false`) vs **contradiction** (`b`, `fde_nonexplosion`);
  * **attestation** vs **endorsement** (separate channels; `attestation_not_endorsement`);
  * **duplicate** vs **independent** evidence. The lattice cannot see this (`value_not_independence`), so independence must be counted in provenance, e.g. by source identity in the spirit of provenance semirings (Green et al. 2007).
* Finite-domain quantifiers and equality are not yet in the fragment; see later research (§6.6).

### 3.8 Trusted base vs what Lean checks

| Trusted (outside Lean) | Checked by Lean |
|---|---|
| Lean 4.36.0 kernel (binary pinned) and the axioms `propext`, `Quot.sound` | well-sortedness, arity, scope, no shadowing (`elaborate`) |
| JSON decoding of the registry (Python `json`) and SHA-256 (`hashlib`) | equality of meaning between each historical declaration and its reified formula (`validated_*`) |
| canonical source extraction (`source/verses.jsonl`, pinned) | ID preservation (`Validated.ident_eq`) |
| the JSON→`RFormula` transcription in `tools/gen_bridges.py` (purely syntactic) | soundness for all formulas (`elaborate_sound`) and exact round trip (`elaborate_erase`) |
| natural-language interpretation and its review (human) | every countermodel, certificate and transport theorem |

**Note on the transcription.** If `gen_bridges.py` mis-transcribed a formula, the bridge would fail by `rfl` unless the historical emitter `framework.py` made *the same* mistake. Trust therefore reduces to two independent transcriptions agreeing (residual risk R2 in §7).

---

## 4. Prototype

### 4.1 Contents

* **Lean.** 10 kernel modules in `lean/CBAKernel/`, generated fixture bridges `lean/CBAKernel/Bridges/Sample0001.lean` (15 claims), `lean/Audit/AxiomAudit.lean`, and 12 mutation controls in `lean/Mutations/`.
* **Tools.** `tools/` holds the integrity gate, lineage rebuild, bridge generator, parallel compiler, axiom policy check, metric scripts, fixture checker, fixture mutation controls, receipt writer and the top-level `build_all.sh`.
* **Sidecars.** `schemas/r22_sidecar.schema.json` (`cba.r22.sidecar.v0`) and `fixtures/R22_SIDECAR_FIXTURES.json` (12 records, 7 new vocabulary entries).

### 4.2 Build commands

```bash
tools/build_all.sh /path/to/CBA_DEV_R21_CLAUDE /path/to/new/workdir
```

Requirements: Lean 4.36.0 at `~/.elan/toolchains/*v4.36.0*/bin/lean` (override with `LEAN=`), `python3`, `bash`, `bc`. The archive is read-only input. Steps and gates (the exit code names the failed gate):

| Step | What runs | Gate |
|---|---|---|
| 0 | `verify_pins.py`: 436 export members, 7 pins, Lean binary hash | 2 |
| 1 | `build_lineage.sh`: copy the 35 qualified modules unchanged, compile, run 10 historical negative controls; `axiom_policy.py` over the lineage's `#print axioms` output | 3 |
| 2 | compile the kernel modules against the unmodified lineage | 4 |
| 3 | regenerate the fixture bridges from the registry; must be byte-identical to the packaged copy | 5 |
| 4 | `gen_bridges.py` + `compile_bridges.sh`: one `validated_*` theorem per historical declaration (15 parts, 4 in parallel); every part must compile, the number of checked theorems must equal the number of declarations, and every bridge must stay within the axiom policy | 5 |
| 5 | 12 mutation controls; each must **fail** | 6 |
| 6 | axiom audit of every kernel declaration; the audit must be non-empty and every axiom must be in {`propext`, `Quot.sound`} | 7 |
| 7 | registry metrics (§2); every script must succeed | 9 |
| 8 | `check_fixtures.py` (registry, source, compiled names); `fixture_mutations.py` (7 corrupted copies, each must be rejected) | 8 |

### 4.3 Execution status

Every entry below was executed for this report. The figures are copied from `data/BUILD_RECEIPT.json`.

| Item | Result | Receipt field |
|---|---|---|
| Export integrity | 436 / 436 members hash-equal; 7 / 7 pins equal; Lean binary = `LEANHASH` | `integrity` |
| Historical lineage | 35 / 35 modules compiled; 10 / 10 historical negative controls fail as required; 11,514 `#print axioms` entries, only `propext`/`Quot.sound` (11,437 none · 71 `propext` · 6 both) | `lineage` |
| Kernel | 11 / 11 modules compiled (`Syntax`, `Raw`, `Bridge`, `Erase`, `Models`, `Content`, `Identity`, `Evidence`, `Structure`, `Bridges/Sample0001`, `Fixtures`) with 0 warnings; source scan outside comments, 24 files: 0 `sorry`, 0 `admit`, 0 `axiom` declarations | `kernel` |
| Kernel axiom audit | 666 declarations: 566 use no axiom · 95 `propext` · 5 `propext, Quot.sound` (`ConjSub.and_inv`, `closure_conjClosed`, `closure_nonexplosion`, `fde_nonexplosion`, `sign3_scale`); `Classical.choice` and `sorryAx` absent | `kernel_axiom_audit` |
| Axiom policy {`propext`, `Quot.sound`} | `axiom_policy.py` passes on the lineage (11,514 entries), the corpus bridges (2,803) and the kernel audit (666) | `axiom_policy` |
| Fixture bridges | byte-identical regeneration from the registry (`SAME`) | `fixture_bridge_determinism` |
| Corpus translation validation | 2,877 registry claims, of which 2,803 have a historical declaration: **2,803 / 2,803 `validated_*` theorems checked** in 15 / 15 parts, 0 error lines, axioms `propext` only. The other 74 (all `CG1.*`) are NOT_COMPILED / NOT_VALIDATED. | `corpus_bridges` |
| Mutation controls | 12 / 12 fail as required | `mutation_controls` |
| Sidecar fixture file | 12 records, 7 new vocabulary entries, 0 errors | `fixture_file_check` |
| Fixture-file mutation controls | 7 / 7 rejected | `fixture_file_mutation_controls` |
| Wall time | 4 min 18 s, 4 parallel Lean jobs, from an empty work directory | — |

Key theorems and their axioms (`data/KERNEL_AXIOM_AUDIT.txt`):

| Axioms | Theorems |
|---|---|
| `propext` | `elaborate_sound`, `elaborate_erase`, `Validated.reference`, `transport_const`, `ev_classical`, `cert1Co15`, `feedings_distinct` |
| none | `payoff_insufficient` |
| `propext, Quot.sound` | `closure_nonexplosion` |

Nothing in this package is marked `NOT_COMPILED` except:
* the **74 CG1 pilot claims**, whose Lean module is not in the export, so they could be neither compiled nor validated;
* the **planned** theorems of §6, which are specified but not yet written.

### 4.4 Guarantee → control matrix

| Guarantee | Positive evidence | Negative / mutation control (must fail) |
|---|---|---|
| argument order is preserved | `validated_*` by `rfl` | Mut01 (swap two same-sort arguments of GC 16:9–10) |
| implication direction is preserved | `validated_*` | Mut02 (reverse 1CO 15:13) |
| guards are not dropped | `validated_*` | Mut03 (M5.A44A without `addressed`) |
| predicate identity (no silent aliasing) | `same_signature_not_alias` | Mut04 (same-signature alias of `attributed_accusation`) |
| constant identity (no silent coreference) | `improper_transfer` | Mut05 (Pharisees → scribes) |
| binder sorts are preserved | `validated_*` | Mut06 (`b : group` instead of `person`) |
| claim IDs are preserved | `Validated.ident_eq` | Mut07 (wrong claim id) |
| report ≠ endorsement | `report_not_endorsement` | Mut08 (prove report ⇒ endorsement) |
| distinctness only from a premise | `feedings_distinct` | Mut09 (derive distinctness without the sidecar) |
| no FDE modus ponens for material implication | `fde_material_mp_fails` | Mut10 (`decide` refutes it) |
| certificates need all their premises | `cert1Co15` | Mut11 (drop the 15:17 premise) |
| no shadowing | `reject_shadowing` | Mut12 (claim the shadowed formula is accepted) |
| checker rejects malformed input | `reject_{unknown_predicate,arity,sort,eq_sort,free_variable}` | — (positive `= none` proofs) |
| sidecar witnesses match the pinned source | `check_fixtures.py` | `m_witness_hash` |
| sidecar keys have registry sorts | `check_fixtures.py` | `m_speaker_sort` (the exact slip found and fixed in F8 during this work) |
| no self-ratification | `check_fixtures.py` | `m_self_ratified` |
| append-only targets | `check_fixtures.py` | `m_target_renamed` |
| new vocabulary stays in `cba.r22.*` | `check_fixtures.py` | `m_vocab_namespace` |
| sidecar formulas are closed | `check_fixtures.py` | `m_free_variable` |
| fixture ↔ compiled Lean | `check_fixtures.py` | `m_lean_name` |

### 4.5 Source-grounded before/after fixtures

| # | Source | Before (unmodified declaration) | After (append-only sidecar) |
|---|---|---|---|
| F1 | MAT 5:44, OBA 1:4 | `m5a44a_roundtrip`, `oba04_reference` (meaning made explicit) | — |
| F2 | OBA 1:4 | `oba04_prediction_not_entailed` | `R22.OBA.04.unconditionalPrediction`: `oba04_after_entails_prediction`, `…_excludes_countermodel` |
| F3 | 1CO 15:13–17, 20 | three isolated implications | `R22.1CO.15.13-17.chain`, `…15.20.christRaised`, `…13+20.modusTollens`: `cert1Co15`, `cert1Co15_historical`, `certModusTollens` |
| F4 | MAT 8:2–3 | `mat8_noncomposition` | `R22.MAT.8.2.leperConditionalContent`, `…8.3.willingContent`, `…8.2-3.contentCertificate`: `certMat8`, `mat8_no_attribution` |
| F5 | MAT 14:20, 15:37, 16:9–10 | `feedings_collapse` | `R22.GC.16.distinctFeedings`: `feedings_distinct`, `distinct_excludes_collapse` (control: `twoMen_excludes_collapse`) |
| F6 | MAT 5:44 | `m5a44a_vacuous` | `R22.M5.A44A.addresseeExists`: `m5a44a_instance` |
| F7 | JON 3:4, 3:10 | content opaque | `R22.JON.3.4.warningContent`: `jonah_warning_consistent` |
| F8 | MAT 9:34 | accused content is a constant | `R22.MAT.9.34.accusationReport`: `mat934_report_not_endorsement` |
| F9 | ROM 14:21 | preference fused into a name | `R22.ROM.14.21.comparativePreference`: `rom1421_preference_not_prohibition` (schematic contents; see R5) |

**Grounding.** Every fixture record carries `(node_id, reference, source_text_sha256)` triples copied mechanically from the pinned `source/verses.jsonl` and re-verified by `check_fixtures.py`. Every speaker and context key exists in the registry with the stated sort. The Romans speaker is `CBA.Thess01.Paul`, the key the Romans module itself uses.

### 4.6 Sidecar schema (summary)

`cba.r22.sidecar.v0` (`schemas/r22_sidecar.schema.json`):

* **Record types:** `candidate_claim`, `derived_claim` (with `certificate`), `scope_fact`, `distinctness_candidate`, `coreference_candidate`, `vocabulary_adapter`, `content_act`, `content_preference`, `derived_content`.
* **Mandatory on every record:**
  * `id` (prefix `R22.`);
  * `authority_class = FORMAL_SPECIFICATION`;
  * `review_status = UNRATIFIED_CANDIDATE`;
  * `targets`: historical IDs, referenced only;
  * ≥ 1 `witness`;
  * `limitations`;
  * `provenance.ratified_by = null`;
  * `lean` (before/after/controls).
* **Formulas:** the CBA-1.0 AST, unchanged.
* **Contents:** `{prop}` or a nested `{act: {speaker, force, context, content}}`.
* **New vocabulary:** `cba.r22.*`, with named `roles` of the same length as `sorts`; schematic placeholders must set `opaque: true`.

---

## 5. Compatibility and migration

* **Append-only by construction.**
  * New Lean code lives in the `CBA.Kernel.*` namespace and `import`s the historical modules unchanged.
  * Bridges are separate modules.
  * Sidecars use new IDs (`R22.*`) and new vocabulary (`cba.r22.*`).
  * No historical identifier is renamed, deleted or redefined, and no historical hash changes. The lineage rebuild in step 1 is the proof of that.
* **Change classes.**

  | Item | Class |
  |---|---|
  | WP1 kernel and bridges | append-only |
  | WP2 content and acts | append-only (records) + adapter (legacy predicate families → force × content, field-level mapping of the `speaker` metadata) |
  | WP3 identity and scope | append-only (records) + adapter (vocabulary groups) |

  **No schema change is needed for R22.** A future `CBA-2.0` claim format that carries content and force natively would be a schema change (version bump). Do not start it before gates G1–G3 have passed.
* **Migration path.**
  1. Freeze the R21c lineage; this receipt is the baseline.
  2. Land WP1.
  3. Make translation validation a *build gate for new claims*: a new historical-style declaration must also elaborate, and validate, in the kernel. This is a build check on formal artefacts, not runtime admission of anything.
  4. Add sidecars round by round.
  5. Report the §2.3 measures every round.
* **Two encodings, one meaning.** Where legacy and sidecar encodings coexist (e.g. MAT 7:17–19), they are linked by `refinementOf` / `sameSourceWindow` hyperedges without logical force, until a reviewer supplies an equivalence premise.

---

## 6. Authoritative R22 handover

### 6.1 Order, gates and parallelism

```
G0 integrity + lineage rebuild (this receipt)
 └─ WP1  reified syntax, verified bridge, corpus validation        → G1
      ├─ WP2  content, force, certificates        → G2     (parallel after G1)
      └─ WP3  identity, scope, vocabulary sidecars → G3     (parallel after G1)
            └─ later research (§6.6), only after G2 and G3
```

**Parallel tasks**, none of which blocks WP1:
* (a) recover the CG1 pilot module, so the 74 missing claims can be compiled and validated;
* (b) human review of the 12 fixture records;
* (c) review of the 12 non-nullary consolidation groups;
* (d) curation of textual-addressee scope facts for the top unwitnessed guards (§2.4 A6).

**Global stop conditions** (stop, report, do not work around):
* any pin or lineage hash changes;
* a step would require editing a qualified module;
* any kernel declaration needs an axiom beyond `propext`/`Quot.sound`;
* a proposal requires applying an interpretation to a real person, or making it executable;
* a reviewer is unavailable for a ratification decision (the work stays `UNRATIFIED_CANDIDATE` and does not proceed as if ratified).

### 6.2 WP1: reified typed syntax and verified bridge (prototype complete; harden and land)

* **Files.** `lean/CBAKernel/{Syntax,Raw,Erase,Bridge,Models}.lean`; generated `CBAKernel/Bridges/Part*.lean`; `tools/{gen_bridges.py,compile_bridges.sh,verify_pins.py,axiom_policy.py,build_all.sh,receipt.py}`.
* **Data structures.** `Var`, `Term`, `Args`, `Formula`, `Env` (intrinsic); `RTerm`, `RFormula`, `Sig`, `NCtx`, `NEnv` (raw).
* **APIs.**
  * `elaborate : Sig → NCtx → RFormula → Option (Formula _)`
  * `Formula.erase`
  * `denote`, `Holds`, `NSem`
  * `Validated`
* **Done.** `elaborate_sound`, `elaborate_erase`, `elaborate_injective`, `Validated.reference`, 2,803 `validated_*`.
* **To add (theorem statements):**
  * `elaborate_complete`: `∀ ψ : Formula (NCtx.sorts Γn), WellNamed Γn ψ → InSig Sg ψ → elaborate Sg Γn (ψ.erase (NCtx.names Γn)) = some ψ`. With `elaborate_erase`, this gives a bijection between accepted ASTs and well-named typed formulas.
  * `Formula.anon` and `denote_anon : denote I φ.anon ρ ↔ denote I φ ρ`, i.e. α-equivalence as syntax.
  * `validated_all`: a single Lean list of `(id, raw, sig)` together with a proof that every entry is `Validated`. This gives a corpus-level statement and not only 2,803 separate theorems.
* **Trusted assumptions.** §3.8.
* **Compatibility.** Append-only.
* **Acceptance tests.**
  * `build_all.sh` exits 0;
  * the number of validated theorems equals the number of claims with a declaration;
  * determinism is `SAME`;
  * 12/12 mutations fail;
  * the axiom audit contains only `{propext, Quot.sound}`;
  * the source scan finds 0 `sorry`/`admit`/`axiom`.
* **HOLD if:**
  * any registry formula that the historical emitter accepted is rejected by `elaborate` (emitter/checker disagreement — investigate; never patch the historical module);
  * any bridge fails;
  * regeneration is not byte-identical.
* **Do not build:**
  * a new compiler that replaces `framework.py`;
  * PHOAS/HOAS encodings;
  * proof automation over interpretations;
  * a reading campaign to raise counts.

### 6.3 WP2: content, force and certificates

* **Files.**
  * `lean/CBAKernel/Content.lean` (exists).
  * New `ContentOpen.lean`: `Content : Ctx → Type`, acts under binders, i.e. quantifying into the act. This is needed for ROM 14:21 and every guarded directive.
  * New `Certificates.lean`: premise provenance as record IDs, plus composition.
  * Sidecar types `content_act`, `content_preference`, `derived_claim`, `derived_content`.
* **Theorem statements.**
  * `Certificate.cut : (C₁.conclusion ∈ C₂.premises) → Certificate` with premises `C₁.premises ++ C₂.premises.erase C₁.conclusion`.
  * `Certificate.weaken` (extra premises preserve soundness).
  * `no_necessitation : ∃ D M φ, (∀ D' I', Holds I' φ) ∧ ¬ M.occurs s .prescribe c (.prop φ)`.
  * Open-content versions of the six countermodels of §3.5.
  * `adapter_sound` for each legacy family, e.g. `prescribedAction(ctx,p,a)` ↦ `act(speaker(meta), prescribe, ctx, does(p,a))`: the meaning is preserved relative to the adapter premise.
* **Reuse.** Generalize the Obadiah pattern (`predicts_event` + `content_*`) as the first legacy family.
* **Acceptance tests.**
  * Fixtures F4, F7, F8 and F9 rewritten with open contents.
  * New mutation controls (each must fail):
    * `prescribe ⇒ permit` unprovable;
    * `warn ⇒ predict` unprovable;
    * `question ⇒ assert` unprovable;
    * `promise ⇒ predict(fact)` unprovable.
  * Every adapter has a validation theorem on ≥ 3 real claims.
* **HOLD if:** an inference between forces is added without a certificate; any closure beyond ∧-elimination is added; an act's content is evaluated as an obligation on a real person.
* **Do not build:** standard deontic logic with necessitation, a command interpreter, a satisfaction checker for directives, or any score.

### 6.4 WP3: identity, scope and vocabulary sidecars

* **Files.**
  * `lean/CBAKernel/Identity.lean` (exists).
  * New `Sidecar.lean`: interprets a record as a premise `Interpretation D → Prop`. Examples: `CorefPremise a b s := I.entity a = I.entity b`, `DistinctPremise`, `ScopeFact` (a closed formula), `AdapterPremise p q π`.
  * `tools/{check_fixtures.py, fixture_mutations.py, corpus_metrics.py}`; `fixtures/*.json`.
* **Theorem statements.**
  * `transport_adapter (h : AdapterPremise p q π I) : denote I (φ.adapt p q π) ρ ↔ denote I φ ρ`.
  * `distinct_premise_excludes_collapse`.
  * `scope_fact_instantiates`: generalizes `m5a44a_instance` to any guarded rule whose guard atoms are covered by scope facts.
  * `sidecar_conservative`: adding records never changes the truth of a historical declaration in a model, because records are hypotheses, not definitions.
* **Acceptance tests.**
  * All records pass `check_fixtures.py`; all 7 fixture mutations are rejected; Mut04, Mut05 and Mut09 fail.
  * Every coreference record cites ≥ 1 witness and is reviewed.
  * The §2.3 measures are recomputed with sidecars included (live rules and connectivity must be reported both with and without sidecars).
* **HOLD if:**
  * a record renames, merges or deletes a key;
  * an alias is introduced without an equivalence premise;
  * name similarity alone is treated as identity;
  * a scope fact denotes a non-textual (real) person.
* **Do not build:** automatic entity resolution, a global unique-name assumption, key merging, or embedding-based "similarity" with logical force.

### 6.5 Plan per round

1. Rerun G0 on the new snapshot.
2. Land WP1 additions.
3. Open WP2 and WP3 in parallel.
4. Review fixtures with humans.
5. Recompute the §2.3 measures.
6. Write a receipt.

Each round ends with `BUILD_RECEIPT.json` and a one-page delta: new records, measures before and after, controls.

### 6.6 Later research (not work packages)

* **FDE over finite domains.**
  * Quantifiers as finite joins/meets over explicitly enumerated domains, and equality as evidence about identity records.
  * A bridge to `PolynomialCompiler.lean` only for the exact ground fragment where `ev` is defined, proved by an `ev_poly` agreement theorem.
* **Temporal and event algebra.**
  * Per-context `StrictOrderPremise`, Allen-style interval relations (Allen 1983) only where the text states them, and event arguments for genealogies.
* **Parables and exemplars.** Analogy contexts as separate interpretations (`treeAnalogy` is already a context key) with explicit bridge premises. Nothing transfers from an analogy without a certificate.
* **Argument graphs.** Support edges are `Certificate`s. Attack and rebuttal relations à la Dung (1995) are not needed until the corpus contains disputed readings recorded as such.
* **Payoff-sign geometry.** Keep it at the level of `payoff_insufficient`/`sign3_scale` (structural invariants). Do not compute scores.

---

## 7. Residual risks and questions

**Risks.**

* **R1. The trusted transcription.** Bridges certify agreement between `gen_bridges.py` and the historical emitter. A bug shared by both would pass. *Mitigation:* `elaborate_erase` checks the reverse direction syntactically; a second, independent transcription (e.g. Lean-side `Lean.Json` decoding) would remove the shared-bug risk.
* **R2. Metric scripts are trusted code.** While preparing this report, one of my own helper scripts mis-parsed witness book codes and undercounted multi-book constants (it reported 0 instead of 53). It was found by cross-checking and corrected before any number here was written. *Mitigation:* treat metric scripts like code; add unit tests over small synthetic registries before relying on trend lines.
* **R3. Opaque content stays opaque.** The kernel does not fix the 1,235 opaque claims. It makes them countable and gives them a route (WP2 contents).
* **R4. Interpretive risk moves into sidecars.** Every record is a reading. The schema forces witnesses, limitations and `ratified_by = null`, but only human review can judge the reading. The OBA 1:4 "even if" reading and the GC 16 distinctness are candidates, not corrections.
* **R5. Schematic contents.** F9 (ROM 14:21) uses nullary placeholder contents (`opaque: true`). A faithful version needs open contents (WP2 `ContentOpen`).
* **R6. Classical logic.** Some argumentative conclusions are only reachable classically (1CO 15: `¬¬R`, not `R`). Admitting `Classical.choice` is a governance decision with consequences for the whole audit policy.
* **R7. Misuse of scope facts.** Textual-addressee facts could be misread as application to present-day persons. *Mitigation:* a schema rule, a checker rule and a HOLD condition all require text-internal referents.
* **R8. CG1 gap.** 74 claims (including GEN 5 and part of Luke 10) cannot be validated until their module is recovered.
* **R9. Metric gaming.** The §2.3 measures could be raised artificially, e.g. with scope facts written only to make rules "live". *Mitigation:* report the measures with and without sidecars, and never set them as targets.

**Questions for the project.**

1. Should translation validation (WP1) become a mandatory build gate for every new claim from R22 onward?
2. Who is authorized to review sidecar records? Which roles may move a record beyond `UNRATIFIED_CANDIDATE`, and with what evidence?
3. Is a classical-logic exception (`Classical.choice`) ever acceptable for argument reconstruction, or should `¬¬`-conclusions remain the policy?
4. Should textual-addressee scope facts be curated centrally (one record per letter/discourse) or per claim?
5. For legacy families without a speaker argument (`prescribedAction`), is claim-level `speaker` metadata authoritative enough for an adapter?
6. Can the CG1 pilot module be recovered so that all 2,877 claims are covered?

---

## Appendix A. Prior art (selective; each item is used in the design)

* N. G. de Bruijn, "Lambda calculus notation with nameless dummies, a tool for automatic formula manipulation, with application to the Church-Rosser theorem", *Indagationes Mathematicae* 34 (1972) 381–392. Nameless binders (§3.1).
* T. Altenkirch, B. Reus, "Monadic presentations of lambda terms using generalized inductive types", *CSL 1999*, LNCS 1683. Intrinsically typed syntax (§3.1).
* A. Charguéraud, "The locally nameless representation", *Journal of Automated Reasoning* 49 (2012). The alternative considered and rejected (§3.1).
* A. Chlipala, "Parametric higher-order abstract syntax for mechanized semantics", *ICFP 2008*; and *Certified Programming with Dependent Types*, MIT Press 2013. PHOAS trade-off; typed denotational interpreters (§3.1).
* A. Pnueli, M. Siegel, E. Singerman, "Translation validation", *TACAS 1998*, LNCS 1384; G. C. Necula, "Translation validation for an optimizing compiler", *PLDI 2000*. Per-output certification (§3.4).
* X. Leroy, "Formal verification of a realistic compiler", *Communications of the ACM* 52(7) (2009). The contrast case of a verified compiler (§3.4).
* L. de Moura, S. Ullrich, "The Lean 4 theorem prover and programming language", *CADE-28* (2021).
* N. D. Belnap, "A useful four-valued logic", in J. M. Dunn, G. Epstein (eds.), *Modern Uses of Multiple-Valued Logic*, Reidel 1977; J. M. Dunn, "Intuitive semantics for first-degree entailments and 'coupled trees'", *Philosophical Studies* 29 (1976). FDE (§3.7).
* T. J. Green, G. Karvounarakis, V. Tannen, "Provenance semirings", *PODS 2007*. Counting independent support outside the truth lattice (§3.7).
* J. R. Searle, D. Vanderveken, *Foundations of Illocutionary Logic*, Cambridge UP 1985. Force/content separation (§3.5).
* A. Ross, "Imperatives and logic", *Theoria* 7 (1941); B. F. Chellas, *Modal Logic: An Introduction*, Cambridge UP 1980; A. Kratzer, "What 'must' and 'can' must and can mean", *Linguistics and Philosophy* 1 (1977). Why no necessitation, no D axiom by default, and context-relative modality (§3.5).
* D. Davidson, "The logical form of action sentences" (1967), in N. Rescher (ed.), *The Logic of Decision and Action*; T. Parsons, *Events in the Semantics of English*, MIT Press 1990. Event arguments (A12, §6.6).
* R. Reiter, "Equality and domain closure in first-order databases", *Journal of the ACM* 27(2) (1980). Why there is no unique-name assumption (§3.6).
* J. F. Allen, "Maintaining knowledge about temporal intervals", *Communications of the ACM* 26(11) (1983). Interval relations (§6.6).
* P. M. Dung, "On the acceptability of arguments and its fundamental role in nonmonotonic reasoning, logic programming and n-person games", *Artificial Intelligence* 77(2) (1995). Argument graphs, deferred (§6.6).
* A. Hogan et al., "Knowledge graphs", *ACM Computing Surveys* 54(4) (2021). Reification and typed hyperedges (§3.6).

## Appendix B. File map

| Path | Purpose |
|---|---|
| `lean/CBAKernel/Syntax.lean` | typed de Bruijn syntax and classical semantics into the historical `Interpretation` |
| `lean/CBAKernel/Raw.lean` | serialized AST, `Sig`, `elaborate`, `NSem`, `elaborate_sound` |
| `lean/CBAKernel/Erase.lean` | `Formula.erase`, `elaborate_erase`, `elaborate_injective` |
| `lean/CBAKernel/Bridge.lean` | `Validated`, `Validated.reference` |
| `lean/CBAKernel/Models.lean` | one-point models for countermodels, `collapse_satisfies` |
| `lean/CBAKernel/Content.lean` | forces, quoted content, `ActModel`, countermodels, `Certificate` |
| `lean/CBAKernel/Identity.lean` | key/predicate substitution, transport theorems, identity countermodels, `Entails`, `DefEquiv` |
| `lean/CBAKernel/Evidence.lean` | FDE fragment evaluation, classical collapse, provenance records |
| `lean/CBAKernel/Structure.lean` | temporal premise; payoff-sign prototype |
| `lean/CBAKernel/Fixtures.lean` | F1–F9 before/after fixtures and checker rejection controls |
| `lean/CBAKernel/Bridges/Sample0001.lean` | generated bridges for the 15 fixture claims (byte-reproducible) |
| `lean/Audit/AxiomAudit.lean` | axiom audit of every kernel declaration |
| `lean/Mutations/Mut01…Mut12` | mutation controls (each must fail) |
| `tools/` | build, integrity, generation, axiom policy, metrics, fixture checks, receipt |
| `schemas/r22_sidecar.schema.json` | sidecar schema `cba.r22.sidecar.v0` |
| `fixtures/R22_SIDECAR_FIXTURES.json` | 12 source-grounded sidecar records |
| `data/` | receipt, integrity check, metrics, sample audit summary, consolidation and event-reuse candidates, fixture checks (described in `data/README.md`) |
