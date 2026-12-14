import CBAKernel.Bridges.Sample0001
import CBAKernel.Content
import CBAKernel.Identity
import CBAKernel.Erase

/-!
# Source-grounded before/after fixtures (R22 research prototype)

Every "before" statement is about an **unmodified historical declaration** (`under_C…`),
compiled from the qualified lineage. Every "after" object is an **append-only sidecar**
formula with a new identifier; no historical identifier is renamed, deleted or redefined.
All sidecar formulas are FORMAL_SPECIFICATION / UNRATIFIED_CANDIDATE.
-/

namespace CBA.Kernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001

/-- Closed formula from a serialized AST (fallback `⊤` only if the checker rejects it; every
fixture below also proves acceptance by `rfl`). -/
def Formula.top : Formula [] := .all "_" .person (.eq (.var .zero) (.var .zero))

def ofRaw (Sg : Sig) (raw : RFormula) : Formula [] :=
  match elaborate Sg [] raw with
  | some ψ => ψ
  | none => Formula.top

def memStr (x : String) : List String → Bool
  | [] => false
  | y :: ys => if y = x then true else memStr x ys

/-- One-point model in which exactly the listed predicate keys are true. -/
def onlyKeysI (ks : List String) : Interpretation UnitD :=
  ⟨fun k => constRel UnitD (memStr k.ident ks = true) k.sorts, fun _ => ()⟩

abbrev OBA04 := @CBA.Generated.RecoveredOBA.under_C_CANON_OBA_04_broughtDown_e9751ecb2a
abbrev M5A44A := @CBA.Generated.Baseline.under_C_M5_A44A_dab4e2ea8d
abbrev CO15_13 := @CBA.Generated.CorinthiansFirst01.under_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030
abbrev CO15_14 := @CBA.Generated.CorinthiansFirst01.under_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6
abbrev CO15_17 := @CBA.Generated.CorinthiansFirst01.under_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965
abbrev MAT8_2 := @CBA.Generated.MatthewHealing01.under_C_R21_MAT_8_2_request_692ae1758f
abbrev MAT8_3 := @CBA.Generated.MatthewHealing01.under_C_R21_MAT_8_3_willing_dd6dad1abc
abbrev MAT8_28 := @CBA.Generated.MatthewResponses02.under_C_R21_MAT_8_28_twoMen_d61a31fee3
abbrev MAT9_34 := @CBA.Generated.MatthewResponses02.under_C_R21_MAT_9_34_accusation_ae5e774d3a
abbrev GC14 := @CBA.Generated.Matthew1417Draft01.under_C_CBA_GospelContinuation1417_14_satisfaction_ed15243aed
abbrev GC15 := @CBA.Generated.Matthew1417Draft01.under_C_CBA_GospelContinuation1417_15_satisfaction_8d84e679ae
abbrev GC16 := @CBA.Generated.Matthew1417Draft01.under_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d
abbrev JON3_4 := @CBA.Generated.RecoveredJON.under_C_CANON_JON_3_4_warning_9c2cfc2252
abbrev JON3_10 := @CBA.Generated.RecoveredJON.under_C_CANON_JON_3_10_relent_4346b305b1

/-! ## F1 — end-to-end meaning of a historical declaration (WP1) -/

/-- The unmodified OBA 1:4 declaration means exactly what the reference semantics assigns to
its serialized AST (general theorem + kernel-checked translation validation). -/
theorem oba04_reference (D : Domain) (I : Interpretation D) :
    (OBA04 D I).content ↔
      NSem sig_C_CANON_OBA_04_broughtDown_e9751ecb2a I raw_C_CANON_OBA_04_broughtDown_e9751ecb2a [] :=
  (validated_C_CANON_OBA_04_broughtDown_e9751ecb2a D I).reference

/-- Re-serialization is exact for a real claim (IDs, argument order, binder names, sorts). -/
theorem m5a44a_roundtrip :
    (ofRaw sig_C_M5_A44A_dab4e2ea8d raw_C_M5_A44A_dab4e2ea8d).erase [] = raw_C_M5_A44A_dab4e2ea8d :=
  elaborate_erase sig_C_M5_A44A_dab4e2ea8d raw_C_M5_A44A_dab4e2ea8d [] _ rfl

/-! ## F2 — OBA 1:4: concessive "even if" flattened into a material conditional -/

/-- **Before.** The registry encoding holds in a model in which the predicted event is absent:
the claim does not entail the prediction (the antecedent is an imagined, hyperbolic case). -/
theorem oba04_prediction_not_entailed :
    (OBA04 UnitD (collapse False)).content ∧
    ¬ (collapse False).relation ⟨"cba.oba.v1.predicts_event", [.context, .event, .time]⟩ () () () :=
  ⟨fun h => False.elim h, id⟩

def sigOBA04after : Sig :=
  ⟨sig_C_CANON_OBA_04_broughtDown_e9751ecb2a.preds ++
    [("cba.r22.v1.concessive_case", [.context, .event, .disposition])],
   sig_C_CANON_OBA_04_broughtDown_e9751ecb2a.consts⟩

/-- **After (append-only sidecar `R22.OBA.04.unconditionalPrediction`).** Unconditional
prediction plus an explicit concessive relation to the imagined case. -/
def rawOBA04after : RFormula :=
  .and (.atom "cba.oba.v1.predicts_event" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.oracleHorizon"])
  (.and (.atom "cba.oba.v1.content_action" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.action.bringDown"])
  (.and (.atom "cba.oba.v1.content_divine_actor" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.LORD"])
  (.and (.atom "cba.oba.v1.content_group_patient" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.Edom"])
        (.atom "cba.r22.v1.concessive_case" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.eagleStarsExaltation"]))))

theorem oba04_after_accepted : (elaborate sigOBA04after [] rawOBA04after).isSome = true := rfl

/-- The sidecar entails the prediction in every interpretation, and excludes the "before"
countermodel; the historical claim is untouched and still holds wherever it held. -/
theorem oba04_after_entails_prediction (D : Domain) (I : Interpretation D)
    (h : Holds I (ofRaw sigOBA04after rawOBA04after)) :
    I.relation ⟨"cba.oba.v1.predicts_event", [.context, .event, .time]⟩
      (I.entity ⟨"canon.OBA.oracle", .context⟩) (I.entity ⟨"canon.OBA.event.04.broughtDown", .event⟩)
      (I.entity ⟨"canon.OBA.oracleHorizon", .time⟩) := h.1

theorem oba04_after_excludes_countermodel :
    ¬ Holds (collapse False) (ofRaw sigOBA04after rawOBA04after) := fun h => h.1

/-! ## F3 — 1 Cor 15:13–17: an argument certificate over the registry's own premises -/

def P13 : Formula [] := ofRaw sig_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030
  raw_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030
def P14 : Formula [] := ofRaw sig_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6
  raw_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6
def P17 : Formula [] := ofRaw sig_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965
  raw_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965

def sig1Co15 : Sig :=
  ⟨sig_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030.preds ++
     sig_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6.preds ++
     sig_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965.preds,
   sig_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6.consts ++
     sig_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965.consts⟩

/-- Derived content (sidecar `R22.1CO.15.13-17.chain`, status: derived by certificate). -/
def rawChain : RFormula :=
  .imp (.not (.atom "CBA.CorinthiansFirst01.resurrectionOfDeadInArgument" [.const "CBA.CorinthiansFirst01.1CO"]))
    (.and (.atom "CBA.CorinthiansFirst01.preachingWorthlessInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.group.Paul_and_associates"])
    (.and (.atom "CBA.CorinthiansFirst01.faithWorthlessInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.group.Corinthian_addressees"])
    (.and (.atom "CBA.CorinthiansFirst01.faithFutileInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.group.Corinthian_addressees"])
          (.atom "CBA.CorinthiansFirst01.stillInSinsInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.group.Corinthian_addressees"]))))

theorem chain_accepted : (elaborate sig1Co15 [] rawChain).isSome = true := rfl

/-- **Certificate.** The three registry conditionals (15:13/16, 15:14, 15:17) jointly entail
the chained conditional. The premises are hypotheses, not axioms; nothing is asserted. -/
def cert1Co15 : Certificate where
  premises := [P13, P14, P17]
  conclusion := ofRaw sig1Co15 rawChain
  sound := by
    intro D I h
    have h13 : Holds I P13 := h _ (.head _)
    have h14 : Holds I P14 := h _ (.tail _ (.head _))
    have h17 : Holds I P17 := h _ (.tail _ (.tail _ (.head _)))
    intro hnr
    have hnc := h13 hnr
    exact ⟨(h14 hnc).1, (h14 hnc).2, (h17 hnc).1, (h17 hnc).2⟩

/-- The certificate applies to the unmodified historical declarations themselves. -/
theorem cert1Co15_historical (D : Domain) (I : Interpretation D)
    (h13 : (CO15_13 D I).content) (h14 : (CO15_14 D I).content) (h17 : (CO15_17 D I).content) :
    Holds I cert1Co15.conclusion :=
  cert1Co15.apply I (by
    intro p hp
    simp only [cert1Co15, List.mem_cons, List.mem_nil_iff, or_false] at hp
    rcases hp with rfl | rfl | rfl
    · exact h13
    · exact h14
    · exact h17)

/-- Candidate sidecar for 1 Cor 15:20 (currently only inside an opaque block claim). -/
def P20 : Formula [] :=
  .atom ⟨"CBA.CorinthiansFirst01.ChristRaisedInArgument", [.context, .divineReferent]⟩
    (.cons (.const ⟨"CBA.CorinthiansFirst01.1CO", .context⟩)
      (.cons (.const ⟨"CBA.CorinthiansFirst01.divineReferent.Christ", .divineReferent⟩) .nil))

def Rres : Formula [] :=
  .atom ⟨"CBA.CorinthiansFirst01.resurrectionOfDeadInArgument", [.context]⟩
    (.cons (.const ⟨"CBA.CorinthiansFirst01.1CO", .context⟩) .nil)

/-- Paul's modus tollens (15:13 with 15:20) as a certificate. Under the lineage's axiom
policy (no `Classical.choice`) the constructive conclusion is `¬¬R`; obtaining `R` would need
classical double-negation elimination, an explicit governance decision. -/
def certModusTollens : Certificate where
  premises := [P13, P20]
  conclusion := .not (.not Rres)
  sound := by
    intro D I h hnr
    exact (h P13 (.head _)) hnr (h P20 (.tail _ (.head _)))

/-! ## F4 — MAT 8:2–3: content-level composition (before: impossible; after: certificate) -/

def ks82 : List String := ["CBA.GospelR21.action_target", "CBA.GospelR21.reported_willing"]

/-- **Before.** Both historical declarations hold while the leper's "you can" content fails:
8:2 uses `content_willing`/`content_capable` in context `leperSpeech`, 8:3 uses
`reported_willing` in context `Matthew`, so not even content-level modus ponens applies. -/
theorem mat8_noncomposition :
    (MAT8_2 UnitD (onlyKeysI ks82)).content ∧ (MAT8_3 UnitD (onlyKeysI ks82)).content ∧
    ¬ (onlyKeysI ks82).relation ⟨"CBA.GospelR21.content_capable", [.context, .person, .action]⟩ () () () :=
  ⟨⟨rfl, fun h => nomatch h⟩, ⟨rfl, rfl⟩, fun h => nomatch h⟩

def jesus : ConstantKey := ⟨"R21.MAT.Jesus", .person⟩
def leper : ConstantKey := ⟨"R21.MAT.8.leper", .person⟩
def matthew : ConstantKey := ⟨"R21.Matthew", .context⟩
def leperSpeech : ConstantKey := ⟨"R21.MAT8.leperSpeech", .context⟩

def Wc : Formula [] := .atom ⟨"cba.r22.content.v1.willing", [.person, .action]⟩
  (.cons (.const jesus) (.cons (.const ⟨"R21.action.cleanseLeper", .action⟩) .nil))
def Ac : Formula [] := .atom ⟨"cba.r22.content.v1.able", [.person, .action]⟩
  (.cons (.const jesus) (.cons (.const ⟨"R21.action.cleanseLeper", .action⟩) .nil))

/-- **After.** Reified contents with a shared content vocabulary: the leper's conditional
content and the reported willingness compose by a content-level certificate … -/
def certMat8 : Certificate where
  premises := [.imp Wc Ac, Wc]
  conclusion := Ac
  sound := fun _ _ h => (h _ (.head _)) (h _ (.tail _ (.head _)))

/-- … while no act, attribution or truth is produced: both speakers' acts occur, yet nobody
is represented as asserting the conclusion, and the content itself may fail. -/
theorem mat8_no_attribution :
    ∃ (D : Domain) (M : ActModel D),
      M.occurs leper .assert leperSpeech (.prop (.imp Wc Ac)) ∧
      M.occurs jesus .assert matthew (.prop Wc) ∧
      ¬ M.occurs jesus .assert matthew (.prop Ac) ∧
      ¬ M.occurs leper .assert leperSpeech (.prop Ac) ∧
      ¬ Holds M.I Ac := by
  have h1 : Content.prop Ac ≠ .prop (.imp Wc Ac) := fun h => by injection h with h; cases h
  have h2 : Content.prop Ac ≠ .prop Wc := fun h => by
    injection h with h; injection h with _ hp _; injection hp with hs; exact absurd hs (by decide)
  refine ⟨UnitD, falseActs (fun _ _ _ b => b = .prop (.imp Wc Ac) ∨ b = .prop Wc),
    Or.inl rfl, Or.inr rfl, ?_, ?_, atom_false _ _⟩ <;>
  · intro h; rcases h with h | h
    · exact h1 h
    · exact h2 h

/-! ## F5 — MAT 14–16: two feeding episodes are not formally distinct -/

/-- **Before.** The 14:20, 15:37 and 16:9–10 declarations all hold in the collapse model, in
which `feeding14` and `feeding15` co-refer: the registry does not distinguish the episodes. -/
theorem feedings_collapse :
    (GC14 UnitD (collapse True)).content ∧ (GC15 UnitD (collapse True)).content ∧
    (GC16 UnitD (collapse True)).content ∧
    (collapse True).entity ⟨"CBA.GospelContinuation1417.event.feeding14", .event⟩ =
      (collapse True).entity ⟨"CBA.GospelContinuation1417.event.feeding15", .event⟩ :=
  ⟨trivial, trivial, ⟨trivial, trivial⟩, rfl⟩

def sigDistinct : Sig := ⟨[], [("CBA.GospelContinuation1417.event.feeding14", .event),
  ("CBA.GospelContinuation1417.event.feeding15", .event)]⟩

/-- **After (sidecar `R22.GC.16.distinctFeedings`, witnesses MAT 16:9–10).** -/
def rawDistinct : RFormula :=
  .not (.eq (.const "CBA.GospelContinuation1417.event.feeding14") (.const "CBA.GospelContinuation1417.event.feeding15"))

theorem distinct_accepted : (elaborate sigDistinct [] rawDistinct).isSome = true := rfl

/-- With the sidecar, two *distinct* invoked episodes follow from the historical 16:9–10 claim. -/
theorem feedings_distinct (D : Domain) (I : Interpretation D)
    (h16 : (GC16 D I).content) (hd : Holds I (ofRaw sigDistinct rawDistinct)) :
    ∃ e₁ e₂ : D .event, e₁ ≠ e₂ ∧
      I.relation ⟨"CBA.GospelContinuation1417.reportedPersonInvokesPriorEpisode",
          [.context, .person, .group, .event, .event]⟩
        (I.entity ⟨"CBA.GospelContinuation1417.context16Leaven", .context⟩)
        (I.entity ⟨"CBA.GospelContinuation1417.Jesus", .person⟩)
        (I.entity ⟨"CBA.GospelContinuation1417.disciples", .group⟩) e₁
        (I.entity ⟨"CBA.GospelContinuation1417.event.leavenExchange", .event⟩) ∧
      I.relation ⟨"CBA.GospelContinuation1417.reportedPersonInvokesPriorEpisode",
          [.context, .person, .group, .event, .event]⟩
        (I.entity ⟨"CBA.GospelContinuation1417.context16Leaven", .context⟩)
        (I.entity ⟨"CBA.GospelContinuation1417.Jesus", .person⟩)
        (I.entity ⟨"CBA.GospelContinuation1417.disciples", .group⟩) e₂
        (I.entity ⟨"CBA.GospelContinuation1417.event.leavenExchange", .event⟩) :=
  ⟨_, _, hd, h16.1, h16.2⟩

theorem distinct_excludes_collapse : ¬ Holds (collapse True) (ofRaw sigDistinct rawDistinct) :=
  fun h => h rfl

/-- Control: the registry's own warranted inequality (MAT 8:28, two men) already excludes
the collapse model. -/
theorem twoMen_excludes_collapse : ¬ (MAT8_28 UnitD (collapse True)).content :=
  fun h => h.2.2 rfl

/-! ## F6 — MAT 5:44 (legacy M5.A44A): a guarded universal can be vacuous -/

/-- **Before.** The historical declaration holds when nobody is addressed, and then nobody is
prescribed anything: the claim alone yields no instance. -/
theorem m5a44a_vacuous :
    (M5A44A UnitD (collapse False)).content ∧
    ¬ ∃ a b : UnitD .person,
      (collapse False).relation ⟨"legacy.AdversaryInterpretation.prescribedLove", [.person, .person]⟩ a b :=
  ⟨fun _ _ h => False.elim h, fun ⟨_, _, h⟩ => h⟩

def sigAddressee : Sig := ⟨[("legacy.AdversaryInterpretation.addressed", [.person])], []⟩

/-- **After (sidecar `R22.M5.A44A.addresseeExists`, witness MAT 5:44 "I tell you").** -/
def rawAddressee : RFormula := .ex "a" .person (.atom "legacy.AdversaryInterpretation.addressed" [.var "a"])

theorem addressee_accepted : (elaborate sigAddressee [] rawAddressee).isSome = true := rfl

theorem m5a44a_instance (D : Domain) (I : Interpretation D) (h : (M5A44A D I).content)
    (hx : Holds I (ofRaw sigAddressee rawAddressee)) :
    ∃ a : D .person, ∀ b : D .person,
      I.relation ⟨"legacy.AdversaryInterpretation.enemy", [.person, .person]⟩ a b →
      I.relation ⟨"legacy.AdversaryInterpretation.prescribedLove", [.person, .person]⟩ a b :=
  let ⟨a, ha⟩ := hx
  ⟨a, fun b => h a b ha⟩

/-! ## F7 — JON 3:4 and 3:10: a warning is not a prediction of fact -/

def overturned : Formula [] := .atom ⟨"cba.r22.content.v1.overturned_within", [.place, .quantity]⟩
  (.cons (.const ⟨"canon.JON.Nineveh", .place⟩) (.cons (.const ⟨"canon.JON.fortyDays", .quantity⟩) .nil))

def ksJon : List String := ["cba.jon.v1.reported_city_overturn_warning", "cba.jon.v1.narrated_divine_relents_disaster"]

/-- Both historical claims hold, the warning act (with reified content) occurs, and the
warned outcome does not obtain — consistent, as the narrative requires. -/
theorem jonah_warning_consistent :
    ∃ (D : Domain) (M : ActModel D),
      (JON3_4 D M.I).content ∧ (JON3_10 D M.I).content ∧
      M.occurs ⟨"canon.JON.Jonah", .person⟩ .warn ⟨"canon.JON.narrative", .context⟩ (.prop overturned) ∧
      ¬ Holds M.I overturned :=
  ⟨UnitD, ⟨onlyKeysI ksJon, fun _ f _ _ => f = .warn, fun _ _ _ _ => False⟩,
    rfl, rfl, rfl, fun h => nomatch h⟩

/-! ## F8 — MAT 9:34: reporting an accusation is not endorsing it -/

def accusedContent : Formula [] := .atom ⟨"cba.r22.content.v1.expels_through_demon_prince", [.person]⟩
  (.cons (.const jesus) .nil)

theorem mat934_report_not_endorsement :
    ∃ (D : Domain) (M : ActModel D),
      (MAT9_34 D M.I).content ∧
      M.occurs ⟨"R21.MAT.narrator", .person⟩ .report matthew
        (.act ⟨"R21.MAT.9.Pharisees", .group⟩ .assert matthew (.prop accusedContent)) ∧
      ¬ M.occurs ⟨"R21.MAT.narrator", .person⟩ .endorse matthew (.prop accusedContent) ∧
      ¬ Holds M.I accusedContent :=
  ⟨UnitD, ⟨onlyKeysI ["CBA.GospelR21.attributed_accusation"], fun _ f _ _ => f = .report,
    fun _ _ _ _ => False⟩, rfl, rfl, (fun h => nomatch h), (fun h => nomatch h)⟩

/-! ## F9 — ROM 14:21: preference for abstention is not a prohibition -/

theorem rom1421_preference_not_prohibition :
    ∃ (D : Domain) (M : ActModel D),
      M.prefers ⟨"CBA.Thess01.Paul", .person⟩ ⟨"CBA.Romans01.ROM", .context⟩
        (.prop (.atom ⟨"cba.r22.content.v1.abstains", []⟩ .nil))
        (.prop (.atom ⟨"cba.r22.content.v1.eats_causing_stumbling", []⟩ .nil)) ∧
      ¬ M.occurs ⟨"CBA.Thess01.Paul", .person⟩ .prohibit ⟨"CBA.Romans01.ROM", .context⟩
        (.prop (.atom ⟨"cba.r22.content.v1.eats_causing_stumbling", []⟩ .nil)) :=
  preference_not_prohibition _ _ _ _

/-! ## Checker rejection controls (positive tests: the checker answers `none`) -/

def sigCtl : Sig := ⟨[("p", [.person]), ("r", [.person, .person])], [("c", .person), ("g", .group)]⟩

theorem reject_shadowing :
    elaborate sigCtl [] (.all "x" .person (.all "x" .person (.atom "p" [.var "x"]))) = none := rfl
theorem reject_unknown_predicate : elaborate sigCtl [] (.atom "q" [.const "c"]) = none := rfl
theorem reject_arity : elaborate sigCtl [] (.atom "r" [.const "c"]) = none := rfl
theorem reject_sort : elaborate sigCtl [] (.atom "p" [.const "g"]) = none := rfl
theorem reject_eq_sort : elaborate sigCtl [] (.eq (.const "c") (.const "g")) = none := rfl
theorem reject_free_variable : elaborate sigCtl [] (.atom "p" [.var "y"]) = none := rfl

end CBA.Kernel.Fixtures
