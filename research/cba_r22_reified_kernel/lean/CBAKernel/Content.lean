import CBAKernel.Models

/-!
# WP2 — reified speech acts over quoted content (research prototype)

Content is *syntax* (`Formula []`, possibly nested inside further acts). An `ActModel`
interprets the base vocabulary and, separately and without any closure, records which
acts occur in a source context. Consequently:

* no force is factive (a reported/prescribed/predicted/endorsed content may fail);
* distinct forces are logically independent (permission ⇏ prescription, report ⇏
  endorsement, preference ⇏ prohibition …) unless a reviewed premise links them;
* attitudes are not closed under consequence (no logical omniscience);
* even if the optional ∧-elimination rule is adopted, conflicting directives do not
  explode (`closure_nonexplosion`);
* logical force between contents is carried only by explicit `Certificate`s whose
  premises are hypotheses (never axioms) and whose conclusion is never attributed.

Nothing here evaluates the moral status of any act, ranks anything, or determines
anyone's obligations: forces are labels of depicted acts, not normative facts.
-/

namespace CBA.Kernel
open CBA.Framework

/-- Forces distinguished by the assignment (question B). -/
inductive Force where
  | report | assert | question | prescribe | permit | prohibit | warn | promise
  | predict | hypothesize | purpose | endorse
  deriving DecidableEq, Repr

/-- Quoted content: a closed typed formula, or a nested act with quoted content. -/
inductive Content where
  | prop (φ : Formula [])
  | act (speaker : ConstantKey) (force : Force) (ctx : ConstantKey) (body : Content)

/-- Interpretation of the base vocabulary plus uninterpreted act and preference records. -/
structure ActModel (D : Domain) where
  I : Interpretation D
  occurs : ConstantKey → Force → ConstantKey → Content → Prop
  prefers : ConstantKey → ConstantKey → Content → Content → Prop

/-- What would be the case if a content obtained (acts obtain iff they occur). -/
def Content.holds {D : Domain} (M : ActModel D) : Content → Prop
  | .prop φ => Holds M.I φ
  | .act s f c b => M.occurs s f c b

/-- A model over the one-point domain whose atoms are all false. -/
def falseActs (occ : ConstantKey → Force → ConstantKey → Content → Prop)
    (pref : ConstantKey → ConstantKey → Content → Content → Prop := fun _ _ _ _ => False) :
    ActModel UnitD :=
  ⟨collapse False, occ, pref⟩

theorem atom_false (p : PredicateKey) (as : Args [] p.sorts) :
    ¬ Holds (collapse False) (.atom p as) :=
  fun h => (Args.apply_constRel (collapse False) .nil False as).1 h

/-- **No force is factive.** For every force, speaker, context and atomic content there is
a model in which the act occurs and its content fails. -/
theorem force_not_factive (f : Force) (s c : ConstantKey) (p : PredicateKey) (as : Args [] p.sorts) :
    ∃ (D : Domain) (M : ActModel D), M.occurs s f c (.prop (.atom p as)) ∧
      ¬ (Content.prop (.atom p as)).holds M :=
  ⟨UnitD, falseActs (fun _ _ _ _ => True), trivial, atom_false p as⟩

/-- **Forces are independent.** For distinct forces `f ≠ g`, an act of force `f` never
entails the act of force `g` with the same speaker, context and content (e.g.
permit ⇏ prescribe, prescribe ⇏ permit, report ⇏ endorse, warn ⇏ predict). -/
theorem force_independent (f g : Force) (hfg : f ≠ g) (s c : ConstantKey) (X : Content) :
    ∃ (D : Domain) (M : ActModel D), M.occurs s f c X ∧ ¬ M.occurs s g c X :=
  ⟨UnitD, falseActs (fun _ f' _ _ => f' = f), rfl, fun h => hfg h.symm⟩

/-- **Report of an attributed act is not endorsement** (nested content). -/
theorem report_not_endorsement (n s c c' : ConstantKey) (X : Content) :
    ∃ (D : Domain) (M : ActModel D),
      M.occurs n .report c (.act s .assert c' X) ∧ ¬ M.occurs n .endorse c X ∧ ¬ M.occurs s .assert c' X :=
  by
    refine ⟨UnitD, falseActs (fun _ f _ b => f = .report ∧ b = .act s .assert c' X), ⟨rfl, rfl⟩, ?_, ?_⟩
    · intro h; exact absurd h.1 (by decide)
    · intro h; exact absurd h.1 (by decide)

/-- **Comparative preference is not prohibition.** -/
theorem preference_not_prohibition (s c : ConstantKey) (A B : Content) :
    ∃ (D : Domain) (M : ActModel D), M.prefers s c A B ∧ ¬ M.occurs s .prohibit c B :=
  ⟨UnitD, falseActs (fun _ _ _ _ => False) (fun _ _ _ _ => True), trivial, id⟩

/-- **No closure under consequence.** An agent's acts with contents `φ` and `φ → ψ` need not
include an act with content `ψ` (for atoms with distinct predicate keys). -/
theorem attitudes_not_closed (f : Force) (s c : ConstantKey) (p q : PredicateKey)
    (as : Args [] p.sorts) (bs : Args [] q.sorts) (hpq : p ≠ q) :
    ∃ (D : Domain) (M : ActModel D),
      M.occurs s f c (.prop (.atom p as)) ∧
      M.occurs s f c (.prop (.imp (.atom p as) (.atom q bs))) ∧
      ¬ M.occurs s f c (.prop (.atom q bs)) := by
  refine ⟨UnitD, falseActs (fun _ _ _ b => b = .prop (.atom p as) ∨
      b = .prop (.imp (.atom p as) (.atom q bs))), Or.inl rfl, Or.inr rfl, ?_⟩
  intro h
  cases h with
  | inl h =>
    injection h with h
    injection h with _ hp _
    exact hpq hp.symm
  | inr h =>
    injection h with h
    cases h

/-! ## Optional ∧-elimination closure is non-explosive -/

/-- `ConjSub χ φ`: `χ` is reachable from `φ` by taking conjuncts. -/
inductive ConjSub : Formula [] → Formula [] → Prop
  | refl (φ : Formula []) : ConjSub φ φ
  | left {χ φ ψ : Formula []} : ConjSub χ φ → ConjSub χ (.and φ ψ)
  | right {χ φ ψ : Formula []} : ConjSub χ ψ → ConjSub χ (.and φ ψ)

theorem ConjSub.and_inv : ∀ {c θ : Formula []}, ConjSub c θ →
    ∀ {φ ψ : Formula []}, c = .and φ ψ → ConjSub φ θ ∧ ConjSub ψ θ
  | _, _, .refl _, _, _, h => by subst h; exact ⟨.left (.refl _), .right (.refl _)⟩
  | _, _, .left h', _, _, e => let ih := ConjSub.and_inv h' e; ⟨.left ih.1, .left ih.2⟩
  | _, _, .right h', _, _, e => let ih := ConjSub.and_inv h' e; ⟨.right ih.1, .right ih.2⟩

/-- Closure under ∧-elimination inside one act (same speaker, force and context). -/
def ConjClosed {D : Domain} (M : ActModel D) : Prop :=
  ∀ s f c (φ ψ : Formula []), M.occurs s f c (.prop (.and φ ψ)) →
    M.occurs s f c (.prop φ) ∧ M.occurs s f c (.prop ψ)

/-- The least ∧-closed act record generated by seed acts `S`. -/
def closureOccurs (S : ConstantKey → Force → ConstantKey → Formula [] → Prop) :
    ConstantKey → Force → ConstantKey → Content → Prop
  | s, f, c, .prop χ => ∃ φ, S s f c φ ∧ ConjSub χ φ
  | _, _, _, .act _ _ _ _ => False

def closureModel (S : ConstantKey → Force → ConstantKey → Formula [] → Prop) : ActModel UnitD :=
  falseActs (closureOccurs S)

theorem closure_conjClosed (S : ConstantKey → Force → ConstantKey → Formula [] → Prop) :
    ConjClosed (closureModel S) := by
  intro s f c φ ψ ⟨θ, hS, hsub⟩
  have h := ConjSub.and_inv hsub rfl
  exact ⟨⟨θ, hS, h.1⟩, ⟨θ, hS, h.2⟩⟩

theorem closure_extends (S : ConstantKey → Force → ConstantKey → Formula [] → Prop)
    {s : ConstantKey} {f : Force} {c : ConstantKey} {φ : Formula []} (h : S s f c φ) :
    (closureModel S).occurs s f c (.prop φ) :=
  ⟨φ, h, .refl φ⟩

theorem conjSub_atom {p q : PredicateKey} {as : Args [] p.sorts} {bs : Args [] q.sorts}
    (h : ConjSub (.atom q bs) (.atom p as)) : q = p := by
  cases h
  rfl

/-- **Deontic non-explosion.** With ∧-elimination closure, a speaker who both prescribes and
prohibits the same atomic content is not thereby represented as prescribing (or prohibiting)
any other atomic content. -/
theorem closure_nonexplosion (s c : ConstantKey) (p q : PredicateKey)
    (as : Args [] p.sorts) (bs : Args [] q.sorts) (hpq : p ≠ q) :
    ∃ (D : Domain) (M : ActModel D), ConjClosed M ∧
      M.occurs s .prescribe c (.prop (.atom p as)) ∧
      M.occurs s .prohibit c (.prop (.atom p as)) ∧
      ¬ M.occurs s .prescribe c (.prop (.atom q bs)) ∧
      ¬ M.occurs s .prohibit c (.prop (.atom q bs)) := by
  let S : ConstantKey → Force → ConstantKey → Formula [] → Prop :=
    fun s' f c' φ => s' = s ∧ c' = c ∧ (f = .prescribe ∨ f = .prohibit) ∧ φ = .atom p as
  refine ⟨UnitD, closureModel S, closure_conjClosed S,
    closure_extends S ⟨rfl, rfl, Or.inl rfl, rfl⟩,
    closure_extends S ⟨rfl, rfl, Or.inr rfl, rfl⟩, ?_, ?_⟩ <;>
  · intro ⟨θ, ⟨_, _, _, hθ⟩, hsub⟩
    subst hθ
    exact hpq (conjSub_atom hsub).symm

/-! ## Content-level argument certificates -/

/-- A certificate: the conclusion holds in every interpretation in which all premises hold.
Premises are hypotheses with provenance kept in sidecar metadata; they are never axioms,
and a certificate never creates an act, an attribution, or an endorsement. -/
structure Certificate where
  premises : List (Formula [])
  conclusion : Formula []
  sound : ∀ (D : Domain) (I : Interpretation D), (∀ p, p ∈ premises → Holds I p) → Holds I conclusion

/-- Using a certificate requires *every* premise: it is conditional, never categorical. -/
theorem Certificate.apply (C : Certificate) {D : Domain} (I : Interpretation D)
    (h : ∀ p, p ∈ C.premises → Holds I p) : Holds I C.conclusion :=
  C.sound D I h

end CBA.Kernel
