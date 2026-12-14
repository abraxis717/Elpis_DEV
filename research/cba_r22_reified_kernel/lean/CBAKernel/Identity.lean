import CBAKernel.Models

/-!
# WP3 — identity, coreference transport and vocabulary adapters (research prototype)

Constant keys are *mentions*; `I.entity` assigns referents. The framework makes no global
unique-name assumption, so neither identity nor distinctness of referents follows from
distinct keys (`collapse_satisfies` and the countermodel below). Coreference and predicate
aliasing are therefore *premises* carried by append-only sidecar records, never key renames:

* `Formula.substConst` / `transport_const`: an accepted coreference premise
  `I.entity ⟨a,s⟩ = I.entity ⟨b,s⟩` licenses rewriting mentions of `a` to `b`;
* `improper_transfer`: without that premise the transfer is invalid (countermodel);
* `Formula.substPred` / `transport_pred`: an accepted alias premise between two predicate
  keys of the same signature licenses rewriting atoms; `same_signature_not_alias` shows a
  shared signature alone licenses nothing;
* `Entails` / `DefEquiv`: entailment and definitional equivalence *relative to explicit
  premises*; thematic similarity has no logical semantics at all.
-/

namespace CBA.Kernel
open CBA.Framework

section Subst
variable (a b : String) (s : SortTag)

/-- Replace mentions of the constant key `⟨a, s⟩` by `⟨b, s⟩`. -/
def Term.substConst {Γ : Ctx} : {t : SortTag} → Term Γ t → Term Γ t
  | _, .var v => .var v
  | _, .const k =>
    if hk : k = ⟨a, s⟩ then hk ▸ (Term.const ⟨b, s⟩ : Term Γ (ConstantKey.sort ⟨a, s⟩))
    else .const k

def Args.substConst {Γ : Ctx} : {ss : List SortTag} → Args Γ ss → Args Γ ss
  | _, .nil => .nil
  | _, .cons t ts => .cons (t.substConst a b s) (Args.substConst ts)

def Formula.substConst : {Γ : Ctx} → Formula Γ → Formula Γ
  | _, .atom p as => .atom p (as.substConst a b s)
  | _, .eq t u => .eq (t.substConst a b s) (u.substConst a b s)
  | _, .not φ => .not (Formula.substConst φ)
  | _, .and φ ψ => .and (Formula.substConst φ) (Formula.substConst ψ)
  | _, .or φ ψ => .or (Formula.substConst φ) (Formula.substConst ψ)
  | _, .imp φ ψ => .imp (Formula.substConst φ) (Formula.substConst ψ)
  | _, .iff φ ψ => .iff (Formula.substConst φ) (Formula.substConst ψ)
  | _, .all x t φ => .all x t (Formula.substConst φ)
  | _, .ex x t φ => .ex x t (Formula.substConst φ)

variable {D : Domain} (I : Interpretation D)

theorem Term.substConst_hit {Γ : Ctx} :
    (Term.const ⟨a, s⟩ : Term Γ (ConstantKey.sort ⟨a, s⟩)).substConst a b s = Term.const ⟨b, s⟩ := by
  simp [Term.substConst]

theorem Term.eval_substConst (hab : I.entity ⟨a, s⟩ = I.entity ⟨b, s⟩) {Γ : Ctx} (ρ : Env D Γ) :
    ∀ {t : SortTag} (τ : Term Γ t), (τ.substConst a b s).eval I ρ = τ.eval I ρ
  | _, .var _ => rfl
  | _, .const k => by
    simp only [Term.substConst]
    by_cases hk : k = ⟨a, s⟩
    · subst hk
      rw [dite_eq_left rfl]
      exact hab.symm
    · rw [dite_eq_right hk]

theorem Args.apply_substConst (hab : I.entity ⟨a, s⟩ = I.entity ⟨b, s⟩) {Γ : Ctx} (ρ : Env D Γ) :
    ∀ {ss : List SortTag} (as : Args Γ ss) (r : Rel D ss),
      (as.substConst a b s).apply I ρ r ↔ as.apply I ρ r
  | [], .nil, _ => Iff.rfl
  | _ :: _, .cons t ts, r => by
    simp only [Args.substConst, Args.apply, Term.eval_substConst a b s I hab ρ t]
    exact Args.apply_substConst hab ρ ts _

/-- **Typed transport.** Under an accepted coreference premise, rewriting mentions preserves
meaning for every formula of the fragment (binders and equality included). -/
theorem transport_const (hab : I.entity ⟨a, s⟩ = I.entity ⟨b, s⟩) : ∀ {Γ : Ctx} (φ : Formula Γ) (ρ : Env D Γ),
    denote I (φ.substConst a b s) ρ ↔ denote I φ ρ
  | _, .atom p as, ρ => Args.apply_substConst a b s I hab ρ as (I.relation p)
  | _, .eq t u, ρ => by
    simp only [Formula.substConst, denote, Term.eval_substConst a b s I hab ρ]
  | _, .not φ, ρ => not_congr (transport_const hab φ ρ)
  | _, .and φ ψ, ρ => and_congr (transport_const hab φ ρ) (transport_const hab ψ ρ)
  | _, .or φ ψ, ρ => or_congr (transport_const hab φ ρ) (transport_const hab ψ ρ)
  | _, .imp φ ψ, ρ => imp_congr (transport_const hab φ ρ) (transport_const hab ψ ρ)
  | _, .iff φ ψ, ρ => iff_congr (transport_const hab φ ρ) (transport_const hab ψ ρ)
  | _, .all _ _ φ, ρ => forall_congr' (fun x => transport_const hab φ (.cons x ρ))
  | _, .ex _ _ φ, ρ => exists_congr (fun x => transport_const hab φ (.cons x ρ))

end Subst

/-- Two-point carrier: distinguishes one marked mention from all others. -/
def BoolD : Domain := fun _ => Bool

/-- Relation true exactly when its first argument is `true`. -/
def firstTrue : (ss : List SortTag) → Rel BoolD ss
  | [] => False
  | _ :: ss => fun x => constRel BoolD (x = true) ss

/-- Interpretation marking exactly the mention `m` (all other mentions denote `false`). -/
def markI (m : ConstantKey) : Interpretation BoolD :=
  ⟨fun k => firstTrue k.sorts, fun k => decide (k = m)⟩

/-- **Improper scope transfer.** Without a coreference premise, a claim about one mention
does not transfer to another mention of the same sort (e.g. `canon.PHM.Paul` vs
`CBA.Galatians01.Paul`). -/
theorem improper_transfer (a b p : String) (s : SortTag) (hab : a ≠ b) :
    ∃ (D : Domain) (I : Interpretation D),
      let φ : Formula [] := .atom ⟨p, [s]⟩ (.cons (.const ⟨a, s⟩) .nil)
      Holds I φ ∧ ¬ Holds I (φ.substConst a b s) := by
  have hne : (⟨b, s⟩ : ConstantKey) ≠ ⟨a, s⟩ := fun h => by injection h with h; exact hab h.symm
  refine ⟨BoolD, markI ⟨a, s⟩, ?_, ?_⟩
  · show decide ((⟨a, s⟩ : ConstantKey) = ⟨a, s⟩) = true
    exact decide_eq_true rfl
  · simp only [Formula.substConst, Args.substConst, Term.substConst_hit]
    show ¬ (decide ((⟨b, s⟩ : ConstantKey) = ⟨a, s⟩) = true)
    intro h
    exact hne (of_decide_eq_true h)

/-- **No unique-name assumption, either way.** Two distinct mentions may co-refer (collapse
model) or not (marking model); the fragment decides neither without explicit premises. -/
theorem mentions_undetermined (a b : String) (s : SortTag) (hab : a ≠ b) :
    (∃ (D : Domain) (I : Interpretation D), I.entity ⟨a, s⟩ = I.entity ⟨b, s⟩) ∧
    (∃ (D : Domain) (I : Interpretation D), I.entity ⟨a, s⟩ ≠ I.entity ⟨b, s⟩) := by
  refine ⟨⟨UnitD, collapse True, rfl⟩, ⟨BoolD, markI ⟨a, s⟩, ?_⟩⟩
  show decide ((⟨a, s⟩ : ConstantKey) = ⟨a, s⟩) ≠ decide ((⟨b, s⟩ : ConstantKey) = ⟨a, s⟩)
  have hne : (⟨b, s⟩ : ConstantKey) ≠ ⟨a, s⟩ := fun h => by injection h with h; exact hab h.symm
  simp [hne]

/-! ## Predicate aliasing between same-signature keys -/

section Alias
variable (p q : String) (ss : List SortTag)

/-- Replace atoms over the key `⟨p, ss⟩` by atoms over `⟨q, ss⟩` (same signature). -/
def Formula.substPred : {Γ : Ctx} → Formula Γ → Formula Γ
  | _, .atom k as =>
    if hk : k = ⟨p, ss⟩ then
      .atom ⟨q, ss⟩ (hk ▸ as : Args _ (PredicateKey.sorts ⟨p, ss⟩))
    else .atom k as
  | _, .eq t u => .eq t u
  | _, .not φ => .not (Formula.substPred φ)
  | _, .and φ ψ => .and (Formula.substPred φ) (Formula.substPred ψ)
  | _, .or φ ψ => .or (Formula.substPred φ) (Formula.substPred ψ)
  | _, .imp φ ψ => .imp (Formula.substPred φ) (Formula.substPred ψ)
  | _, .iff φ ψ => .iff (Formula.substPred φ) (Formula.substPred ψ)
  | _, .all x t φ => .all x t (Formula.substPred φ)
  | _, .ex x t φ => .ex x t (Formula.substPred φ)

variable {D : Domain} (I : Interpretation D)

/-- **Alias transport.** Under an accepted alias premise, renaming preserves meaning. -/
theorem transport_pred (hpq : I.relation ⟨p, ss⟩ = I.relation ⟨q, ss⟩) :
    ∀ {Γ : Ctx} (φ : Formula Γ) (ρ : Env D Γ),
    denote I (φ.substPred p q ss) ρ ↔ denote I φ ρ
  | _, .atom k as, ρ => by
    simp only [Formula.substPred]
    by_cases hk : k = ⟨p, ss⟩
    · subst hk
      rw [dite_eq_left rfl]
      simp only [denote]
      rw [← hpq]
    · rw [dite_eq_right hk]
  | _, .eq _ _, _ => Iff.rfl
  | _, .not φ, ρ => not_congr (transport_pred hpq φ ρ)
  | _, .and φ ψ, ρ => and_congr (transport_pred hpq φ ρ) (transport_pred hpq ψ ρ)
  | _, .or φ ψ, ρ => or_congr (transport_pred hpq φ ρ) (transport_pred hpq ψ ρ)
  | _, .imp φ ψ, ρ => imp_congr (transport_pred hpq φ ρ) (transport_pred hpq ψ ρ)
  | _, .iff φ ψ, ρ => iff_congr (transport_pred hpq φ ρ) (transport_pred hpq ψ ρ)
  | _, .all _ _ φ, ρ => forall_congr' (fun x => transport_pred hpq φ (.cons x ρ))
  | _, .ex _ _ φ, ρ => exists_congr (fun x => transport_pred hpq φ (.cons x ρ))

end Alias

/-- Relation that is true exactly for the predicate key `m` (all arguments ignored). -/
def onlyKeyI (m : PredicateKey) : Interpretation UnitD :=
  ⟨fun k => constRel UnitD (k = m) k.sorts, fun _ => ()⟩

/-- **A shared signature licenses nothing.** Two distinct predicate keys with identical
sorts (e.g. `CBA.James01.prescribedAction` and `CBA.Philippians01.prescribedAction`) need
not be coextensive, so consolidation must be an explicit, reviewed alias premise. -/
theorem same_signature_not_alias (p q : String) (ss : List SortTag) (hpq : p ≠ q)
    (as : Args [] ss) :
    ∃ (D : Domain) (I : Interpretation D),
      Holds I (.atom ⟨p, ss⟩ as) ∧ ¬ Holds I ((Formula.atom ⟨p, ss⟩ as).substPred p q ss) := by
  refine ⟨UnitD, onlyKeyI ⟨p, ss⟩, ?_, ?_⟩
  · exact (Args.apply_constRel (onlyKeyI ⟨p, ss⟩) .nil _ as).2 rfl
  · simp only [Formula.substPred]
    rw [dite_eq_left trivial]
    intro h
    have h' := (Args.apply_constRel (onlyKeyI ⟨p, ss⟩) .nil _ _).1 h
    injection h' with h''
    exact hpq h''.symm

/-! ## Entailment and definitional equivalence relative to explicit premises -/

/-- `Entails Δ φ ψ`: in every interpretation satisfying the explicit premises `Δ`. -/
def Entails (Δ : ∀ {D : Domain}, Interpretation D → Prop) (φ ψ : Formula []) : Prop :=
  ∀ (D : Domain) (I : Interpretation D), Δ I → Holds I φ → Holds I ψ

def DefEquiv (Δ : ∀ {D : Domain}, Interpretation D → Prop) (φ ψ : Formula []) : Prop :=
  Entails Δ φ ψ ∧ Entails Δ ψ φ

end CBA.Kernel
