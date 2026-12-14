import CBAKernel.Raw

/-!
# WP1 — erasure back to the serialized AST, and exact syntactic faithfulness

`Formula.erase` prints a typed formula back to the CBA-1.0 serialized AST (`RFormula`),
using the binder-name annotations and a positional list of names for free variables.

`elaborate_erase`: for every accepted serialized formula, erasing its elaboration gives
back the input exactly — predicate ids, constant ids, argument order, binder names and
binder sorts are all preserved, so elaboration is injective on accepted inputs and a
typed formula can always be re-serialized (append-only emission from Lean).
-/

namespace CBA.Kernel
open CBA.Framework

def Var.name : {Γ : Ctx} → {s : SortTag} → Var Γ s → List String → String
  | _, _, .zero, n :: _ => n
  | _, _, .succ v, _ :: ns => Var.name v ns
  | _, _, _, [] => "_"

def Term.erase {Γ : Ctx} (ns : List String) : {s : SortTag} → Term Γ s → RTerm
  | _, .var v => .var (v.name ns)
  | _, .const k => .const k.ident

def Args.erase {Γ : Ctx} (ns : List String) : {ss : List SortTag} → Args Γ ss → List RTerm
  | _, .nil => []
  | _, .cons t ts => t.erase ns :: Args.erase ns ts

def Formula.erase : {Γ : Ctx} → List String → Formula Γ → RFormula
  | _, ns, .atom p as => .atom p.ident (as.erase ns)
  | _, ns, .eq a b => .eq (a.erase ns) (b.erase ns)
  | _, ns, .not φ => .not (Formula.erase ns φ)
  | _, ns, .and φ ψ => .and (Formula.erase ns φ) (Formula.erase ns ψ)
  | _, ns, .or φ ψ => .or (Formula.erase ns φ) (Formula.erase ns ψ)
  | _, ns, .imp φ ψ => .imp (Formula.erase ns φ) (Formula.erase ns ψ)
  | _, ns, .iff φ ψ => .iff (Formula.erase ns φ) (Formula.erase ns ψ)
  | _, ns, .all x s φ => .all x s (Formula.erase (x :: ns) φ)
  | _, ns, .ex x s φ => .ex x s (Formula.erase (x :: ns) φ)

def NCtx.names (Γn : NCtx) : List String := Γn.map Prod.fst

section
variable (Sg : Sig)

theorem lookup_name : ∀ (Γn : NCtx) (x : String) (p : Σ s : SortTag, Var (NCtx.sorts Γn) s),
    NCtx.lookup Γn x = some p → p.2.name (NCtx.names Γn) = x
  | [], _, _, h => by cases h
  | (y, t) :: Γn, x, p, h => by
    simp only [NCtx.lookup] at h
    by_cases hy : y = x
    · simp only [hy, ↓reduceIte, Option.some.injEq] at h
      subst h; subst hy; rfl
    · simp only [hy, ↓reduceIte] at h
      cases hl : NCtx.lookup Γn x with
      | none => rw [hl] at h; cases h
      | some q =>
        rw [hl] at h
        have hq : (⟨q.1, .succ q.2⟩ : Σ s : SortTag, Var (t :: NCtx.sorts Γn) s) = p :=
          Option.some.inj h
        subst hq
        exact lookup_name Γn x q hl

theorem elabTerm_erase (Γn : NCtx) (s : SortTag) (t : RTerm) (t' : Term (NCtx.sorts Γn) s)
    (h : elabTerm Sg Γn s t = some t') : t'.erase (NCtx.names Γn) = t := by
  cases t with
  | var x =>
    simp only [elabTerm] at h
    cases hl : NCtx.lookup Γn x with
    | none => rw [hl] at h; cases h
    | some p =>
      rw [hl] at h
      obtain ⟨s', v⟩ := p
      simp only [Term.cast?] at h
      by_cases hs : s' = s
      · subst hs
        simp at h
        subst h
        simp only [Term.erase]
        rw [lookup_name Γn x ⟨s', v⟩ hl]
      · simp [hs] at h
  | const k =>
    simp only [elabTerm] at h
    cases hc : assoc? Sg.consts k with
    | none => rw [hc] at h; cases h
    | some s' =>
      rw [hc] at h
      simp only [Term.cast?] at h
      by_cases hs : s' = s
      · subst hs
        simp at h
        subst h
        rfl
      · simp [hs] at h

theorem elabArgs_erase (Γn : NCtx) :
    ∀ (ss : List SortTag) (ts : List RTerm) (as : Args (NCtx.sorts Γn) ss),
      elabArgs Sg Γn ss ts = some as → as.erase (NCtx.names Γn) = ts
  | [], [], as, h => by
    simp only [elabArgs, Option.some.injEq] at h
    subst h; rfl
  | [], _ :: _, _, h => by simp [elabArgs] at h
  | _ :: _, [], _, h => by simp [elabArgs] at h
  | s :: ss, t :: ts, as, h => by
    simp only [elabArgs] at h
    cases ht : elabTerm Sg Γn s t with
    | none => rw [ht] at h; cases h
    | some t' =>
      cases hts : elabArgs Sg Γn ss ts with
      | none => rw [ht, hts] at h; cases h
      | some ts' =>
        rw [ht, hts] at h
        simp only [Option.some.injEq] at h
        subst h
        simp only [Args.erase, elabTerm_erase Sg Γn s t t' ht, elabArgs_erase Γn ss ts ts' hts]

/-- **Syntactic faithfulness.** Elaboration of an accepted serialized formula can be
undone exactly: identifiers, argument order, binder names and sorts are preserved. -/
theorem elaborate_erase :
    ∀ (φ : RFormula) (Γn : NCtx) (ψ : Formula (NCtx.sorts Γn)),
      elaborate Sg Γn φ = some ψ → ψ.erase (NCtx.names Γn) = φ
  | .atom p args, Γn, ψ, h => by
    simp only [elaborate] at h
    cases hp : assoc? Sg.preds p with
    | none => simp [hp] at h
    | some ss =>
      simp only [hp] at h
      cases ha : elabArgs Sg Γn ss args with
      | none => simp [ha] at h
      | some as =>
        simp only [ha, Option.map_some, Option.some.injEq] at h
        subst h
        simp only [Formula.erase, elabArgs_erase Sg Γn ss args as ha]
  | .eq a b, Γn, ψ, h => by
    simp only [elaborate] at h
    cases hs : inferSort Sg Γn a with
    | none => simp [hs] at h
    | some s =>
      simp only [hs] at h
      cases ha : elabTerm Sg Γn s a with
      | none => simp [ha] at h
      | some a' =>
        cases hb : elabTerm Sg Γn s b with
        | none => simp [ha, hb] at h
        | some b' =>
          simp only [ha, hb, Option.some.injEq] at h
          subst h
          simp only [Formula.erase, elabTerm_erase Sg Γn s a a' ha, elabTerm_erase Sg Γn s b b' hb]
  | .not φ, Γn, ψ, h => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ with
    | none => simp [h1] at h
    | some φ' =>
      simp only [h1, Option.map_some, Option.some.injEq] at h
      subst h
      simp only [Formula.erase, elaborate_erase φ Γn φ' h1]
  | .and φ₁ φ₂, Γn, ψ, h => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ₁ with
    | none => simp [h1] at h
    | some ψ₁ =>
      cases h2 : elaborate Sg Γn φ₂ with
      | none => simp [h1, h2] at h
      | some ψ₂ =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        simp only [Formula.erase, elaborate_erase φ₁ Γn ψ₁ h1, elaborate_erase φ₂ Γn ψ₂ h2]
  | .or φ₁ φ₂, Γn, ψ, h => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ₁ with
    | none => simp [h1] at h
    | some ψ₁ =>
      cases h2 : elaborate Sg Γn φ₂ with
      | none => simp [h1, h2] at h
      | some ψ₂ =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        simp only [Formula.erase, elaborate_erase φ₁ Γn ψ₁ h1, elaborate_erase φ₂ Γn ψ₂ h2]
  | .imp φ₁ φ₂, Γn, ψ, h => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ₁ with
    | none => simp [h1] at h
    | some ψ₁ =>
      cases h2 : elaborate Sg Γn φ₂ with
      | none => simp [h1, h2] at h
      | some ψ₂ =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        simp only [Formula.erase, elaborate_erase φ₁ Γn ψ₁ h1, elaborate_erase φ₂ Γn ψ₂ h2]
  | .iff φ₁ φ₂, Γn, ψ, h => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ₁ with
    | none => simp [h1] at h
    | some ψ₁ =>
      cases h2 : elaborate Sg Γn φ₂ with
      | none => simp [h1, h2] at h
      | some ψ₂ =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        simp only [Formula.erase, elaborate_erase φ₁ Γn ψ₁ h1, elaborate_erase φ₂ Γn ψ₂ h2]
  | .all x s φ, Γn, ψ, h => by
    simp only [elaborate] at h
    by_cases hb : Γn.binds x = true
    · simp [hb] at h
    · simp only [hb, Bool.false_eq_true, ↓reduceIte] at h
      cases h1 : elaborate Sg ((x, s) :: Γn) φ with
      | none => rw [h1] at h; cases h
      | some φ' =>
        rw [h1] at h
        have h' : Formula.all x s φ' = ψ := Option.some.inj h
        subst h'
        have ih := elaborate_erase φ ((x, s) :: Γn) φ' h1
        simp only [Formula.erase]
        exact congrArg (RFormula.all x s) ih
  | .ex x s φ, Γn, ψ, h => by
    simp only [elaborate] at h
    by_cases hb : Γn.binds x = true
    · simp [hb] at h
    · simp only [hb, Bool.false_eq_true, ↓reduceIte] at h
      cases h1 : elaborate Sg ((x, s) :: Γn) φ with
      | none => rw [h1] at h; cases h
      | some φ' =>
        rw [h1] at h
        have h' : Formula.ex x s φ' = ψ := Option.some.inj h
        subst h'
        have ih := elaborate_erase φ ((x, s) :: Γn) φ' h1
        simp only [Formula.erase]
        exact congrArg (RFormula.ex x s) ih

/-- Elaboration is injective on accepted inputs (no two serialized formulas collapse). -/
theorem elaborate_injective (Γn : NCtx) (φ₁ φ₂ : RFormula) (ψ : Formula (NCtx.sorts Γn))
    (h₁ : elaborate Sg Γn φ₁ = some ψ) (h₂ : elaborate Sg Γn φ₂ = some ψ) : φ₁ = φ₂ :=
  (elaborate_erase Sg φ₁ Γn ψ h₁).symm.trans (elaborate_erase Sg φ₂ Γn ψ h₂)

end

end CBA.Kernel
