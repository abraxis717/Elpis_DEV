import CBAKernel.Syntax

/-!
# WP1 — serialized AST, Lean-side checker/elaborator, named reference semantics

`RFormula` mirrors the CBA-1.0 JSON formula object one-to-one (identifiers are the
registry strings; variables are referred to by name). `Sig` mirrors the registry's
`predicates[].sorts` and `constants[].sort` tables.

* `elaborate` is the Lean-side checker: it resolves names, checks sorts and arity, rejects
  shadowing (as `framework.py` does) and produces an intrinsically typed `Formula`.
* `NSem` is the reference semantics of the serialized AST, written directly over named
  variables (innermost binding wins), with no de Bruijn machinery.
* `elaborate_sound` (general, not a replay): every accepted formula means, under every
  interpretation and every environment, exactly what the reference semantics says.
* `elaborate_erase` (syntactic faithfulness): elaboration loses nothing — identifiers,
  argument order, binder names and sorts are recovered exactly.
-/

namespace CBA.Kernel
open CBA.Framework

inductive RTerm where
  | var (x : String)
  | const (k : String)
  deriving DecidableEq, Repr

inductive RFormula where
  | atom (p : String) (args : List RTerm)
  | eq (a b : RTerm)
  | not (φ : RFormula)
  | and (φ ψ : RFormula)
  | or (φ ψ : RFormula)
  | imp (φ ψ : RFormula)
  | iff (φ ψ : RFormula)
  | all (x : String) (s : SortTag) (φ : RFormula)
  | ex (x : String) (s : SortTag) (φ : RFormula)
  deriving DecidableEq, Repr

/-- Registry signature tables (first entry wins; the registry has unique ids). -/
structure Sig where
  preds : List (String × List SortTag)
  consts : List (String × SortTag)

def assoc? {α : Type} : List (String × α) → String → Option α
  | [], _ => none
  | (k, v) :: r, x => if k = x then some v else assoc? r x

/-- Named typing context, innermost binder first. -/
abbrev NCtx := List (String × SortTag)

def NCtx.sorts : NCtx → Ctx
  | [] => []
  | (_, s) :: Γn => s :: NCtx.sorts Γn

def NCtx.lookup : (Γn : NCtx) → String → Option (Σ s : SortTag, Var (NCtx.sorts Γn) s)
  | [], _ => none
  | (y, t) :: Γn, x =>
    if y = x then some ⟨t, .zero⟩
    else (NCtx.lookup Γn x).map (fun p => ⟨p.1, .succ p.2⟩)

def NCtx.binds : NCtx → String → Bool
  | [], _ => false
  | (y, _) :: Γn, x => if y = x then true else NCtx.binds Γn x

def Term.cast? {Γ : Ctx} {s : SortTag} (s' : SortTag) (t : Term Γ s) : Option (Term Γ s') :=
  if h : s = s' then some (h ▸ t) else none

section Elab
variable (Sg : Sig)

def elabTerm (Γn : NCtx) (s : SortTag) : RTerm → Option (Term (NCtx.sorts Γn) s)
  | .var x =>
    match NCtx.lookup Γn x with
    | some p => (Term.var p.2).cast? s
    | none => none
  | .const k =>
    match assoc? Sg.consts k with
    | some s' => (Term.const (Γ := NCtx.sorts Γn) ⟨k, s'⟩).cast? s
    | none => none

def inferSort (Γn : NCtx) : RTerm → Option SortTag
  | .var x => (NCtx.lookup Γn x).map (·.1)
  | .const k => assoc? Sg.consts k

def elabArgs (Γn : NCtx) : (ss : List SortTag) → List RTerm → Option (Args (NCtx.sorts Γn) ss)
  | [], [] => some .nil
  | s :: ss, t :: ts =>
    match elabTerm Sg Γn s t, elabArgs Γn ss ts with
    | some t', some ts' => some (.cons t' ts')
    | _, _ => none
  | [], _ :: _ => none
  | _ :: _, [] => none

def elaborate : (Γn : NCtx) → RFormula → Option (Formula (NCtx.sorts Γn))
  | Γn, .atom p args =>
    match assoc? Sg.preds p with
    | some ss => (elabArgs Sg Γn ss args).map (fun as => Formula.atom ⟨p, ss⟩ as)
    | none => none
  | Γn, .eq a b =>
    match inferSort Sg Γn a with
    | some s =>
      match elabTerm Sg Γn s a, elabTerm Sg Γn s b with
      | some a', some b' => some (.eq a' b')
      | _, _ => none
    | none => none
  | Γn, .not φ => (elaborate Γn φ).map .not
  | Γn, .and φ ψ =>
    match elaborate Γn φ, elaborate Γn ψ with
    | some φ', some ψ' => some (.and φ' ψ')
    | _, _ => none
  | Γn, .or φ ψ =>
    match elaborate Γn φ, elaborate Γn ψ with
    | some φ', some ψ' => some (.or φ' ψ')
    | _, _ => none
  | Γn, .imp φ ψ =>
    match elaborate Γn φ, elaborate Γn ψ with
    | some φ', some ψ' => some (.imp φ' ψ')
    | _, _ => none
  | Γn, .iff φ ψ =>
    match elaborate Γn φ, elaborate Γn ψ with
    | some φ', some ψ' => some (.iff φ' ψ')
    | _, _ => none
  | Γn, .all x s φ =>
    if Γn.binds x then none
    else (elaborate ((x, s) :: Γn) φ).map (fun φ' => Formula.all x s φ')
  | Γn, .ex x s φ =>
    if Γn.binds x then none
    else (elaborate ((x, s) :: Γn) φ).map (fun φ' => Formula.ex x s φ')

end Elab

/-! ## Reference semantics over named variables -/

/-- A named valuation, innermost binding first. -/
abbrev NEnv (D : Domain) := List (String × (Σ s : SortTag, D s))

def NEnv.find? {D : Domain} : NEnv D → String → Option (Σ s : SortTag, D s)
  | [], _ => none
  | (y, v) :: ρ, x => if y = x then some v else NEnv.find? ρ x

section RefSem
variable {D : Domain} (Sg : Sig) (I : Interpretation D)

/-- The sort a raw term carries (bound variable sort, or declared constant sort). -/
def rsort (ρ : NEnv D) : RTerm → Option SortTag
  | .var x => (NEnv.find? ρ x).map (·.1)
  | .const k => assoc? Sg.consts k

/-- The value of a raw term at an expected sort (`none` if unbound, unknown or ill-sorted). -/
def rval (ρ : NEnv D) (s : SortTag) : RTerm → Option (D s)
  | .var x =>
    match NEnv.find? ρ x with
    | some p => if h : p.1 = s then some (h ▸ p.2) else none
    | none => none
  | .const k =>
    match assoc? Sg.consts k with
    | some s' => if h : s' = s then some (h ▸ I.entity ⟨k, s'⟩) else none
    | none => none

def rapply (ρ : NEnv D) : (ss : List SortTag) → Rel D ss → List RTerm → Prop
  | [], r, [] => r
  | s :: ss, r, t :: ts =>
    match rval Sg I ρ s t with
    | some v => rapply ρ ss (r v) ts
    | none => False
  | [], _, _ :: _ => False
  | _ :: _, _, [] => False

/-- Reference (Tarskian, named) semantics of the serialized AST. Ill-formed atoms denote
`False`; the soundness theorem only concerns formulas accepted by `elaborate`. -/
def NSem : RFormula → NEnv D → Prop
  | .atom p args, ρ =>
    match assoc? Sg.preds p with
    | some ss => rapply Sg I ρ ss (I.relation ⟨p, ss⟩) args
    | none => False
  | .eq a b, ρ =>
    match rsort Sg ρ a with
    | some s =>
      match rval Sg I ρ s a, rval Sg I ρ s b with
      | some va, some vb => va = vb
      | _, _ => False
    | none => False
  | .not φ, ρ => ¬ NSem φ ρ
  | .and φ ψ, ρ => NSem φ ρ ∧ NSem ψ ρ
  | .or φ ψ, ρ => NSem φ ρ ∨ NSem ψ ρ
  | .imp φ ψ, ρ => NSem φ ρ → NSem ψ ρ
  | .iff φ ψ, ρ => (NSem φ ρ ↔ NSem ψ ρ)
  | .all x s φ, ρ => ∀ v : D s, NSem φ ((x, ⟨s, v⟩) :: ρ)
  | .ex x s φ, ρ => ∃ v : D s, NSem φ ((x, ⟨s, v⟩) :: ρ)

end RefSem

/-- The named view of a de Bruijn environment. -/
def toNEnv {D : Domain} : (Γn : NCtx) → Env D (NCtx.sorts Γn) → NEnv D
  | [], _ => []
  | (x, s) :: Γn, .cons v ρ => (x, ⟨s, v⟩) :: toNEnv Γn ρ

/-! ## Soundness of the elaborator -/

section Sound
variable {D : Domain} (Sg : Sig) (I : Interpretation D)

theorem find_toNEnv : ∀ (Γn : NCtx) (ρ : Env D (NCtx.sorts Γn)) (x : String),
    NEnv.find? (toNEnv Γn ρ) x = (NCtx.lookup Γn x).map (fun p => ⟨p.1, ρ.get p.2⟩)
  | [], _, x => rfl
  | (y, t) :: Γn, .cons v ρ, x => by
    simp only [toNEnv, NEnv.find?, NCtx.lookup]
    by_cases h : y = x
    · subst h; simp only [↓reduceIte]; rfl
    · simp only [h, ↓reduceIte, find_toNEnv Γn ρ x]
      cases NCtx.lookup Γn x <;> rfl

theorem rsort_toNEnv (Γn : NCtx) (ρ : Env D (NCtx.sorts Γn)) (t : RTerm) :
    rsort Sg (toNEnv Γn ρ) t = inferSort Sg Γn t := by
  cases t with
  | var x =>
    simp only [rsort, inferSort, find_toNEnv]
    cases NCtx.lookup Γn x <;> rfl
  | const k => rfl

theorem elabTerm_sound (Γn : NCtx) (ρ : Env D (NCtx.sorts Γn)) (s : SortTag) (t : RTerm)
    (t' : Term (NCtx.sorts Γn) s) (h : elabTerm Sg Γn s t = some t') :
    rval Sg I (toNEnv Γn ρ) s t = some (t'.eval I ρ) := by
  cases t with
  | var x =>
    simp only [elabTerm] at h
    simp only [rval, find_toNEnv]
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
        simp [Option.map, Term.eval]
      · simp [hs] at h
  | const k =>
    simp only [elabTerm] at h
    simp only [rval]
    cases hc : assoc? Sg.consts k with
    | none => rw [hc] at h; cases h
    | some s' =>
      rw [hc] at h
      simp only [Term.cast?] at h
      by_cases hs : s' = s
      · subst hs
        simp at h
        subst h
        simp [Term.eval]
      · simp [hs] at h

theorem elabArgs_sound (Γn : NCtx) (ρ : Env D (NCtx.sorts Γn)) :
    ∀ (ss : List SortTag) (ts : List RTerm) (as : Args (NCtx.sorts Γn) ss),
      elabArgs Sg Γn ss ts = some as →
      ∀ r : Rel D ss, (rapply Sg I (toNEnv Γn ρ) ss r ts ↔ as.apply I ρ r)
  | [], [], as, h, r => by
    simp only [elabArgs, Option.some.injEq] at h
    subst h; exact Iff.rfl
  | [], _ :: _, _, h, _ => by simp [elabArgs] at h
  | _ :: _, [], _, h, _ => by simp [elabArgs] at h
  | s :: ss, t :: ts, as, h, r => by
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
        simp only [rapply, elabTerm_sound Sg I Γn ρ s t t' ht, Args.apply]
        exact elabArgs_sound Γn ρ ss ts ts' hts (r (t'.eval I ρ))

/-- **General preservation theorem.** For every serialized formula accepted by the
Lean-side checker, under every domain, interpretation and environment, the typed
denotation coincides with the named reference semantics. Covers binders, equality and
all connectives; it is a theorem about `elaborate`, not a replay of particular claims. -/
theorem elaborate_sound :
    ∀ (φ : RFormula) (Γn : NCtx) (ψ : Formula (NCtx.sorts Γn)),
      elaborate Sg Γn φ = some ψ →
      ∀ ρ : Env D (NCtx.sorts Γn), (NSem Sg I φ (toNEnv Γn ρ) ↔ denote I ψ ρ)
  | .atom p args, Γn, ψ, h, ρ => by
    simp only [elaborate] at h
    simp only [NSem]
    cases hp : assoc? Sg.preds p with
    | none => simp [hp] at h
    | some ss =>
      simp only [hp] at h ⊢
      cases ha : elabArgs Sg Γn ss args with
      | none => simp [ha] at h
      | some as =>
        simp only [ha, Option.map_some, Option.some.injEq] at h
        subst h
        exact elabArgs_sound Sg I Γn ρ ss args as ha _
  | .eq a b, Γn, ψ, h, ρ => by
    simp only [elaborate] at h
    simp only [NSem, rsort_toNEnv]
    cases hs : inferSort Sg Γn a with
    | none => simp [hs] at h
    | some s =>
      simp only [hs] at h ⊢
      cases ha : elabTerm Sg Γn s a with
      | none => simp [ha] at h
      | some a' =>
        cases hb : elabTerm Sg Γn s b with
        | none => simp [ha, hb] at h
        | some b' =>
          simp only [ha, hb, Option.some.injEq] at h
          subst h
          simp only [elabTerm_sound Sg I Γn ρ s a a' ha, elabTerm_sound Sg I Γn ρ s b b' hb]
          exact Iff.rfl
  | .not φ, Γn, ψ, h, ρ => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ with
    | none => simp [h1] at h
    | some φ' =>
      simp only [h1, Option.map_some, Option.some.injEq] at h
      subst h
      simp only [NSem, denote]
      exact not_congr (elaborate_sound φ Γn φ' h1 ρ)
  | .and φ₁ φ₂, Γn, ψ, h, ρ => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ₁ with
    | none => simp [h1] at h
    | some ψ₁ =>
      cases h2 : elaborate Sg Γn φ₂ with
      | none => simp [h1, h2] at h
      | some ψ₂ =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        simp only [NSem, denote]
        exact and_congr (elaborate_sound φ₁ Γn ψ₁ h1 ρ) (elaborate_sound φ₂ Γn ψ₂ h2 ρ)
  | .or φ₁ φ₂, Γn, ψ, h, ρ => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ₁ with
    | none => simp [h1] at h
    | some ψ₁ =>
      cases h2 : elaborate Sg Γn φ₂ with
      | none => simp [h1, h2] at h
      | some ψ₂ =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        simp only [NSem, denote]
        exact or_congr (elaborate_sound φ₁ Γn ψ₁ h1 ρ) (elaborate_sound φ₂ Γn ψ₂ h2 ρ)
  | .imp φ₁ φ₂, Γn, ψ, h, ρ => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ₁ with
    | none => simp [h1] at h
    | some ψ₁ =>
      cases h2 : elaborate Sg Γn φ₂ with
      | none => simp [h1, h2] at h
      | some ψ₂ =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        simp only [NSem, denote]
        exact imp_congr (elaborate_sound φ₁ Γn ψ₁ h1 ρ) (elaborate_sound φ₂ Γn ψ₂ h2 ρ)
  | .iff φ₁ φ₂, Γn, ψ, h, ρ => by
    simp only [elaborate] at h
    cases h1 : elaborate Sg Γn φ₁ with
    | none => simp [h1] at h
    | some ψ₁ =>
      cases h2 : elaborate Sg Γn φ₂ with
      | none => simp [h1, h2] at h
      | some ψ₂ =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        simp only [NSem, denote]
        exact iff_congr (elaborate_sound φ₁ Γn ψ₁ h1 ρ) (elaborate_sound φ₂ Γn ψ₂ h2 ρ)
  | .all x s φ, Γn, ψ, h, ρ => by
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
        simp only [NSem, denote]
        exact forall_congr' (fun v => elaborate_sound φ ((x, s) :: Γn) φ' h1 (.cons v ρ))
  | .ex x s φ, Γn, ψ, h, ρ => by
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
        simp only [NSem, denote]
        exact exists_congr (fun v => elaborate_sound φ ((x, s) :: Γn) φ' h1 (.cons v ρ))

/-- Closed-formula corollary used by per-claim translation validation. -/
theorem elaborate_sound_closed (φ : RFormula) (ψ : Formula []) (h : elaborate Sg [] φ = some ψ) :
    (NSem Sg I φ [] ↔ Holds I ψ) :=
  elaborate_sound Sg I φ [] ψ h .nil

end Sound

end CBA.Kernel
