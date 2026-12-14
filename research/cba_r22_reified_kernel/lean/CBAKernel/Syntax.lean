import Framework

/-!
# CBA reified kernel — WP1 typed syntax (R22 research prototype)

Intrinsically typed, de Bruijn-indexed syntax for exactly the CBA-1.0 formula
fragment (atoms over typed global keys, bound variables, typed constants,
`eq`, `not`, `and`, `or`, `implies`, `iff`, `forall`, `exists`), together with
its denotation into the *unmodified* historical `CBA.Framework.Interpretation`.

Status: FORMAL_SPECIFICATION / research prototype. A formula here is a
representation of a human-authored candidate interpretation; nothing in this
module asserts that any formula holds.
-/

namespace CBA.Kernel
open CBA.Framework

/-- A typing context lists the sorts of the bound variables, innermost first. -/
abbrev Ctx := List SortTag

/-- Well-typed de Bruijn variables: `Var Γ s` is a position in `Γ` holding sort `s`. -/
inductive Var : Ctx → SortTag → Type where
  | zero {Γ : Ctx} {s : SortTag} : Var (s :: Γ) s
  | succ {Γ : Ctx} {s t : SortTag} : Var Γ s → Var (t :: Γ) s

/-- Terms are bound variables or typed global constant keys (mentions, not referents). -/
inductive Term (Γ : Ctx) : SortTag → Type where
  | var {s : SortTag} : Var Γ s → Term Γ s
  | const (k : ConstantKey) : Term Γ k.sort

/-- Argument tuples, typed by a predicate signature (argument order is significant). -/
inductive Args (Γ : Ctx) : List SortTag → Type where
  | nil : Args Γ []
  | cons {s : SortTag} {ss : List SortTag} : Term Γ s → Args Γ ss → Args Γ (s :: ss)

/-- Formulas of the CBA-1.0 fragment. Binder names are inert annotations kept only
so that the serialized AST can be reproduced exactly (see `Formula.erase`). -/
inductive Formula : Ctx → Type where
  | atom {Γ : Ctx} (p : PredicateKey) : Args Γ p.sorts → Formula Γ
  | eq {Γ : Ctx} {s : SortTag} : Term Γ s → Term Γ s → Formula Γ
  | not {Γ : Ctx} : Formula Γ → Formula Γ
  | and {Γ : Ctx} : Formula Γ → Formula Γ → Formula Γ
  | or {Γ : Ctx} : Formula Γ → Formula Γ → Formula Γ
  | imp {Γ : Ctx} : Formula Γ → Formula Γ → Formula Γ
  | iff {Γ : Ctx} : Formula Γ → Formula Γ → Formula Γ
  | all {Γ : Ctx} (x : String) (s : SortTag) : Formula (s :: Γ) → Formula Γ
  | ex {Γ : Ctx} (x : String) (s : SortTag) : Formula (s :: Γ) → Formula Γ

/-- Values for the bound variables of a context. -/
inductive Env (D : Domain) : Ctx → Type where
  | nil : Env D []
  | cons {s : SortTag} {Γ : Ctx} : D s → Env D Γ → Env D (s :: Γ)

def Env.get {D : Domain} : {Γ : Ctx} → {s : SortTag} → Env D Γ → Var Γ s → D s
  | _, _, .cons x _, .zero => x
  | _, _, .cons _ ρ, .succ v => Env.get ρ v

section Semantics
variable {D : Domain} (I : Interpretation D)

def Term.eval {Γ : Ctx} (ρ : Env D Γ) : {s : SortTag} → Term Γ s → D s
  | _, .var v => ρ.get v
  | _, .const k => I.entity k

/-- Apply a curried relation of signature `ss` to a typed argument tuple. -/
def Args.apply {Γ : Ctx} (ρ : Env D Γ) : {ss : List SortTag} → Rel D ss → Args Γ ss → Prop
  | [], r, .nil => r
  | _ :: _, r, .cons t ts => Args.apply ρ (r (t.eval I ρ)) ts

/-- Exact classical semantics, into the historical `Interpretation` (unchanged). -/
def denote : {Γ : Ctx} → Formula Γ → Env D Γ → Prop
  | _, .atom p as, ρ => as.apply I ρ (I.relation p)
  | _, .eq a b, ρ => a.eval I ρ = b.eval I ρ
  | _, .not φ, ρ => ¬ denote φ ρ
  | _, .and φ ψ, ρ => denote φ ρ ∧ denote ψ ρ
  | _, .or φ ψ, ρ => denote φ ρ ∨ denote ψ ρ
  | _, .imp φ ψ, ρ => denote φ ρ → denote ψ ρ
  | _, .iff φ ψ, ρ => (denote φ ρ ↔ denote ψ ρ)
  | _, .all _ s φ, ρ => ∀ x : D s, denote φ (.cons x ρ)
  | _, .ex _ s φ, ρ => ∃ x : D s, denote φ (.cons x ρ)

/-- Closed formulas are evaluated in the empty environment. -/
abbrev Holds (φ : Formula []) : Prop := denote I φ .nil

end Semantics

end CBA.Kernel
