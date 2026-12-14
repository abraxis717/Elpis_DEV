import CBAKernel.Syntax

/-!
# Small generic models used for countermodels (no source claim is evaluated as true here)
-/

namespace CBA.Kernel
open CBA.Framework

/-- The curried relation of signature `ss` that is constantly `P`. -/
def constRel (D : Domain) (P : Prop) : (ss : List SortTag) → Rel D ss
  | [] => P
  | _ :: ss => fun _ => constRel D P ss

theorem Args.apply_constRel {D : Domain} (I : Interpretation D) {Γ : Ctx} (ρ : Env D Γ) (P : Prop) :
    ∀ {ss : List SortTag} (as : Args Γ ss), as.apply I ρ (constRel D P ss) ↔ P
  | [], .nil => Iff.rfl
  | _ :: _, .cons _ ts => Args.apply_constRel I ρ P ts

/-- One-point carrier for every sort: every mention of a sort co-refers. -/
def UnitD : Domain := fun _ => Unit

/-- The collapse interpretation: one object per sort, every atom interpreted as `P`. -/
def collapse (P : Prop) : Interpretation UnitD := ⟨fun k => constRel UnitD P k.sorts, fun _ => ()⟩

/-- Negation-free formulas (no `not`; `imp`/`iff` allowed). -/
def Formula.NegFree : {Γ : Ctx} → Formula Γ → Prop
  | _, .atom _ _ => True
  | _, .eq _ _ => True
  | _, .not _ => False
  | _, .and φ ψ => φ.NegFree ∧ ψ.NegFree
  | _, .or φ ψ => φ.NegFree ∧ ψ.NegFree
  | _, .imp φ ψ => φ.NegFree ∧ ψ.NegFree
  | _, .iff φ ψ => φ.NegFree ∧ ψ.NegFree
  | _, .all _ _ φ => φ.NegFree
  | _, .ex _ _ φ => φ.NegFree

/-- **Collapse theorem.** Every negation-free formula holds in the collapse model, in which
all mentions of a sort denote one object. Hence negation-free claims never entail any
distinctness of referents: distinctness must be stated explicitly where warranted. -/
theorem collapse_satisfies : ∀ {Γ : Ctx} (φ : Formula Γ) (ρ : Env UnitD Γ),
    φ.NegFree → denote (collapse True) φ ρ
  | _, .atom _ as, ρ, _ => (Args.apply_constRel (collapse True) ρ True as).2 trivial
  | _, .eq _ _, _, _ => rfl
  | _, .not _, _, h => False.elim h
  | _, .and φ ψ, ρ, h => ⟨collapse_satisfies φ ρ h.1, collapse_satisfies ψ ρ h.2⟩
  | _, .or φ _, ρ, h => Or.inl (collapse_satisfies φ ρ h.1)
  | _, .imp _ ψ, ρ, h => fun _ => collapse_satisfies ψ ρ h.2
  | _, .iff φ ψ, ρ, h => ⟨fun _ => collapse_satisfies ψ ρ h.2, fun _ => collapse_satisfies φ ρ h.1⟩
  | _, .all _ _ φ, ρ, h => fun x => collapse_satisfies φ (.cons x ρ) h
  | _, .ex _ _ φ, ρ, h => ⟨(), collapse_satisfies φ (.cons () ρ) h⟩

end CBA.Kernel
