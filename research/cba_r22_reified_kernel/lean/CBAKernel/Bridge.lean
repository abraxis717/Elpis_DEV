import CBAKernel.Raw

/-!
# WP1 — translation validation against the unmodified historical declarations

For a historical claim declaration `under_C… D I : Candidate` (emitted by the qualified
Python emitter and compiled unchanged), `Validated` certifies that

* its metadata identifier is the registry claim id (ID preservation), and
* the serialized AST `raw` (transcribed from REGISTRY.json) is accepted by the Lean-side
  checker, and the historical content is *definitionally* the typed denotation of the
  elaborated formula (checked by `Iff.rfl`, i.e. by the Lean kernel).

Composed with the general theorem `elaborate_sound`, this yields the end-to-end
statement `Validated.reference`: the historical declaration means exactly what the
reference semantics of the serialized AST says. The Python emitter therefore leaves
the trusted base for every validated claim.
-/

namespace CBA.Kernel
open CBA.Framework

structure Validated {D : Domain} (I : Interpretation D) (c : Candidate)
    (ident : String) (Sg : Sig) (raw : RFormula) : Prop where
  ident_eq : c.metadata.ident = ident
  typed : ∃ ψ : Formula [], elaborate Sg [] raw = some ψ ∧ (c.content ↔ Holds I ψ)

theorem Validated.reference {D : Domain} {I : Interpretation D} {c : Candidate}
    {ident : String} {Sg : Sig} {raw : RFormula} (h : Validated I c ident Sg raw) :
    (c.content ↔ NSem Sg I raw []) := by
  obtain ⟨ψ, he, hc⟩ := h.typed
  exact hc.trans (elaborate_sound_closed Sg I raw ψ he).symm

end CBA.Kernel
