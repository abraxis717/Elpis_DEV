import CBAKernel.Models
import EvidencePair

/-!
# Temporal premises (question F) and payoff-sign geometry (question G) — small prototypes

* `narrated_precedes` is uninterpreted in the registry (its description: "no global ordering
  or transitivity axiom supplied"). Order reasoning is therefore available only under an
  explicit, per-context `StrictOrderPremise`; without it even a 2-cycle is consistent.
* Matched-payoff contrast G001 (R5A): identical payoff deltas, different coercion evidence.
  No function of the payoff data reproduces the structural record (non-factorization), and
  the payoff *sign class* is invariant under rescaling of synthetic units. No ordering,
  score or moral label is defined on worlds.
-/

namespace CBA.Kernel
open CBA.Framework

def precKey : PredicateKey := ⟨"cba.rel.v1.narrated_precedes", [.context, .event, .event]⟩

/-- Explicit per-context order premise (a reviewed sidecar, never a global axiom). -/
def StrictOrderPremise {D : Domain} (I : Interpretation D) (c : D .context) : Prop :=
  (∀ e : D .event, ¬ I.relation precKey c e e) ∧
  (∀ e₁ e₂ e₃ : D .event, I.relation precKey c e₁ e₂ → I.relation precKey c e₂ e₃ →
    I.relation precKey c e₁ e₃)

/-- Without the premise the registry predicate admits cycles. -/
theorem precedes_cycle_consistent :
    ∃ (D : Domain) (I : Interpretation D) (c : D .context) (e₁ e₂ : D .event),
      I.relation precKey c e₁ e₂ ∧ I.relation precKey c e₂ e₁ :=
  ⟨UnitD, collapse True, (), (), (), trivial, trivial⟩

/-- With the premise, precedence is asymmetric (and transitive by definition). -/
theorem precedes_asymm {D : Domain} (I : Interpretation D) (c : D .context)
    (h : StrictOrderPremise I c) (e₁ e₂ : D .event)
    (h₁₂ : I.relation precKey c e₁ e₂) : ¬ I.relation precKey c e₂ e₁ :=
  fun h₂₁ => h.1 e₁ (h.2 e₁ e₂ e₁ h₁₂ h₂₁)

/-! ## Payoff-sign geometry -/

inductive Sign where
  | neg | zero | pos
  deriving DecidableEq, Repr

def sign3 (x : Int) : Sign := if x < 0 then .neg else if x = 0 then .zero else .pos

/-- A matched-payoff world: synthetic payoff deltas plus evidence on one structural atom. -/
structure PWorld where
  actorDelta : Int
  otherDelta : Int
  coercion : CHAD.E

def signClass (w : PWorld) : Sign × Sign := (sign3 w.actorDelta, sign3 w.otherDelta)

/-- G001.A / G001.B (R5A): delta `[-10, 15]` in both; coercion contradicted vs supported. -/
def g001A : PWorld := ⟨-10, 15, .f⟩
def g001B : PWorld := ⟨-10, 15, .t⟩

/-- **Non-factorization.** No function of the payoff data reproduces the coercion record. -/
theorem payoff_insufficient :
    ¬ ∃ f : Int × Int → CHAD.E, ∀ w : PWorld, f (w.actorDelta, w.otherDelta) = w.coercion := by
  intro ⟨f, hf⟩
  have hA := hf g001A
  have hB := hf g001B
  simp only [g001A, g001B] at hA hB
  rw [hA] at hB
  cases hB

/-- The matched pair has the same sign class but distinguishable structure. -/
theorem g001_matched : signClass g001A = signClass g001B ∧ g001A.coercion ≠ g001B.coercion :=
  ⟨rfl, by decide⟩

/-- **Unit invariance.** Rescaling synthetic utilities by a positive factor leaves the sign
class unchanged (magnitudes carry no interpersonal comparability). -/
theorem sign3_scale (k x : Int) (hk : 0 < k) : sign3 (k * x) = sign3 x := by
  unfold sign3
  by_cases hx : x < 0
  · have : k * x < 0 := Int.mul_neg_of_pos_of_neg hk hx
    simp [hx, this]
  · by_cases hz : x = 0
    · subst hz; simp
    · have hpos : 0 < x := by omega
      have : 0 < k * x := Int.mul_pos hk hpos
      have h1 : ¬ k * x < 0 := by omega
      have h2 : ¬ k * x = 0 := by omega
      simp [hx, hz, h1, h2]

end CBA.Kernel
