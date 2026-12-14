import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: guards/scope are preserved. M5.A44A without the "addressed" guard.
def mutRaw : RFormula :=
  .all "a" .person (.all "b" .person (.imp (.atom "legacy.AdversaryInterpretation.enemy" [.var "a", .var "b"]) (.atom "legacy.AdversaryInterpretation.prescribedLove" [.var "a", .var "b"])))
theorem bad (D : Domain) (I : Interpretation D) :
    Validated I (M5A44A D I) "M5.A44A" sig_C_M5_A44A_dab4e2ea8d mutRaw :=
  ⟨rfl, _, rfl, Iff.rfl⟩
