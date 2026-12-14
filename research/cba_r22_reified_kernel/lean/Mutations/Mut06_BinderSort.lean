import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: binder sorts. M5.A44A with b ranging over groups: rejected by the checker.
def mutRaw : RFormula :=
  .all "a" .person (.all "b" .group (.imp (.atom "legacy.AdversaryInterpretation.addressed" [.var "a"]) (.imp (.atom "legacy.AdversaryInterpretation.enemy" [.var "a", .var "b"]) (.atom "legacy.AdversaryInterpretation.prescribedLove" [.var "a", .var "b"]))))
theorem bad (D : Domain) (I : Interpretation D) :
    Validated I (M5A44A D I) "M5.A44A" sig_C_M5_A44A_dab4e2ea8d mutRaw :=
  ⟨rfl, _, rfl, Iff.rfl⟩
