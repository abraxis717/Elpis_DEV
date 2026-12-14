import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: direction of conditionals (no converse). 1 Cor 15:13 reversed.
def mutRaw : RFormula :=
  .imp (.not (.atom "CBA.CorinthiansFirst01.ChristRaisedInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.divineReferent.Christ"]))
       (.not (.atom "CBA.CorinthiansFirst01.resurrectionOfDeadInArgument" [.const "CBA.CorinthiansFirst01.1CO"]))
theorem bad (D : Domain) (I : Interpretation D) :
    Validated I (CO15_13 D I) "CBA.CorinthiansFirst01.15.resurrectionConditional" sig_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030 mutRaw :=
  ⟨rfl, _, rfl, Iff.rfl⟩
