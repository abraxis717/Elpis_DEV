import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: constant (mention) identity. Pharisees replaced by scribes (same sort, no coreference premise).
def mutSig : Sig := ⟨sig_C_R21_MAT_9_34_accusation_ae5e774d3a.preds, [("R21.Matthew", .context), ("R21.MAT.9.scribes", .group), ("R21.MAT.Jesus", .person), ("R21.action.expelThroughDemonPrince", .action)]⟩
def mutRaw : RFormula :=
  .atom "CBA.GospelR21.attributed_accusation" [.const "R21.Matthew", .const "R21.MAT.9.scribes", .const "R21.MAT.Jesus", .const "R21.action.expelThroughDemonPrince"]
theorem bad (D : Domain) (I : Interpretation D) :
    Validated I (MAT9_34 D I) "R21.MAT.9.34.accusation" mutSig mutRaw :=
  ⟨rfl, _, rfl, Iff.rfl⟩
