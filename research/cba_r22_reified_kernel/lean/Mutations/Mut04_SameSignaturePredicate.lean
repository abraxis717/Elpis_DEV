import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: predicate identity. MAT 9:34 with a different same-signature key (alias not premised).
def mutSig : Sig := ⟨[("CBA.GospelR21.attributed_accusation_ALIAS", [.context, .group, .person, .action])], sig_C_R21_MAT_9_34_accusation_ae5e774d3a.consts⟩
def mutRaw : RFormula :=
  .atom "CBA.GospelR21.attributed_accusation_ALIAS" [.const "R21.Matthew", .const "R21.MAT.9.Pharisees", .const "R21.MAT.Jesus", .const "R21.action.expelThroughDemonPrince"]
theorem bad (D : Domain) (I : Interpretation D) :
    Validated I (MAT9_34 D I) "R21.MAT.9.34.accusation" mutSig mutRaw :=
  ⟨rfl, _, rfl, Iff.rfl⟩
