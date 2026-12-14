import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: claim-ID preservation. Correct content, wrong claim identifier.
theorem bad (D : Domain) (I : Interpretation D) :
    Validated I (MAT9_34 D I) "R21.MAT.9.3.accusation" sig_C_R21_MAT_9_34_accusation_ae5e774d3a raw_C_R21_MAT_9_34_accusation_ae5e774d3a :=
  ⟨rfl, _, rfl, Iff.rfl⟩
