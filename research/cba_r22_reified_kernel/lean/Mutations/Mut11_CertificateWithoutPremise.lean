import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: certificates are conditional. Dropping premise 15:17 must break the certificate.
def bad : Certificate where
  premises := [P13, P14]
  conclusion := ofRaw sig1Co15 rawChain
  sound := by
    intro D I h
    have h13 : Holds I P13 := h _ (.head _)
    have h14 : Holds I P14 := h _ (.tail _ (.head _))
    intro hnr
    have hnc := h13 hnr
    exact ⟨(h14 hnc).1, (h14 hnc).2, (h14 hnc).1, (h14 hnc).2⟩
