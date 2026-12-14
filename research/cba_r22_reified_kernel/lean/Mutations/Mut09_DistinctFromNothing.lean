import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: no unique-name assumption. Distinctness of the two feedings is NOT derivable from
-- the historical 16:9-10 claim alone (the collapse model refutes it; any proof attempt fails).
theorem bad (D : Domain) (I : Interpretation D) (h16 : (GC16 D I).content) :
    I.entity ⟨"CBA.GospelContinuation1417.event.feeding14", .event⟩ ≠ I.entity ⟨"CBA.GospelContinuation1417.event.feeding15", .event⟩ := by
  intro h
  exact h16
