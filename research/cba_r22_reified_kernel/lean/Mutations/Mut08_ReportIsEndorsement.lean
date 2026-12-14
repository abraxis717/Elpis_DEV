import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: report does not entail endorsement (attempted bridge principle must not be provable).
theorem bad : ∀ (D : Domain) (M : ActModel D) (n s c : ConstantKey) (X : Content),
    M.occurs n .report c (.act s .assert c X) → M.occurs n .endorse c X := by
  intro D M n s c X h
  exact h
