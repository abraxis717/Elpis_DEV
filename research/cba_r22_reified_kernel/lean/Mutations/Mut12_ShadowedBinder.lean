import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: the checker rejects shadowing (as framework.py does): claiming acceptance fails.
theorem bad : (elaborate sigCtl [] (.all "x" .person (.all "x" .person (.atom "p" [.var "x"])))).isSome = true := rfl
