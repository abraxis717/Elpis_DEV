import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: no FDE material modus ponens. Claim that the consequent is designated: refuted by decide.
example : CHAD.designated (CHAD.disj (CHAD.neg .b) .f) = true → CHAD.designated .f = true := by decide
