import CBAKernel.Fixtures
import CBAKernel.Evidence
import CBAKernel.Structure
import Lean

/-! Axiom audit of every non-internal declaration under `CBA.Kernel` (bridge parts are
audited separately with `#print axioms` lines emitted by the generator). -/

open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let mut rows : Array (String × String) := #[]
  for (n, _) in env.constants.toList do
    if (`CBA.Kernel).isPrefixOf n && !n.isInternalDetail && !((`CBA.Kernel.Bridges).isPrefixOf n) then
      let axs ← liftCoreM (Lean.collectAxioms n)
      rows := rows.push (n.toString, toString (axs.toList.map (·.toString)))
  let sorted := rows.qsort (fun a b => a.1 < b.1)
  for (n, a) in sorted do
    logInfo m!"AXIOMS {n} {a}"
