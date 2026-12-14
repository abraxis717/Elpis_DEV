import CBAKernel.Fixtures
open CBA.Framework CBA.Kernel CBA.Kernel.Bridges.Sample0001 CBA.Kernel.Fixtures

-- Guarantee: argument order. feeding14 and leavenExchange (both sort event) swapped.
def mutRaw : RFormula :=
  .and (.atom "CBA.GospelContinuation1417.reportedPersonInvokesPriorEpisode" [.const "CBA.GospelContinuation1417.context16Leaven", .const "CBA.GospelContinuation1417.Jesus", .const "CBA.GospelContinuation1417.disciples", .const "CBA.GospelContinuation1417.event.leavenExchange", .const "CBA.GospelContinuation1417.event.feeding14"])
       (.atom "CBA.GospelContinuation1417.reportedPersonInvokesPriorEpisode" [.const "CBA.GospelContinuation1417.context16Leaven", .const "CBA.GospelContinuation1417.Jesus", .const "CBA.GospelContinuation1417.disciples", .const "CBA.GospelContinuation1417.event.feeding15", .const "CBA.GospelContinuation1417.event.leavenExchange"])
theorem bad (D : Domain) (I : Interpretation D) :
    Validated I (GC16 D I) "CBA.GospelContinuation1417.16.priorEpisodes" sig_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d mutRaw :=
  ⟨rfl, _, rfl, Iff.rfl⟩
