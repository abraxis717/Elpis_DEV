# R18 architectural audit (main b1e61ba, before any R18 module)

Data: `BASELINE_OWNERSHIP.json`, `BASELINE_GRADIENT_GRAPH.json`, `BASELINE_CONTROL_GRAPH.json` (from
`tools/r18_audit.py`); runtime baseline in `BASELINE_RUNTIME.json`.

## Parameters and ownership

| group | parameters | updated by R18 |
|---|---|---|
| conserved frozen core (HARP, ERSA, APRA, Decode) | 652,972 | never |
| R13 compact direct substrate | 250,185 | never |
| R16 native interfaces | 475,169 | yes, per permission |
| total (parent tower) | 1,378,326 | |

Native owners: compute 142,848; observe 69,319; revision 53,952; composer 53,120; output 44,673; decide 35,526;
apra 33,282; orient 23,873; memory 18,576. No tensor is shared or owned twice; every native tensor is in one AdamW
group with weight decay 0.

## Control graph

Per byte (engaged or not): frozen ERSA on the direct path and again in native perception (two separate states), the
memory interface (write/erase/read gates) and frozen delta recurrence over the 16-slot bank, the engage router and
request `r`, the R13 direct readout.

Per engaged event: decide (argmax over legal operations) then one of query (composer segments, frozen HARP ranking,
observe interprets the record, apra fuses it, frozen APRA refines), store, revise, finish (output copy pointer or
compute relation latent, frozen Decode). Discrete boundaries: the operation, key segments, record selection and copy
selection.

State that survives a byte: the ERSA recurrence, the ERSA bank, the resident HARP table and the direct-path
carrier. `record/has/attr/status/evidence` are overwritten by each read; `z` is kept one step back; operand slots
(4), query history (16) and the R17 event rows (8) are bounded and transaction local, as are `r` and `h0`.

Paths that bypass a faculty: unengaged positions are answered by R13 alone; finish can copy a visible candidate
without APRA; the compute head reads operand slots and `r` directly, so it can answer relations without APRA.

## Which parameters ordinary training moves

Gradient reach of each loss on the parent (stage permission aside):

| loss | owners reached |
|---|---|
| operation | apra, decide, observe, orient, revision |
| operand | apra, composer, observe, orient, revision |
| output | apra, observe, orient, output, revision |
| answer | apra, compute, observe, orient, output, revision |
| compute | apra, compute, observe, orient |
| engage | orient |
| status | observe |
| memory gates / operand | memory |

So under ordinary stage permission the producers of `r`, `h0`, `attr`, `z` and the revision are trained by their
consumers' losses. R18's selective rule removes exactly that credit; the screens measure the cost.

## What training actually changed

R17 parent (R16 c_all2, half scale, seed 1), measured from the stage checkpoints: every stage changed only owners it
permitted and every permitted owner changed. Stage permission is respected; what is missing is per-example
permission within a stage.

## Autonomous execution (parent, 9,896 bytes)

1,113 engaged positions; operations: query 2,511, store 442, finish 1,033, unresolved 80, revise 27, refine 0.
Per byte: 2 ERSA steps, 1 memory interface, 1 engage router.

## Redundant computation

The two ERSA steps run the same frozen recurrence on the same input and identical state as long as the direct path
applies no stimulation (the R13 compact substrate has no extension). Checked bit for bit over 155 positions, and
again with a temporal publication (which conditions only native and ends the sharing). `NativeSession(...,
share_orientation=True)` reuses the direct result; it is off by default. Measured effect: `LATENCY.json`.

## What the audit implies

- A module that only adds residuals into existing contracts keeps every conserved component, the legal-operation
  checks and exact execution modes intact.
- Excluding parameters needs `grad is None`, not a zero gradient: AdamW would otherwise move moments and steps.
- The router's argmax has no gradient; operation credit reaches `decide` through its cross-entropy only.
