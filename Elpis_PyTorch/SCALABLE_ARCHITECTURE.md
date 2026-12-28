# Scalable component-native architecture (R21)

One model, built around the frozen Elpis components, whose learned capacity scales from a small dense development
model to 4 billion parameters. Code: `src/elpis_unified/scale/`. Status: mechanically qualified on CPU; no large
preset has been trained and CUDA execution has not been run.

## Contract

```
byte -> frozen orientation (ERSA) -> SI workspace of typed publications (+ cross-byte context)
     -> SI chooses one operation:
          observe -> Observe substrate -> HARP (frozen retrieval)
          recall / write / erase -> Orient substrate -> ERSA delta memory (frozen)
          refine / revise / combine -> Decide substrate -> APRA (frozen refinement)
          bind: bind the retrieved value as an operand
          act   -> Act substrate -> next byte (copy through frozen Decode, or a computed latent)
     -> the result is published back into SI, which chooses again until it acts (bounded events per byte)
```

SI is the only dispatcher. No legacy decision policy is called anywhere on the corpus or generation path (q21 makes
every legacy entry point raise), and nothing imposes a fixed Observe/Orient/Decide/Act order.

## Layers of parameters

| part | where | runs when |
|---|---|---|
| frozen tower (903,157): ERSA core, APRA, Decode, the R13 relational reference | `tower.core`, `tower.relational` | orientation every byte; HARP/APRA/Decode when an operation uses them |
| interface banks (R20): SI controller, publication encoders, native-key / memory / refinement / answer heads | `tower.relational.r20.<owner>` | publications every event; a faculty's heads only when SI selects it |
| component banks: sparse experts between SI's query and a faculty's heads | `tower.relational.r21.<faculty>` | only when SI selects that faculty |
| SI specialists: sparse experts on the SI state after the event stack | `r21.si.specialists` | every event, only the routed experts |
| SI context: causal attention over one summary per byte, bounded window | `r21.si.context` | once per byte, never per event |

Every output projection of the substrate starts at zero: a new model computes exactly what its R20 interface computes,
and capacity is added behind routers.

## Sparsity

1. **Faculty**: a faculty the event does not select executes none of its bank or heads.
2. **Expert**: each bank routes every row to its top-k experts (top-2 by default, chosen over top-1 by the
   development comparison in `evidence/R21/ROUTING.json`; top-1 per faculty on request). Only those run. Unrouted experts receive no gradient, so AdamW leaves their values, moments and step counts unchanged.
3. **Temporal**: publications are built once per event from stored results; the context is computed once per byte and
   cached (bounded window); frozen orientation advances once per byte.
4. **Training**: only routed experts and selected faculties get gradients; activation checkpointing recomputes each
   event's graph when memory requires it.

## Parameter accounting

`scale.accounting` gives exact counts from the configuration (verified against meta and real builds) and, per event
destination, an upper bound of the parameters executed: *always* (SI stack, heads, publication encoders, shared bank
parts and routers), routed SI experts, the selected faculty, and the frozen components. Per byte it also reports
unique parameters and applications over an event sequence, FLOPs and memory traffic
(`evidence/R21/PRESETS.json`).

| preset | total | active per event | always active | unique per byte (observe, act) |
|---|---|---|---|---|
| elpis-200m | 200,086,988 | 12.8-13.8 M | 7.2 M | 22.8 M |
| elpis-500m | 499,927,708 | 24.4-25.9 M | 11.1 M | 52.1 M |
| elpis-1b | 999,750,332 | 44.9-47.5 M | 21.0 M | 96.1 M |
| elpis-4b | 4,000,096,588 | 109.4-114.2 M | 58.5 M | 234.2 M |

Going from 200M to 4B mainly adds specialists (and a wider SI interface), not per-byte cost in proportion.

## Corpus runtime

For real text the runtime (`scale.env`, `scale.training`) runs one transaction per byte: the output distribution is a
pointer-generator over the frozen Decode — a mixture of copying candidate bytes (context records, operands, window,
memory) and decoding a computed latent — so the byte loss differentiates into the Act bank and, through the shared SI
state, into the SI context. Discrete choices (operation, key segments, memory sources, operands) get credit from a
fading architectural prior and from REINFORCE on the byte loss. See `TRAINING_GUIDE.md`.

## Not implemented

* A packed multi-session serving path for the scaled substrate (the R20 packed session bypasses the substrate);
  generation uses the reference executor, with optional packed expert routing.
* Expert residency (keeping dormant experts off the accelerator), compressed weights, distillation.
* CUDA execution: device placement, bf16 and fused AdamW are wired but have never run on an accelerator.
* fp16: not offered. Its gradients overflow even at a loss scale of 1 (seen on CPU); bf16 and fp32 train.
