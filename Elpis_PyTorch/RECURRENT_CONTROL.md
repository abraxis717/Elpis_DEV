# R15 recurrent OODA control (opt-in)

`elpis_unified.recurrent` lets one tower choose, event by event, which operand to query, how to use what it
reads and when to stop. It changes no predecessor module and no default: a tower without
`adapters.attach(tower, ControlConfig())` is exactly R14. R13 compact remains the selected reference; R15 is a
research candidate whatever its results (`evidence/R15/gates.json`).

## Owners

| Faculty | Frozen operator | Trainable interface | Chooses |
|---|---|---|---|
| Orient / ERSA | byte recurrence, explicit cells | `orient` faculty + `head.orient`, `inject.orient` | source: direct, local_query, recall, recalled_query, idle (internal events only) |
| Memory | R14 delta-rule operator | R14 memory controller (only writer) | keep, bind, overwrite, erase, recall |
| Observe / HARP | page keys, `query_proj`, byte code table | `observe` faculty (evidence) | evidence from the returned field |
| Decide / APRA | `ooda_dev.apra.refine_state` (anchored) | `decide` faculty + `head.decide`, `inject.decide`, address maps | finish, next, refine_local, revise, unresolved |
| Act / Decode | tied decode | `act` faculty + `head.act` | which messages to integrate |

## Added parameters (8,846; 273,896 trainable, 652,972 frozen; ceiling 275,203)

| Tensor | Shape | Count |
|---|---|---:|
| `encode.local`, `encode.memory`, `encode.decision` | 64 -> 16, no bias | 3,072 |
| `bridge` (identity initialised, tied across depths) | 16 -> 16 | 256 |
| `to_query` (input of the one frozen 128 -> 32 query projection) | 16 -> 128 | 2,048 |
| `inject.orient`, `inject.decide` (zero initialised) | 16 -> 64 | 2,048 |
| `facts` (read_present, found, revised, tie, top score, margin, delta RMS, reads/16) | 8 -> 64 | 512 |
| `head.orient` / `head.decide` / `head.act` (zero initialised) | 64 -> 5 / 5 / 4 | 910 |

The R13 `decide.continue`, `decide.query`, `orient.route*` heads stay in the substrate but are not used by this
path; `orient.query`'s head proposes orientation revisions. Write and retention intents are not instantiated:
a second writer of the recurrent cells would break the single accountable memory path.

## One action

```
h (ingestion orientation)        memory read message, facts
  Orient:  source = argmax over legal(head.orient(rep(h + inject(a_mem) + facts)))
  direct / recall:  Act on the neutral APRA latent (no resident request)
  local_query / recalled_query:  a = unit(encode_local(rep_query(h)))  or  unit(encode_memory(message))
loop:  u = to_query(a); resident read (counted service) -> field (byte 24, plus rotated byte 25)
       e = cap(observe.evidence(field, h0), h0);  z, d = anchored_refine(h0, e)
       r = decide(d, z, h0, inject(a), facts);  op = argmax over legal(head.decide(r))
       next:         a' = unit(bridge(unit(encode_decision(r))))
       refine_local: z, d = APRA(z, e) (no read)
       revise:       h0 <- h0 + cap(0.125 RMS, orient.query(rep(h0 + inject(a)))), re-orient, re-anchor
       finish / unresolved: stop
Act:   integrate the chosen messages (guide, correction, geometry, temporal, recall) and decode one byte
```

Legality only: at most 16 logical reads and 15 address transitions, 2 local refinements, 2 revisions and 64
events per action; `idle` only for internal events; zero addresses are rejected. Exhaustion and `unresolved`
are explicit statuses (the public byte API still returns the integrated byte; scoring counts it as a miss).

## Events, state and publication

* Proposals (`events.Proposal`) carry owner, operation, payload, consumed revisions (position, context, address
  epoch, weight generation, orientation, memory, decision), session, sequence and remaining budget; the ledger
  accepts each once and records why it rejects.
* Every resident request, the memory controller's retrieved value included, passes `service`: revision-bound,
  one read ID per physical read, a logical request charged on every cache hit, ranked pages counted.
* Per pending action: `h0`, `z` (128), `a` (16), the query (128), evidence (128), counters and short lists of
  page and read IDs; nothing grows with depth beyond them. Register publications are staged and applied at
  commit; a discard restores the orientation and publishes nothing.
* A byte action commits once, advances the position once and feeds ERSA once. `deliberate()` runs the same
  events without a byte; a revision persists until the next byte.

## Serving and training

`core` holds the only implementation of each transition. `train` runs it vectorized with teacher-forced pages
and operations (annealed), `evaluate` runs it hard over every position (with labelled interventions), and
`executor`/`session`/`swarm` run it live; q15 checks that hard replay, the single session and the exact swarm
agree on operations, pages, bytes and state.

## Training recipe (selected on seed-1 dev graphs, `evidence/R15/calibration_followup.json`)

* 12,000 steps of AdamW, lr 1e-3, 8 rows of 32 bytes each, one task family per step in a fixed round robin.
  The first third of the steps uses `STAGE_MIX` (single decisions), the rest the full 24-slot `MIX`.
* Chase and walk depths are at most 2 for the first 35% of steps, at most 4 to 70%, then up to 16.
* Gold pages replace the model's reads with a probability that anneals to zero at 60% of the steps.
* Operation labels stay on (`r15_annealed` removes them, `r15_nolabels` never has them). Sets of equally valid
  operations are supervised as sets; optional early caches are not supervised.
* Answer, source and next losses are a mean per decision category (local, memory recall, retrieval; query or
  not; each next operation), then averaged, so frequent direct positions do not drown the decisions.
* Each trainable tensor is clipped to norm 1 on its own: publication-gate gradients through the register are
  thousands of times larger than the rest and would otherwise scale down every update of their step.

The seven predeclared settings without the last two points failed four of five floors
(`calibration.json`, diagnosis in `calibration_diagnosis.json`).

## Cost per byte (logical)

`1` ingestion step (frozen ERSA + memory controller) `+ [retrieved-value write: 1 read]`
`+ 1` orient `+ reads x (rank candidates x 32 + evidence + APRA + decide) + local refinements x (APRA + decide)`
`+ revisions x (revision + orient)` `+ 1` act + decode. A direct action performs no resident work.

## Measured status (R15)

Mechanics pass; preservation, depth, composition and causality fail on all three evaluation seeds, so R13 stays
selected. Trained weights stop too early, often answer without querying, and choose later pages exactly as plain
field copying would. Details, numbers and the next boundary: `evidence/R15/FINDINGS.md` and `RESULTS.md`.

## Use and reproduce

`examples/control_demo.py`; commands in `evidence/R15/REPRODUCTION_COMMANDS.md`.
