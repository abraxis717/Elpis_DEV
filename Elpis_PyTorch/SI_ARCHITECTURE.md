# SI: the recurrent latent control plane (R18, opt-in)

`elpis_unified.si` adds, under `tower.relational.native`, a shared recurrent substrate (SI) that reads the faculties'
publications and writes bounded residuals into their native contracts, plus two independent corrections: identity
features for the HARP query composer and an additive sufficiency correction. `si.attach.attach(tower, si=...,
identity=..., sufficiency=...)` is the only way in. Without it the tower is exactly R16/R17; with untrained modules
every decision and byte is the same (except `identity='pointer'`, which replaces the candidate keys). Nothing here is
promoted; results are in `evidence/R18/FINDINGS.md`.

## Ownership

```
tower (one parameter hierarchy, one owner per tensor)
├── frozen, never updated: conserved core 652,972 (HARP encoder/ranking, ERSA, APRA, Decode, geometry)
│                          R13 direct substrate 250,185
└── relational.native  (trainable)
    ├── faculty interfaces (R16)            orient, memory | composer, observe | apra, decide, revision | output, compute
    ├── identity.*                          owner: composer
    ├── sufficiency.*                       owner: decide
    └── si.*
        ├── encoders, blocks, attention,    owner: si  (shared, persistently eligible)
        │   depth, history, queries
        └── adapters.<destination>          owner: that destination's faculty
```

`si.ownership.owner_of` is the registry; `registry()` reports any shared tensor (there is none).

## SI's state and tokens

| token | built from (native source) | encoder | valid when | invalidated / reset |
|---|---|---|---|---|
| `si` | SI's own carried state | - | always | session reset, context replacement, retirement |
| `objective` | request `r`, orientation `h0` | si | always | republished after a revision |
| `ersa` | recalled byte | si | a byte was recalled | per byte |
| `harp` | record status, attributes, evidence, found | si | a read happened | replaced by each read |
| `apra` | hypothesis `z`, correction `d`, change of `z` | si | an APRA update happened | replaced by each update |
| `previous` | the hypothesis before the last update | si | as `apra` | with `apra` |
| `operand0-3` | stored value bytes per slot | si | the slot is filled | per action |
| `pending` | legal operations, reads, revisions, seen key | si | always | every event |
| `decode` | visible-candidate availability, slot count, previous commitment (persisting) | si | always | every event |
| `history[k]` | accepted SI states of earlier control evaluations | - | retained | ring of length `history` |

Native values stay authoritative: keys, records, operands and bytes are never replaced by a latent summary; SI only
adds to what a faculty's interface computes. Temporal and geometric condition publications act on the native
orientation state as before and are not SI tokens (no live temporal source exists: BLOCKED).

## One control evaluation

```
 published tokens X[K]  +  si state  +  history
          │  masked, grouped-query faculty attention (QK-RMS, per-head sigmoid gate)
          ▼          ×R applications of B shared blocks (attention + SwiGLU)
   computational depth: residual | Block Attention Residuals over completed applications (static,
          │              state-conditioned) | most recent | uniform
          ▼
   final RMSNorm (bounded state; without it the carried state grew without bound: evidence/R18/PROTOCOL_AMENDMENT_2.md)
          ▼
   new SI state ──► history ring          (adaptive: learned halting within R, straight-through)
          │
          ▼  one query per destination (decide, composer, apra, output, compute, revision, dispatch),
          │  grouped-query keys/values over the transformed tokens
          ▼
   residuals:  decide logits (+6) · composer pre-query state (+2w, + branch) · APRA fusion (+128) and gate (+2) ·
               output router (+w+1) · computed latent (+128) · revision delta (+128) · pair dispatch logit
```

Every adapter starts at zero. The controls (`attention='dense' | 'gru' | 'direct'`, `queries='shared'`,
`kv='component'`) replace one axis each.

## Events and dependencies

Events are dependency-driven, not a fixed OODA order: each event SI and the router propose an operation and the
engine enforces legality (operands, budgets, slots, generation). With `pair`, one dispatch may issue two
independent observations (both identities visible before any read), which converge in two operand slots:

```
      dispatch ──► query A ─┐
              └──► query B ─┴─► slots ─► finish        (one event instead of query, store, query, store)
```

SI's internal applications (R) are not events: they advance no position, run no HARP read, no ERSA step and no
APRA update. APRA refinement depth, HARP retrieval depth and SI depth are separate counts in every report.

## Persistence

`persist=True` carries SI's state and history across the engaged positions of one session (training runs a
session's positions in order; runtimes keep one state per stream). The new state is accepted only on commit, so a
retried prepare recomputes from the same state; context replacement and retirement drop it. Sessions never share
SI state.

## Learning permission and credit

```
eligible(owner, loss item) = stage permits owner AND the item's signal is about owner AND owner participated

 signal            permitted owners (+ delayed)
 engage            orient
 memory gates      memory
 status            observe
 operand           composer, si
 operation / pair  decide, si
 output            output, si
 compute           compute, si
 answer            output, compute, si   + delayed: apra, revision, observe (evidence behind the hypothesis)
```

`si.credit` differentiates each permitted set only with respect to that set; excluded parameters keep
`grad is None`, so AdamW moves neither their values nor their moments nor step counts. A parameter the computation
never used has no gradient path at all, so participation needs no extra mask. Ordinary stage training instead
follows every gradient path: e.g. the operation loss reaches the Observe, Orient, APRA and revision publications
(`evidence/R18/BASELINE_GRADIENT_GRAPH.json`). What removing that credit costs is measured in the findings.

## Identity features and sufficiency

`identity` compares each visible candidate segment with the request window, the recalled byte, the record, the
stored operands and the identities already queried (never a label or an unread entry). Modes add a pointer bias
(`exact`, `position`, `ordered`, `role`) or replace the content embedding (`pointer`); `dense` is the control.
`sufficiency` adds `delta_finish` and `delta_unresolved` to the trained operation scores; removing it restores the
trained scores exactly.
