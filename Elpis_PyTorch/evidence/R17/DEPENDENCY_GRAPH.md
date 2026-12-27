# R16 native control: dependency graph (read from the source, not the documentation)

Source: `src/elpis_unified/native/{engine,interfaces,session}.py` at the parent commit. One action = one scored
position. `r` = engage/request representation, `h0` = ERSA orientation at the byte, `z` = APRA hypothesis,
`d` = APRA correction, `attr/status` = the latest record's interpretation.

```mermaid
flowchart TD
  X[context bytes] --> ERSA[frozen ERSA orientation h0]
  ERSA --> MEM[memory router: write/erase/read, key, value] --> BANK[(frozen delta bank, 16 slots)]
  BANK --> RECALL[recalled byte + present]
  ERSA --> REQ[orient router: engage, r]
  RECALL --> REQ
  X --> REQ
  REQ -->|engaged| LOOP
  subgraph LOOP[event loop, bounded at 48 events and 16 reads]
    DEC[decide: r h0 attr z status has reads slots seen revised present] -->|legal argmax| OP{operation}
    OP -->|query| COMP[composer: r h0 attr status slots reads -> two 8-byte pointers; keys = position + 2 bytes]
    COMP --> HARP[frozen HARP encoder + resident ranking + tie break]
    HARP --> OBS[observe: value bytes, stored key bytes 8,16, asked key bytes 0,8, match]
    OBS --> ATTR[attr status e] --> APRA[apra fuse -> frozen refine_state] --> Z[z, d]
    OP -->|store| SLOTS[(operand slots, 8 bytes each)]
    OP -->|refine| APRA
    OP -->|revise| REV[revision: h0 z d attr r status] --> H0[h0 capped 0.125] --> REQ2[r recomputed]
    OP -->|finish| OUT[output: r h0 attr z status slots reads -> candidate or computed]
    OP -->|finish| CMP[compute: r, 2 bytes per slot, attr, z]
    OP -->|unresolved| U[direct byte stands]
  end
  OUT --> DECODE[frozen tied Decode] --> COMMIT[one committed byte]
```

| Edge | Owner of the trained map | Validity and lifetime | Gradient | Discrete selection |
|---|---|---|---|---|
| bytes -> memory ops | memory | per byte; bank persists per session | labelled BCE/CE only | thresholds and argmax; bank step frozen |
| window, h0, recall -> engage, r | orient | per byte; `r` rewritten only by revise | labelled engage BCE; downstream through `r` | engage threshold |
| state -> operation | decide | per event | labelled operation CE (counterfactual arm aside) | legal argmax |
| state -> pointers | composer | per query | labelled operand set CE | argmax per segment |
| key -> record | frozen HARP | per query | none (hard) | ranking, exact-byte tie break |
| record -> attr, status, e | observe | replaced by the next read | status CE; downstream through attr/e | none (status probs are served) |
| attr, z, r -> fused | apra | `z`, `d` replaced per update | downstream through frozen refine | none |
| record value -> slot | (hard copy) | until the action ends; counter in `nslot` | none | decide chooses store |
| state -> delta | revision | at most twice per action | downstream only | decide chooses revise |
| state -> source | output | at finish | output set CE, answer CE (straight-through) | argmax over 24 candidates and computed |
| operands -> latent | compute | at finish | compute CE, answer CE | none |

Commit boundary: the direct path's ticket (`RelationalSession.prepare_relational` / `commit`) publishes one byte;
a native action only replaces the logits of that ticket. Perception runs once per position (`NativeState._perceived`),
so a retried prepare does not repeat a memory write. Stale and foreign tickets are rejected by the direct session.

## Information the composer cannot see
- No `z` or `d`: a late reinterpretation reaches it only through `r`/`h0` (after revise) or through the current
  record's `attr`. In `movedq` the post-move records carry relation byte `REL2` in their stored key, which
  `observe` reads, so the composer can continue without revision.
- Candidate content beyond the first two bytes (the kind embedding is positional).
- Previous records and slot contents (only the slot count).

## Documentation reconciled with source
`NATIVE_CONTROL.md` states "Routers read the orientation (not the hypothesis)". The decide, output, compute and
revision interfaces do read `z`; only the composer (and observe) do not. The statement is corrected in R17.
