# R11F Tower interface proposal: typed requests for bounded internal computation

**Status: a proposal. No Tower code changes in R11, no neural state is mutated, and nothing here is implemented
Tower-side.** `research/pytorch/src/elpis_tower/` is unchanged; `research/pytorch/SOURCE_SHA256.json` and its pin in
`research/PYTORCH_RALPH_SHA256.txt` still hold, and the four Tower smokes still pass (receipt `TOWER_SOURCE_UNCHANGED`).
Every Tower fact below is cited from the mechanism ledger ([MECHANISM_LEDGER.md](MECHANISM_LEDGER.md), sections 2.1 to
2.14 and 4), which was written from the source in R9A. The parts that are already qualified are R9E's read-only shadow
observation ([INTEGRATION.md](INTEGRATION.md)) and R9F's single active acquisition action, `Session.select`
([ACTIVE.md](ACTIVE.md)).

## 1. Principle

The latent controller of [R11F_LATENT_CONTRACT.md](R11F_LATENT_CONTRACT.md) never holds a Tower object. It emits a
typed request through its host. The host is a RALPH-side adapter that the Session's owner runs: today the only one is
`ralph.integration.tower_active.TowerRetriever`. Every Tower mechanism keeps its owner:

| mechanism (ledger) | owner and authority | what a RALPH request may do | what it may never do |
|---|---|---|---|
| `Tower.interpret` / `Tower.refine` (2.1) | the Session calls it, with its own provider and stamp check | ask the Session for one bounded interpretation (hops ≤ a declared budget ≤ `MAX_REASONING_HOPS` = 64) and receive a plain-Python copy of the trace | call it directly, pass a provider, change `soft`, or hold the returned tensors |
| APRA `Interpretation.forward` (2.2) and `StopPolicy` (2.3) | APRA's interpretation contract; `control` is reserved for `LiveCommit.observe` | read `support_logits` and `stop_logits` as **uncertified neural scores** | **be passed as `control`** (ledger 4.1); replace or feed `StopPolicy`; treat a `LEARNED_STOP` as a stopping certificate |
| HQR (2.9) | the transition authority inside `Interpretation._hop` | nothing beyond the hop budget of a requested interpretation | choose, steer or override a hop's transition |
| ERSA (2.10) | owns the neural recurrence (`State`, `delta_step`, the clock in `LanguagePath.encode`) | nothing | write cells, alias RALPH's state into ERSA state, advance `position`, or use R72's `UnifiedTower.reason` (2.14), which writes cells |
| HARP `Index` (2.7) and `Session.select` (2.6) | the Session owns the index | `Session.select` through `TowerRetriever`: read-only, clock unchanged, `revision_checks` + 2 per call (ledger 4.3, 4.8) | call `append`, read unsealed-tail records (R9F refuses them), or call `check()` |
| Addressing (2.8) | neural relevance scores; exact top-k selection | read scores as uncertified | present them to BunnyNet as evidence without a declared calibration (ledger 4.4, BN-C18) |
| Runtime snapshot and revision (2.13) | `Snapshot`, `certificate`, `model_revision` | bind every response to the SHA-256 of `session.rev` and to the clock stamp | treat the revision tuple as a weight certificate. It holds object ids and storage pointers: an identity within one process |
| Commitment and proof kernel (2.5) | `LiveCommit.verify`/`observe`, `ProofKernel`: symbolic certificates over typed records (`VERIFIED_EXPLICIT`) | nothing | **reinterpret a BunnyNet statistical certificate as a proof-kernel certificate, or the reverse.** No mapping exists between the two objects and none is introduced (ledger 2.5) |
| Reuse (2.12) | `ReusePolicy`, `ReasoningCarry`; authority includes `id(query)`, `data_ptr`, `_version` | nothing | touch `session.query` |

## 2. Typed requests (proposal)

A request is a frozen record that the controller's host serializes. It names an operation, a bound and a budget,
and nothing else:

```
ComputationRequest(
    kind:      SELECT | INTERPRET | EXTERNAL_OPERATION,
    payload:   SELECT: query tokens (3..256); INTERPRET: query span and hop budget (1..64);
               EXTERNAL_OPERATION: a declared operator name and typed arguments (outside the Tower),
    budget:    declared compute units the controller is charged before the request runs,
    revision:  the SHA-256 of session.rev the controller's state was built against,
    request_id)
```

The response is a typed observation that the loop's `transition` checks like any other (R11D):

```
ComputationResponse(
    request_id, revision (must equal the request's; otherwise STALE and refused, as in R11B),
    stamp_before == stamp_after (the clock did not advance; otherwise the host raises, as Session._interpret does),
    outputs:   plain-Python copies only: SELECT records (address, tokens) inside the archived evidence;
               INTERPRET path, termination and per-step candidate ids with support/stop scores labelled
               UNCERTIFIED_NEURAL_SCORE; EXTERNAL_OPERATION its declared typed result,
    cost:      the units actually charged,
    status:    SERVED | REFUSED_BY_OWNER(reason) | OVER_BUDGET | STALE)
```

**Rules.**

1. The Session's owner may refuse any request (REFUSED_BY_OWNER). A refusal is an observation, never an error that
   the controller can retry around: the mask removes the operation for that state.
2. `INTERPRET` runs with `control` wired exactly as `Session._interpret` wires it today: to `LiveCommit.observe` when a
   typed snapshot exists, otherwise not at all. RALPH's request carries no callback. A `CONTROL_STOP` remains the
   proof kernel's business (`VERIFIED_EXPLICIT` or "unverified stop").
3. Neural outputs enter BunnyNet only through the R9 adapter that marks them uncertified. Without a declared
   calibration, BunnyNet refuses them (BN-C18). A learned controller may use them as features, as it may use any
   observation. They never become evidence by being observed.
4. Every response is bound to the revision digest and the stamp. A response from another revision is refused
   (STALE), and the R11B stale-authority rules apply unchanged.
5. Compute is charged to the latent loop's budget before the request runs (R11F budget contract). An exhausted budget
   ends the episode RESOURCE_EXHAUSTED with no commitment.
6. The disabled path stays invariant (ledger 4.6, BN-C17): with no RALPH host attached, parameters, names, state-dict
   keys, outputs, gradients, recurrent states, the clock, commitment semantics and checkpoints are identical.
7. No module under `elpis_tower` imports `ralph` (ledger 4.5). The request and response types are RALPH-side and
   duck-typed, like R9E's `tower_contract`.

## 3. What is already qualified, and what is not

| item | status |
|---|---|
| read-only shadow observation of `Session.trace` after the cycle (R9E) | qualified (disabled-path parity, BN-C17) |
| `SELECT` through `Session.select` by `TowerRetriever` (R9F) | qualified: owned sections equal to an untouched twin, `revision_checks` + 2 per select, identical continuations; 20-seed replication, 43,961 selects |
| `INTERPRET` requests | **not implemented, not qualified**. A Session-side server would be a Tower change and is out of scope for R11 |
| `EXTERNAL_OPERATION` | RALPH-side only; the R11A dispatch contracts apply |
| learned controller in the loop | **not implemented**; no neural state mutation in R11 |
| any mapping between BunnyNet and proof-kernel certificates | **none, by design**, now or later |

A qualification of `INTERPRET` would need what R9F did for `SELECT`:
- the Session's owned sections equal to an untouched twin after every request;
- the clock and stamp unchanged;
- the exact `revision_checks` delta;
- identical continuations;
- refusal of every request made with a stale revision;
- proof that RALPH never reaches `control`, `StopPolicy`, ERSA state or the HARP index.
