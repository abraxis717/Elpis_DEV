# Relational substrate over frozen faculties (R12)

The faculties keep their mathematics; what trains is the substrate that decides
which relationship between them to use, what to send, when to retrieve again and
how to use what comes back. Code: `src/elpis_unified/relational/`. Evidence:
`evidence/R12/`. Measured status of each claim: `evidence/R12/RESULTS.md`.

## Three kinds of routing

| Kind | Decides | Where | Learned |
|---|---|---|---|
| expert routing | which experts of one faculty's bank compute | `ExpertBlock.router` | yes (sparse/hybrid) |
| relational routing | which relationship between faculties is used (retrieve, retrieve again, publish) | `orient.route`, `decide.continue`, `*.publish.gate` | yes |
| runtime scheduling | when a ready operation runs, in which batch | `swarm/runtime.py`, `relational/swarm.py` | no: dependencies, validity, fairness |

Learned routers only propose. `contracts.validate` and the session refuse a
proposal whose relationship, endpoints, revisions, payload or budget are invalid,
and the action then falls back to direct implicit guidance.

## Relationships

`contracts.RELATIONSHIPS` is the closed list (not all-to-all). Each has source,
destination, purpose, payload, ownership, differentiability, validity rule, cost
bound and a test (`RELATIONAL_CONTRACTS.json`, `FACULTY_INTERFACE_MATRIX.json`).

```
            orient.query ──────────► observe (HARP read, frozen keys/projection/codes)
            orient.route ──────────► observe          │
                 ▲                                    ▼ observe.evidence
   ERSA orientation h ── orient.guide ──► act ◄── decide (APRA anchored refinement, frozen)
     │   ▲                                ▲  ▲        │ decide.correct
     │   └──── observe.stimulate ─────────┼──┼────────┘ decide.continue / decide.query ─► observe (hop 2)
     │            (optional)              │  │
     ├─ orient.publish ──► register ── state.recall
     │   observe.publish ─►   ▲
     └─ geometry.condition, temporal.condition ──► act (read only)
                                   act = frozen tied Decode of z + integration
```

A position takes one plan: act directly (no retrieval, the neutral APRA latent),
one hop (retrieve and refine), or two (a second query built from the correction
and a second refinement). `max_hops = 2`. Publications go to the drone's
register, tagged with context revision, address epoch and weight generation; a
stale register reads as empty.

## Faculty substrates

One network per faculty: an RMS-normalized input interface per typed input
(the integration normalizes each of the five messages on its own, so one large
message cannot squash the others), projected to `width` (64), plus an embedding
of the relationship being computed, a residual block (dense SwiGLU of 128
hidden, or a sparse bank of 4 experts of 32 hidden with top-2 routing), and one
head per relationship. Every head starts at zero, except that the publication
gates start closed (bias −3), so an untrained substrate is exactly the frozen
tower's direct action (bit for bit, `q12_routers`). `hybrid` puts sparse banks
only at the listed faculties.

Payloads are bounded in APRA's form: the integration correction to at most
1×RMS(z), the evidence handed to APRA to 1×RMS(h), a stimulation to 1×RMS of the
input embedding. Without the bound the correction grew to hundreds of times |z|
in training (the frozen readout normalizes, so only direction matters and the
frozen decode block's share shrinks), after which learning all but stopped.

## Parameter freezing

- Trainable: `tower.relational.*` only. Everything else (ERSA, HARP, APRA,
  Decode, embeddings, geometry, temporal policy) is frozen.
- Frozen differentiable operations are used in the forward pass so gradients
  reach the interfaces that built their inputs; nothing wraps the tower in
  `no_grad` where a gradient is needed. The orientation is recomputed without a
  graph only when nothing trainable feeds it (with `observe.stimulate` it is
  differentiated step by step).
- Discrete operations are relaxed in training: the resident read becomes a
  softmax over the same candidate set; decisions become probabilities (or
  samples). Serving takes hard decisions through the real carrier read.
- `FrozenTrainer` hashes every frozen parameter and operator buffer before and
  after; `gradient_report` attributes gradients by faculty and relationship and
  lists any frozen parameter that received one.
- Session state (recurrent state, register, context) evolving is not a parameter
  mutation. Inference never mutates parameters.
- Training all tower parameters (`joint=True`) is a separately labelled arm, not
  the frozen result.

## Training

The evidence runs were produced by these commands, in this order (`--out` defaults to `evidence/R12/runs`;
`--cache` holds the pretrained-condition weights and the dense relational weights used by the benchmarks,
which stay local):

```bash
python -B tools/relational_experiments.py --study principal --workers 4
```

```bash
python -B tools/relational_experiments.py --study hybrid_sites,credit,economy,stimulation,without --workers 4 \
  --only sparse_,method_,fixed_,random_routes,oracle_,no_curriculum,cost_,stimulation,without_harp/random,without_apra/random,without_ersa_recurrence/random,without_geometry_temporal/random,without_ersa_recurrence/pretrained,without_register/pretrained
```

```bash
python -B tools/relational_experiments.py --study hybrid --hybrid-sites decide --workers 4
```

Post hoc, not part of any gate (the pretrained-condition cap probe and the stimulation replication with its
matched control):

```bash
python -B tools/relational_experiments.py --study posthoc_cap --only cap4/pretrained/seed40001 --workers 1
```

```bash
python -B tools/relational_experiments.py --study stimulation,stimulation_control --workers 5
```

```bash
python -B tools/r12_report.py
```

One run is one process with one thread and deterministic algorithms;
`--run '<config json>'` reproduces it. `TrainSpec` (in `relational/training.py`):
steps, learning rate, routing method (`expected`, `gumbel`, `reinforce`,
`value`), hop and write prices, entropy bonus, exploration floor, curriculum on
the number of resident keys, training mix, routes (`learned`, `value`, `oracle`,
`fixed`, `random`), oracle pages, held ablations, joint. Checkpoints are exact
resumes and refuse a tower whose frozen faculties differ.

Choices made on calibration seed 1, which is not an evaluation seed: retrieval,
two-hop and recall families are sampled more often (`fixtures.TRAIN_MIX`); the
key-count curriculum applies to `lookup` and `chain` only (with one resident key
the memory families could be answered by retrieving at the question mark, a
strategy that turns wrong with two keys and did not recover); plan weights have
an exploration floor of 0.2 annealed to 0.02 (without it routing collapsed to
never retrieving); learning rate 3e-3 (1e-2 did not learn retrieval).

Condition 2 (pretrained faculties) trains a core tower on the predecessor's
assays plus a key-separation term, seeds disjoint from the relational fixtures,
then freezes it (`relational/pretrain.py`). Those weights stay local.

## Ownership and sharing

| State | Owner | Shared across drones |
|---|---|---|
| frozen tower parameters | tower | yes, one copy |
| faculty substrates and routers | `tower.relational` | yes, one copy |
| recurrent state, orientation | drone | no |
| register (published results), 64 floats | drone | no |
| conditioned-geometry readout, pending stimulus | drone | no |
| pending proposal and pass intermediates | drone, one request | no (released at completion) |
| resident context blocks | segment pool | yes, private appends |
| counters | drone | no |

## Serving and swarm

`RelationalSession.prepare_relational()` returns an ordinary single-use ticket;
`deliberate()` and `observe_relational()` publish without a byte.
`RelationalSwarmRuntime` serves `act(drone, 'relational')`, `deliberate` and
`observe_relational`, batching `relational-orient`, `relational-hop` and
`relational-act` across drones at different depths; it equals each drone run alone
bit for bit (`q12_swarm`), because every matrix product is computed as a batched
product per item, for one drone as for many. The R11 runtime and policies are
unchanged.

# R13: relational state evolution

Everything R13 adds is behind `RelationalConfig.extension` (an `ExtensionConfig`,
`relational/extension.py`). Without it the substrate is R12's: same serialization,
parameters, arithmetic and training weights bit for bit (`q13_extension`).
Measured status: `evidence/R13/RESULTS.md`.

## Extension relationships

Declared like the R12 ones in `extension.SPECS`; the event topology with its OODA
classification is `evidence/R13/RELATIONAL_EVENT_TOPOLOGY.json`.

| Relationship | What it does |
|---|---|
| `orient.stimulate` | gated feedback of the orientation into the next recurrent input (capped as R12's `observe.stimulate`) |
| `orient.evolve` | applies the pending stimulation as a byte-free latent-input transition of the frozen recurrence, at most once per position |
| `orient.lookup`, `decide.lookup` | choose which operand to look up: the R12 learned query, a window span, the register operand, or (second hop) the retrieved value field |
| `orient.retain`, `observe.retain` | keep a window operand or a retrieved value in the operand register |
| `state.operand`, `state.copy` | interpret the retained operand, or copy a single-byte one into the decision latent |

An operand lookup is exact: the query page (namespace and operand) is encoded by
the frozen HARP page encoder, and the query is that key lifted through the
pseudo-inverse of the frozen query projection, so the unchanged read finds the
page with the same key bytes, for identities never seen in training. Operand
pages use a zero-padded key and value schema (`fixtures13`). Identities that are
anagrams within one 8-byte group share a key under the untrained encoder.
Evidence stimulation (`observe.stimulate`) is defined for the learned query only
and is rejected together with operand lookups.

## Internal state evolution

A transition is the frozen ERSA block applied to a latent payload: the protected
columns are untouched, the position does not advance, and no byte is ingested.
`RelationalSession.evolve()` (and the swarm's `evolve`) runs it between
commitments; if nobody calls it, it runs just before the next byte, giving the
same state bit for bit. A transition whose context revision, address epoch or
weight generation changed is dropped. `evolve(reflect=True)` additionally runs one
relational pass from the evolved orientation (retrieval, refinement, publication)
without a ticket or commit; reflection rounds are not trained. `reset_active()`
now discards the register and any pending stimulation (R12 kept them).

## Credit, calibration, bounded read

- `TrainSpec.credit='counterfactual'`: the register is recomputed with the
  publication at sampled positions forced on and off; the difference in later
  losses supervises the gate and the published value. Future targets are used in
  training only.
- `TrainSpec.calibration=('h', 'z')`: a fixed whitening of the orientation inputs
  of the interfaces, computed from the frozen faculties over unlabeled bytes of
  the training input distribution. Not learned, not a faculty change.
- `carrier.read_bounded`: ranks every same-cue candidate exactly up to a
  configured limit (64 in the incumbent `read`), and fails closed above it.

## Specialized execution

`RelationalSession(specialized=True)`, and the swarm unless `graph='eager'`, run
the relational kernels as TorchScript traces taken inside the per-item exact mode:
the same operators without the mode's Python dispatch, bit-identical to eager and
to each drone alone. Traces are rebuilt when the weight generation advances.

## R13 state and parameter ownership

With an extension, each drone holds, in addition to the R12 state above:

| State | Size | Written by | Dropped when |
|---|---|---|---|
| operand register (one identity) and its revision tags | 16 bytes | `orient.retain`, `observe.retain` | context revision, address epoch or weight generation changes; `reset_active()` |
| pending stimulus (evidence payload, feedback value, gate) | two 128-float payloads and a gate | `orient.stimulate`, `observe.stimulate` | applied to the next byte; `reset_active()` |
| pending internal transition (latent input) and its tags | 128 floats | `orient.evolve` | applied once; stale tags; `reset_active()` |
| position bookkeeping and the last evolved orientation | 128 floats and integers | internal evolution | `reset_active()` |

Shared, on the tower: the frozen parameters, `tower.relational`, and a bounded
cache (4096 entries) of lifted operand queries derived from frozen weights, keyed
by operand bytes and rebuilt when the weight generation advances.

Parameters per configuration (compact substrate; counted in
`evidence/R13/relational_parameter_ownership.json`):

| Configuration | Trainable | Frozen | Total |
|---|---|---|---|
| R12 compact (`dense_hidden=64`), the R13B substrate | 250,185 | 652,972 | 903,157 |
| with `orient.stimulate` | 258,634 | 652,972 | 911,606 |
| operand lookups (`orient.lookup`, `decide.lookup`) | 284,698 | 652,972 | 937,670 |
| temporal-credit operand retention (R13D) | 296,786 | 652,972 | 949,758 |

The frozen set is the same in every configuration. The only write to a frozen
parameter anywhere in R13 is the R13H geometry fixture, which sets a synthetic
temporal code before training on a labelled synthetic tower; it is not a
deployable configuration.

## Measuring what a relationship uses

Ablations are compared with the unablated run on the same held-out batches. `harp` zeroes the retrieved
code only: `observe.retain` and the value-field lookup read the selected page's bytes through its index, so a
configuration with retention keeps resident evidence under `harp`. To remove it, make the resident read
return no page (`tools/r13_no_evidence.py`); R13G's learned compositions fall to chance under it.

Composition with retention also serves below its soft-decision accuracy (R13G: recall-then-lookup .73
served, .96 soft): the relaxed gates and source choice do not commit cleanly.

## A known training/serving gap: `observe.stimulate` under a hop cost

The stimulus of `observe.stimulate` is weighted by the route: by its probability in
training, by the hard decision in serving. A continuous state update cannot be
enumerated over plans as a retrieval can, so when a hop cost holds the route
probability near zero the model can still use the stimulus by enlarging it, and
serving then drops it. At the R13 cost of 0.05 this happens: probability-weighted
accuracy stays high while serving accuracy collapses (`evidence/R13/RESULTS.md`, R13C).
R12 trained the arm at cost 0, where the route saturates and the two agree.
`orient.stimulate` has its own gate, with no cost on it in the R13 arms, and showed
no such gap. Until the weighting is changed, do not combine `observe.stimulate`
with a hop cost.

## Reproducing R13

References with the R12 code (run in a worktree of commit `fe77088`; give `--out` a new
directory so the committed R12 evidence is not overwritten):

```bash
python -B tools/relational_experiments.py --study principal --only dense_small/random,dense/random --out /tmp/r13-reference --workers 4
```

```bash
python -B tools/relational_experiments.py --study economy --only cost_0.03/random --out /tmp/r13-reference --workers 4
```

```bash
python -B tools/relational_experiments.py --study stimulation --out /tmp/r13-reference --workers 4
```

R13 studies, in this order (`--cache` keeps trained weights locally; `credit_baseline`
and the benchmarks load weights that earlier studies saved there):

```bash
python -B tools/r13_experiments.py --study economy_calibration,economy --cache CACHE --workers 4
```

```bash
python -B tools/r13_experiments.py --cost 0.05 --study economy_selected,stimulation,credit,credit_baseline,retrieval,compatibility --cache CACHE --workers 4
```

```bash
python -B tools/r13_experiments.py --cost 0.05 --study composition,stimulation_followup --cache CACHE --workers 4
```

```bash
python -B tools/r13_diagnostics.py --cache CACHE
```

```bash
python -B tools/r13_novel_keys.py --cache CACHE
```

```bash
python -B tools/r13_baselines.py --cache CACHE
```

```bash
python -B tools/r13_holdouts.py --cache CACHE
```

```bash
python -B tools/r13_profile.py --weights CACHE/compact_cost_0.05-40001.pt --operand-weights CACHE/retrieval_operand-40001.pt
```

```bash
python -B tools/r13_swarm.py --weights CACHE/compact_cost_0.05-40001.pt
```

```bash
python -B tools/r13_report.py
```

The calibration (seed 1) selects the hop cost by the predeclared rule; `--cost 0.05` is
the value it selected on the R13 host. `composition` takes `--no-compose-stimulation`
to drop `orient.stimulate`; the R13 run kept it (see `evidence/R13/FINDINGS.md`, R13G).
`stimulation_followup` is post hoc and belongs to no gate. `r13_baselines.py` measures
the unablated reference of each finished run on the two held-out batches its ablations
used (evaluation only; new studies record it themselves). `r13_holdouts.py` evaluates the
saved composition weights on never-trained `register_chain` and on doubled horizons.

# R14: explicit memory control and integration

Everything R14 adds is opt-in; without it configurations, arithmetic and R12/R13 weights are unchanged bit for bit.
Measured status: `evidence/R14/RESULTS.md`.

- **Explicit ERSA memory** (`RelationalConfig.memory`, `MemoryConfig`): typed read, write and erase operations on a
  partition of the drone's own ERSA state, through the conserved delta rule. See `MEMORY_CONTROL.md`; contracts and
  relationships are in `evidence/R14/ERSA_CONTROL_CONTRACTS.json`.
- **Second-hop successors** (`RelationalConfig.second_hop`: `'message'`, `'from_neutral'`, `'content'`): a separate
  second correction message, a second refinement anchored on the neutral latent, or auxiliary supervision of the
  second page's content. `TrainSpec.hop2_page_weight` supervises the second query's page (training only, annealed).
- **Verified operand identity** (`ExtensionConfig.verify_top_k`): the exact key bytes among the top ranked pages,
  for identities the order-blind page encoding cannot separate. The HARP page encoding is unchanged.
- **Route commitment** (`TrainSpec.route_commitment`: `'st'`, `'annealed'`) and **stimulus commitment**
  (`TrainSpec.stimulus_commitment`: `'soft'`, `'st'`, `'annealed'`, `'st_bounded'`): training alternatives for the
  soft-to-hard gaps; serving is unchanged. Use `'st_bounded'` (the gate follows the stimulus cap) for hard
  stimulation: the plain `'st'` gradient diverges (`evidence/R14/stimulation_gradients.json`).
- **Bounded interface calibration** (`RelationalConfig.interface_calibration='bounded'`): a learned, bounded
  shift and scale of each faculty interface input, for pretrained frozen faculties (R14I).
- **Retrieved values** (`MemoryConfig.value_retrieval`, `MemorySpec.price_value_retrieval`): the memory controller
  may write a retrieved page's value byte; the two options remove that source or price it like a route hop.
- **Training stages** (`MemorySpec.stages`): a schedule of family mixes, from isolated operations to mixed
  trajectories (training only; serving never follows a plan from it).

## R14 state and parameter ownership

The memory controller (`tower.relational.memory`) is shared by all drones; it reads the orientation through the
orientation faculty with constant weights. Each drone holds its explicit content inside its own ERSA state (no new
matrix), revision counters, the pending read estimate (512 bytes) and, under the override policy, a four-value
protect gate. Parameter counts per arm are in `evidence/R14/PARAMETER_OWNERSHIP.json`; the principal trains
265,050 parameters (R13 compact: 250,185; budget 275,203).

## Reproducing R14

`evidence/R14/REPRODUCTION_COMMANDS.md`.
