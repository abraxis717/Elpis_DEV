# Elpis PyTorch

One jointly trainable PyTorch Tower over the established Elpis lineages: HARP
(Observe), ERSA (Orient), APRA (Decide) and Decode (Act), with resident context,
dependency-driven OODA execution, Sophontic geometry, TBCC/TEMP modulation and a
shared routed expert substrate.

**Not production-qualified.** All qualification is CPU-only on deterministic
synthetic fixtures with freshly initialized weights. No GPU execution, no
historical checkpoint parity and no generalization claim.

Programme state: `DEV_STATE.json`. Receipts: `SEND_BACK.md` (R0–R9),
`evidence/R10/SEND_BACK_R10.md` (swarm runtime) and
`evidence/R11/SEND_BACK_R11.md` (persistent swarm memory and hot paths).
Remaining work: `CONTINUATION.md`. Process rules: `DEV_PROTOCOL.md`.

## Canonical entry point

```python
import torch
from elpis_unified import TowerConfig, UnifiedTower, TowerSession

tower = UnifiedTower(TowerConfig.full()).eval().requires_grad_(False)
tower.authority.capture()                                  # bind sessions to these weights
logits, _, state = tower(torch.tensor([list(b'hello')]))   # [1, 5, 256]
```

`UnifiedTower` is one `torch.nn.Module` with one parameter hierarchy.
`TowerSession` runs the OODA dependency graph over it with exactly-once
commitment. `TowerConfig.full()` adds evidence recurrence and lexical fusion;
experts are added with `TowerConfig(experts=ExpertConfig(sites=...))`.

## Swarm runtime (many drones, one tower)

```python
from elpis_unified.swarm import SwarmRuntime

runtime = SwarmRuntime(tower)                              # the sealed tower above
a = runtime.create(pages, prefix)                          # one drone: its own context and state
request = runtime.act(a)
runtime.run([request])
byte, logits, route = request.result()
```

Batched execution is bit-identical to each drone running alone in its own
`TowerSession` with the corrected resident carrier (`evidence/R11/seal_correction.json`).
Interface, ownership, scheduling and limits: `SWARM.md`; context storage:
`CONTEXT_STORAGE.md`. Measured figures: `evidence/R11/RESULTS.md`
(R10: `evidence/R10/RESULTS.md`).

## Install

Python 3.11 and PyTorch 2.8 (`environment/README.md`):

```bash
environment/setup_env.sh
```

```bash
source .venv/bin/activate
```

Or, into an existing environment with `torch>=2.8` and `numpy`:

```bash
pip install -e .
```

## Run

| Purpose | Command |
|---|---|
| Fresh initialization | `python -B examples/fresh_init.py` |
| Session (admit, direct, adaptive, observe, recurrent) | `python -B examples/session_demo.py` |
| Save, strict reload, trainer resume | `python -B examples/checkpoint_demo.py` |
| Reduced-scale training | `python -B tools/train.py --task temporal --steps 100 --out reports/runs/temporal` |
| Continue that run | same command with `--resume` and a larger `--steps` (the total, not extra steps) |
| Qualification (about 30 minutes; `--only`, `--phase`) | `python -B qualification/run_all.py` |
| Profiling | `python -B tools/benchmark.py` |
| Parameter inventory | `python tools/inventory.py --full --experts` |
| Dependency graph | `python tools/dependency_graph.py` |
| Swarm qualification | `python -B qualification/suites/q10_swarm.py`, `q10_device.py` and the `q11_*` suites |
| R10 swarm benchmark (about 40 minutes) | `python -B tools/swarm_benchmark.py`, then `python -B tools/swarm_report.py` |
| R11 studies (about 1.5 hours) | see `SWARM.md`, then `python -B tools/r11_report.py` |
| Execution-variant study | `python -B tools/kernel_study.py` |
| Ownership and sharing | `python -B tools/runtime_ownership.py --runtime swarm`, `python -B tools/component_sharing.py` |
| Accelerator entry points (BLOCKED without CUDA) | `python -B tools/device_entry.py` |
| TEMP native differential oracle | `python tools/build_native_oracle.py` |

Never commit checkpoints or run outputs (`reports/` is ignored by git).

### Checkpoints

- Unified: `save_tower(tower, path)` and `load_tower(path)` (strict; the
  configuration and a tensor digest travel with the weights; `weights_only=True`).
- Training: `Trainer.save` / `Trainer.load` (model, optimizers, step).
- Pinned predecessor OODA core:
  `elpis_unified.checkpoint.load_ooda_core(tower, root)`. It needs the
  unpublished weights and fails closed without them. A fresh tower is never a
  substitute.

## Relational substrate (frozen faculties)

```python
from elpis_unified import TowerConfig, UnifiedTower
from elpis_unified.relational import RelationalConfig, RelationalSession

tower = UnifiedTower(TowerConfig(relational=RelationalConfig())).eval().requires_grad_(False)
session = RelationalSession(tower)
session.admit_initial(pages, prefix)
ticket, logits, report = session.prepare_relational()   # act, retrieve once or twice, then decode
```

Faculty-specific interfaces and routers learn which relationship between the
frozen faculties to use; untrained, they are exactly the direct action. Training
(`tools/relational_experiments.py`), relationships, freezing and ownership:
`RELATIONAL.md`; measured results and failed gates: `evidence/R12/RESULTS.md`.

## What is canonical

| Class | Paths | Rule |
|---|---|---|
| Canonical implementation | `src/elpis_unified/` (swarm runtime: `swarm/`) | the only place new behavior goes |
| Conserved dependencies, imported by it | `Tower/src/elpis_tower`, `OODA/src/elpis_ooda`, `OODA/Hermes/src/ooda_dev` | not modified (checked byte for byte by q0) |
| Compatibility adapters | `UnifiedTower` subclasses `ooda_dev.OODAModel`; `TowerSession` subclasses `ooda_dev.OODASession` and drives its arithmetic through `_CoreView` / `_BackboneView`; `elpis_unified.checkpoint.load_ooda_core` | keep predecessor contracts over one parameter set |
| Historical reference | `UCB/`, `src/elpis_torch/`, `reference/` | read and compared against; never imported as the Tower |
| Experimental | expert substrate (contribution gate failed); `batched_admission=True` (opt-in); `PackedBank.grouped_dispatch` (off, no CPU gain); traced inference plan (`specialized=True`) | not part of the default path |

## Component status

| Component | Status | What is shown | Evidence |
|---|---|---|---|
| HARP | session qualified | resident context admitted once; retrieval used under training with 4 keys, at chance with 16 | R3, R7 |
| ERSA | qualified | gradients, chunked and stepwise parity | R4 |
| APRA | qualified | only path for retrieved evidence into byte logits; refinement learned in 1 of 2 seeds; not needed for the local byte task | R4, R7 |
| Decode | qualified | tied readout, exactly-once commitment | R3 |
| OODA | qualified | dependency-driven scheduling, revisions, rejection accounting; W5C4D4 historical counts blocked | R3 |
| Sophontic | successor qualified | operator regression, protected-coordinate retention | R5 |
| TBCC | coupling qualified | geometry conditioning changes outputs causally; no admission gate | R5 |
| TEMP | successor qualified | differential parity with the native oracle built from reference sources | R5 |
| Chronos | blocked | bounded publication slot works with a stand-in; no live forecaster | R5 |
| Expert bank / MoE | mechanism qualified, contribution failed (HOLD) | shared bank, routing, neutrality, bounds; under 5% held-out gain in 3 of 4 cells; no consistent gain in mixed training | R6, R7 |
| Training | harness qualified | deterministic, resumable, ablations on synthetic assays | R4, R7 |
| Performance | profiled on CPU | see `evidence/R8/` (single session) and `evidence/R10/RESULTS.md`, `evidence/R11/RESULTS.md` (swarm); no hardware qualification | R8, R10, R11 |

## External dependencies

None is needed for import, fresh initialization, structural execution or
training. Unpublished assets are declared with their SHA-256 pins in
`elpis_unified.assets` (inventory: `evidence/R1/asset_inventory.json`):

- checkpoint reproduction: OODA R4A/R4C core weights, HARP prefix8 weights;
- numerical parity: Chronos3 model, configuration and native source; original
  Sophontic operator authority;
- full qualification: additionally the SciFact corpus and the historical TEMP
  binding fixture.

## Inventories

- Parameter ownership: `evidence/R9/parameter_inventory_*.json`
- Runtime ownership per drone: `evidence/R11/RUNTIME_OWNERSHIP.json` (R10: `evidence/R10/`)
- Component sharing: `evidence/R11/COMPONENT_SHARING_MATRIX.json` (R10: `evidence/R10/`)
- Package and module dependencies: `evidence/R1/dependency_graph.json`
- External assets: `evidence/R1/asset_inventory.json`
