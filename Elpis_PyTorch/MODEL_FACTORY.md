# Model factory and parameter-budget planner (R21)

## One factory

```python
from elpis_unified.scale.factory import build_elpis

model = build_elpis(target_parameters='500M')                    # any target
model = build_elpis(preset='elpis-1b', native_checkpoint=path)   # preset with trained frozen reference
model = build_elpis(preset='elpis-4b', device='meta')            # inventory and counts without storage
model.trainable(); model.inventory(); model.manifest()
```

Presets: `elpis-200m` (200,000,000), `elpis-500m`, `elpis-1b`, `elpis-4b`, and `elpis-dev` (dense R20 interface with
one specialist per bank, for CPU qualification).

## Planner

`plan_architecture(target_parameters, allocation_policy='balanced_native', hardware_profile=None,
active_parameter_budget=None, trainable_only=False, experts_per_event=None, context_length=None, context_layers=None,
overrides=None, limits=None)`

Independent budgets: total (default) or trainable-only parameters; active parameters per event (default: 20M / 35M /
60M / 150M at 200M / 500M / 1B / 4B, interpolated); the always-active share (40% of the active budget); experts per
event (default 2, chosen over 1 by the development comparison in `evidence/R21/ROUTING.json`; or per faculty, e.g.
`{'observe': 1}`); the context length and depth.

Deterministic algorithm:

1. widest SI interface and 2-block stack whose always-active size fits its share;
2. one expert sized from the remaining active budget (SwiGLU ratio about 4), shrunk until each bank holds at least 16
   specialists at preset sizes (more beyond 1B) — capacity goes into specialization before width;
3. the remaining total budget becomes experts, split by policy, within per-bank `min`/`max` limits;
4. expert widths and counts are trimmed until the total lands within 0.5% (1% at worst).

Nothing is padded: every counted tensor belongs to a module that executes when routed to. An infeasible request raises
`PlanError` with the arithmetic (a 1M total cannot hold the 903,157 frozen parameters plus the smallest interface).

Policies (share of expert capacity, not experimentally optimized):

| policy | si | observe | orient | decide | act |
|---|---|---|---|---|---|
| balanced_native | 0.20 | 0.25 | 0.15 | 0.30 | 0.10 |
| retrieval_heavy | 0.15 | 0.40 | 0.15 | 0.22 | 0.08 |
| reasoning_heavy | 0.28 | 0.18 | 0.12 | 0.34 | 0.08 |
| memory_heavy | 0.18 | 0.20 | 0.34 | 0.20 | 0.08 |

A custom allocation is a mapping (or a file for the command line):
`{"allocation": {"si": 0.2, "observe": 0.25, "orient": 0.15, "decide": 0.3, "act": 0.1}}`.

## Resolved presets

| preset | total (error) | width | experts si/obs/ori/dec/act | hidden | context (bytes, layers, experts) |
|---|---|---|---|---|---|
| 200m | 200,086,988 (+0.044%) | 512 | 23/43/25/51/17 | ~1,120 | 64, 1, 11 |
| 500m | 499,927,708 (-0.015%) | 640 | 21/40/24/48/16 | ~1,920 | 128, 2, 5 |
| 1b | 999,750,332 (-0.025%) | 896 | 23/44/26/52/17 | ~2,570 | 128, 2, 5 |
| 4b | 4,000,096,588 (+0.0024%) | 1536 | 43/81/48/97/32 | ~3,890 | 256, 2, 10 |

Exact geometry, ownership counts and active-parameter scenarios: `evidence/R21/PRESETS.json`
(`tools/r21_presets.py`). Counts are checked three ways: analytical = meta build = real build (small sizes in q21).

## Manifest

`Elpis.manifest()` records format and planner version, commit, target, frozen/trainable/total counts, per-owner
counts, the full configuration, seed, the digest of the frozen values and the plan.
