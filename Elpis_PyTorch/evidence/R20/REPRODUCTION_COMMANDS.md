# R20 reproduction

Environment: `environment/setup_env.sh VENV` (Python 3.11, torch 2.8.0). One thread per process; CPU only.
`R13` holds the selected R13 checkpoints (`compact_cost_0.05-SEED.pt`, `tools/r13_experiments.py`); `R19` holds the
R19 confirmation checkpoints `base-SEED.pt` (`tools/r19_experiments.py train`), seeds 40001, 7, 123. Every directory
below lives outside the repository.

```bash
python -B tools/r20_experiments.py coverage --seed SEED --cache R19 --r13 R13 --population screen --rows 32 --out W/coverage/screen-SEED.json
python -B tools/r20_experiments.py overfit --seed 40001 --r13 R13 --warm R19 --families equal,three,accum --out W/overfit/group1.json
```

Screening (seed 40001; arms in `dispatch/r20/config.py`), then development-split scores:

```bash
python -B tools/r20_experiments.py train --seed 40001 --arm ARM --cache W/screen --r13 R13 --warm R19 --scale 0.4
python -B tools/r20_experiments.py evaluate --seed 40001 --arm ARM --cache W/screen --r13 R13 --suite screen
python -B tools/r20_assays.py --arm ARM --seed 40001 --cache W/screen --r13 R13 --split dev --only families --out W/screen_eval/ARM-assay.json
```

Confirmation (selected `act_compute`; `conditioned_reads` on seed 40001 for the §16 allocation comparison):

```bash
python -B tools/r20_experiments.py train --seed SEED --arm act_compute --cache W/confirm --r13 R13 --warm R19
python -B tools/r20_experiments.py train --seed SEED --arm act_compute --cache W/confirm --r13 R13 --warm R19 --plan counted --init W/confirm/act_compute-SEED.pt --tag act_computec16
python -B tools/r20_experiments.py train --seed 40001 --arm act_compute --cache W/confirm --r13 R13 --fresh --scale 2.0 --tag act_computefresh
```

Consolidation (Amendment 3), appended to every confirmed checkpoint, then regime C from it; adopted on the development
split (`CONSOLIDATION_ADOPTION.json`):

```bash
python -B tools/r20_experiments.py train --seed SEED --arm act_compute --cache W/confirm --r13 R13 --warm R19 --plan rehearsal --init W/confirm/act_compute-SEED.pt --tag act_compute_s8
python -B tools/r20_experiments.py train --seed SEED --arm act_compute --cache W/confirm --r13 R13 --warm R19 --plan counted --init W/confirm/act_compute_s8-SEED.pt --tag act_compute_s8c16
python -B tools/r20_experiments.py train --seed 40001 --arm conditioned_reads --cache W/confirm --r13 R13 --warm R19 --plan rehearsal --init W/confirm/conditioned_reads-40001.pt --tag conditioned_reads_s8
python -B tools/r20_experiments.py train --seed 40001 --arm act_compute --cache W/confirm --r13 R13 --warm R19 --plan rehearsal --init W/confirm/act_computefresh-40001.pt --tag act_compute_s8fresh
```

Evaluation, for each seed (R19 rows use `--arm r19 --cache R19`). The reported test results use the consolidated
checkpoints: the same commands with `--arm act_compute_s8` (`act_compute_s8c16` for counted depth):

```bash
python -B tools/r20_assays.py --arm act_compute --seed SEED --cache W/confirm --r13 R13 --suite full --out W/records/act_compute-SEED-test-full.json
python -B tools/r20_assays.py --arm act_compute --seed SEED --cache W/confirm --r13 R13 --suite sealed --out W/records/act_compute-SEED-sealed-sealed.json
python -B tools/r20_assays.py --arm act_compute --seed SEED --cache W/confirm --r13 R13 --split test --rows 128 --out W/assays/act_compute-SEED-test.json
python -B tools/r20_assays.py --arm act_compute --seed SEED --cache W/confirm --r13 R13 --split sealed --rows 128 --out W/assays/act_compute-SEED-sealed.json
python -B tools/r20_assays.py --arm act_computec16 --seed SEED --cache W/confirm --r13 R13 --split test --rows 128 --only counted --out W/assays/act_computec16-SEED-test.json
python -B tools/r20_assays.py --arm act_compute --seed SEED --cache W/confirm --r13 R13 --localize --out W/localize/act_compute-SEED.json
python -B tools/r20_assays.py --arm act_compute --seed SEED --cache W/confirm --r13 R13 --interventions --rows 48 --out W/interventions/act_compute-SEED.json
python -B tools/r20_assays.py --arm act_compute --seed SEED --cache W/confirm --r13 R13 --legacy --rows 32 --out W/legacy/act_compute-SEED.json
python -B tools/r20_assays.py --arm act_compute --seed 40001 --cache W/confirm --r13 R13 --traces --out W/traces/act_compute-40001.json
```

Analyses, runtime (alone on an idle machine) and assembly (the R18 confirmation records `R18` come from
`tools/r18_experiments.py`):

```bash
python -B tools/r20_audit.py collisions --r13 R13 --out W/audit/collisions.json
python -B tools/r20_audit.py representability --seed SEED --cache R19 --r13 R13 --out W/audit/representability-SEED.json
python -B tools/r20_state.py --arm r19 --seed 40001 --cache R19 --r13 R13 --out W/state/r19-40001.json
python -B tools/r20_state.py --arm act_compute_s8 --seed SEED --cache W/confirm --r13 R13 --out W/state/act_compute_s8-SEED.json
python -B tools/r20_params.py --arm act_compute_s8 --seed 40001 --cache W/confirm --r13 R13 --out W/params/act_compute_s8-40001.json
python -B tools/r20_runtime.py --seed 40001 --tag act_compute_s8 --cache W/confirm --r19 R19 --r13 R13 --out W/runtime.json
python -B tools/r20_evidence.py --work W --r18 R18 --tag act_compute_s8 --out evidence/R20
```

Qualification:

```bash
python -B qualification/run_ci.py --validate
python -B qualification/run_ci.py --profile fast --evidence OUTSIDE
python -B qualification/run_ci.py --profile regression --evidence OUTSIDE
```
