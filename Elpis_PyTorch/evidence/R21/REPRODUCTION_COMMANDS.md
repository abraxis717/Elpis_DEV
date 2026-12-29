# R21 reproduction commands

From `Elpis_PyTorch/` with the project installed (`environment/setup_env.sh`). Weights are never committed: keep
`R13/`, `R19/` and `R20/` checkpoint directories outside the repository. One CPU thread per process
(`OMP_NUM_THREADS=1`).

## Mechanics

```bash
python -B qualification/run_ci.py --profile fast --evidence /tmp/r21-ci
python -B qualification/run_ci.py --profile regression --evidence /tmp/r21-regression
```

## Presets, latency, APRA

```bash
python -B tools/r21_presets.py --out evidence/R21/PRESETS.json
python -B tools/r21_perf.py --out evidence/R21/PERFORMANCE.json --bytes 60 --models dev,5M,elpis-200m,elpis-500m
python -B tools/r21_packing.py --out evidence/R21/PACKING.json
PYTHONPATH=tools python -B tools/r21_traces.py --out evidence/R21/EXPERT_TRACES.json
python -B tools/r21_coverage.py --out evidence/R21/COVERAGE.json
# SMOKE_200M.json: ./train_elpis_200m.sh --device cpu --hardware cpu --dataset DOCS --output-dir OUT --steps-scale 0.001 \
#     --microbatch 2 --length 32 --seed 7 --keep 1 --max-steps 10, then the same with --resume instead of --max-steps
for s in 200m 500m 1b 4b; do ./train_elpis_$s.sh --plan-only --hardware ouroboros --dataset DOCS --output-dir OUT/$s; ./train_elpis_$s.sh --dry-run --hardware ouroboros --dataset DOCS --output-dir OUT/$s; done   # SCRIPTS.json; 4b --dry-run exits 2
python -B tools/r21_apra_audit.py --out evidence/R21/APRA_AUDIT.json
```

## Routing default (development seeds 40001 and 123; R13 and the R20 candidate checkpoints)

```bash
python -B tools/r21_routing.py --seed S --top 1 --cache OUT --r13 R13 --init R20DEV/act_compute_s8-S.pt
python -B tools/r21_routing.py --seed S --top 2 --cache OUT --r13 R13 --init R20DEV/act_compute_s8-S.pt
```

## R20 on new seeds (R21A; R19 and R20 trees unmodified)

Per seed in `1009 2027 3001`: R13 compact reference (hop cost 0.05, `tools/r13_experiments.py`, as
`scale/native.py` does), then

```bash
python -B tools/r19_experiments.py train --seed S --scale 1.3 --cache R19 --r13 R13
python -B tools/r20_experiments.py train --seed S --arm act_compute --cache R20 --r13 R13 --warm R19
python -B tools/r20_experiments.py train --seed S --arm act_compute --cache R20 --r13 R13 --warm R19 \
    --plan rehearsal --init R20/act_compute-S.pt --tag act_compute_s8
python -B tools/r20_experiments.py train --seed S --arm act_compute --cache R20 --r13 R13 --warm R19 \
    --plan counted --init R20/act_compute_s8-S.pt --tag act_compute_s8c16
```

Evaluation (`tools/r20_assays.py --r13 R13`, then `tools/r21_report.py`):

```bash
python -B tools/r20_assays.py --r13 R13 --arm act_compute_s8 --seed S --cache R20 --suite full \
    --out E/records/act_compute_s8-S-test-full.json
python -B tools/r20_assays.py --r13 R13 --arm r19 --seed S --cache R19 --suite full --out R19/r19-S-test-full.json
python -B tools/r19_experiments.py evaluate --r13 R13 --cache R19 --seed S --suite full
python -B tools/r20_assays.py --r13 R13 --arm act_compute_s8 --seed S --cache R20 --suite sealed \
    --out E/records/act_compute_s8-S-sealed-sealed.json
python -B tools/r19_experiments.py evaluate --r13 R13 --cache R19 --seed S --suite sealed
python -B tools/r20_assays.py --r13 R13 --arm act_compute_s8 --seed S --cache R20 --split test --rows 128 \
    --out E/assays/act_compute_s8-S-test.json
python -B tools/r20_assays.py --r13 R13 --arm r19 --seed S --cache R19 --split test --rows 128 \
    --out E/assays/r19-S-test.json
python -B tools/r20_assays.py --r13 R13 --arm act_compute_s8 --seed S --cache R20 --split sealed --rows 128 \
    --out E/assays/act_compute_s8-S-sealed.json
python -B tools/r20_assays.py --r13 R13 --arm act_compute_s8c16 --seed S --cache R20 --split test --rows 128 \
    --only counted --out E/assays/act_compute_s8c16-S-test.json
python -B tools/r20_assays.py --r13 R13 --arm act_compute_s8 --seed S --cache R20 --interventions --rows 48 \
    --out E/interventions/act_compute_s8-S.json
python -B tools/r21_report.py --seeds 1009,2027,3001 --records E/records --r19 R19 --assays E/assays \
    --interventions E/interventions --out evidence/R21/BLIND_CONFIRMATION.json
```

## Development audits and screens (seeds 40001, 7, 123; development split only)

```bash
python -B tools/r21_chain_audit.py --seed S --cache R20DEV --r13 R13 --out FILE
python -B tools/r21_spell_audit.py --seed S --cache R20DEV --r13 R13 --out FILE
python -B tools/r21_train.py --seed S --cache ARM --r13 R13 --warm R19DIR --redraw 0.5            # identity redraw
python -B tools/r21_train.py --seed S --cache ARM --r13 R13 --warm R19DIR --redraw 0 --register --lookahead
python -B tools/r21_train.py --seed S --cache ARM --r13 R13 --warm R19DIR --redraw 0 --init R20DEV/act_compute_s8-S.pt
python -B tools/r20_assays.py --r13 R13 --arm TAG --seed S --cache ARM --suite screen --out D/TAG-S-screen.json
python -B tools/r20_assays.py --r13 R13 --arm TAG --seed S --cache ARM --split dev --rows 128 --out D/TAG-S-dev.json
python -B tools/r21_screening.py --records D --out evidence/R21/SCREENING.json TAG:S ...
```

The embedding-lookahead screen (`act_r21rl`) ran the lookahead as first committed (a linear read of the next payload
byte, commit `ca0a8ba`); the presence flag replaced it afterwards.
