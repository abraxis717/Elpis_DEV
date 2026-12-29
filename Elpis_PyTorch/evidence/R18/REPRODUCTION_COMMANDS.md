# R18 reproduction commands

Run from `Elpis_PyTorch/`. CPU only; Python 3.11, torch 2.8.0 (`environment/setup_env.sh`). Checkpoints, run
records and receipts are written outside Git.

```bash
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
```

```bash
R13=dir/with/compact_cost_0.05-SEED.pt    # R13 compact checkpoints, seeds 1 7 123 40001 (evidence/R13)
BASE=dir/with/parent-SEED.pt              # R17 runs: parent-1 at scale 0.5, parent-{40001,7,123} at scale 1.0,
                                          # and factored_nocounter likewise (evidence/R17/REPRODUCTION_COMMANDS.md)
C=dir/for/r18/screen                      # seed 1 screens
F=dir/for/r18/confirm                     # confirmation runs
Q=dir/for/qualification/receipts
```

## Audit and identity study

`PARENT_STAGES` holds the parent's per-stage checkpoints (`parent-1-STAGE.pt`).

```bash
python -B tools/r18_audit.py --r13 $R13 --parent-dir PARENT_STAGES --out evidence/R18 --seed 1
```

```bash
python -B tools/r18_identity.py --r13 $R13 --base $BASE/parent-1.pt --seed 1 --out evidence/R18/IDENTITY_STUDY.json
```

## Screens (seed 1, development split)

A queue line is `ARM SEED SCALE STEPS`. Trained arms use `ARM 1 0.5 run,screen`; `parent`, `factored` and
`r13_direct` use `ARM 1 0.5 screen`. Arm names are in `evidence/R18/PLAN.json`.

```bash
python -B tools/r18_experiments.py queue --queue screen_queue.txt --cache $C --r13 $R13 --base $BASE --jobs 4
```

```bash
python -B tools/r18_summarize.py screen --cache $C --out evidence/R18/SCREEN.json --markdown evidence/R18/SCREEN.md
```

## Confirmation (seeds 40001, 7, 123)

One line per seed for each of `ct`, `combined`, `si_gru`, `suff`, `si_dest`, `dense_matched`, `compute_matched`,
`identity` and `scratch_combined` (`ARM SEED 1.0 run,full,sealed,interventions`), `parent SEED 1.0 full,sealed`,
`factored SEED 1.0 full,sealed` and `r13_direct SEED 1.0 full`.

```bash
python -B tools/r18_experiments.py queue --queue confirm_queue.txt --cache $F --r13 $R13 --base $BASE --jobs 4
```

## Qualification receipts, tables and gates

```bash
python -B qualification/run_all.py --only q16_native q18_si --evidence $Q
```

```bash
cp $Q/R16/q16_native.json $Q/R18/q18_si.json $Q/    # r18_gates reads both from one directory
```

```bash
ARMS=ct,combined,si_gru,suff,si_dest,identity,dense_matched,compute_matched,scratch_combined
OTHERS=parent,factored,r13_direct,combined,si_gru,suff,si_dest,identity,dense_matched,compute_matched,scratch_combined
```

```bash
python -B tools/r18_summarize.py confirm --cache $F --arms $OTHERS --reference ct \
  --out evidence/R18/CONFIRMATION.json --markdown evidence/R18/CONFIRMATION.md
```

```bash
python -B tools/r18_summarize.py confirm --cache $F --arms ct,factored,scratch_combined,combined,identity --reference parent \
  --out evidence/R18/CONFIRMATION_VS_PARENT.json --markdown evidence/R18/CONFIRMATION_VS_PARENT.md
```

```bash
python -B tools/r18_gates.py --cache $F --r13 $R13 --base $BASE --arms $ARMS --qualification $Q --out evidence/R18
```

```bash
python -B tools/r18_report.py retention --confirm $F --screen $C --base $BASE --out evidence/R18/RETENTION_MATRIX.json
```

```bash
python -B tools/r18_report.py generalization --confirm $F --identity evidence/R18/IDENTITY_STUDY.json \
  --out evidence/R18/GENERALIZATION.json
```

```bash
python -B tools/r18_report.py refine --cache $F --r13 $R13 --base $BASE --out evidence/R18/REFINEMENT.json
```

```bash
python -B tools/r18_report.py ablations --cache $C --r13 $R13 --base $BASE --out evidence/R18/ABLATIONS.json
```

## Structural evidence

```bash
for c in ownership eligibility isolation lifetimes capacity; do
  python -B tools/r18_evidence.py $c --r13 $R13 --base $BASE --out evidence/R18
done
```

```bash
python -B tools/r18_evidence.py attention si_dest 40001 --cache $F --r13 $R13 --base $BASE --out evidence/R18
```

## Latency, memory and parity (idle machine)

```bash
python -B tools/r18_runtime.py matrix off,inactive:combined,active:combined,trained:combined,trained:identity 40001 \
  --cache $F --r13 $R13 --base $BASE --out RUNTIME_DIR
```

```bash
python -B tools/r18_runtime.py report RUNTIME_DIR --out evidence/R18/LATENCY.json
```

```bash
python -B tools/r18_report.py runtime --latency evidence/R18/LATENCY.json --out evidence/R18
```

## Repository qualification

```bash
python -B qualification/run_ci.py --profile fast
```

```bash
python -B qualification/run_ci.py --profile regression
```

```bash
python -B qualification/run_ci.py --profile experimental   # ends red on the two inherited R6 expert cells
```

```bash
python -B qualification/run_ci.py --validate
```
