# R17 reproduction commands

Run from `Elpis_PyTorch/`. CPU only; Python 3.11, torch 2.8.0 (`environment/setup_env.sh`).

```bash
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
R13=dir/with/compact_cost_0.05-SEED.pt   # R13 compact checkpoints, seeds 1 7 123 40001 (evidence/R13)
R16=dir/for/r16                          # R16 checkpoints (evidence/R16/REPRODUCTION_COMMANDS.md)
C=dir/for/r17                            # R17 checkpoints and records, outside Git
```

The R16 reference checkpoints come from `34f3e2c`; `r16parent-1.pt` is its `c_all2` for seed 1 at scale 0.5, copied
into `$C` under that name. Every R17 arm, the parent included, trains on the R17 code.

## Audit of the R16 failures (section B)

```bash
for s in split depth works causal utility; do
  python -B tools/r17_audit.py $s --cache $R16 --r13 $R13 --out evidence/R17/audits/audit_$s.json
done
```

## Upstream operator parity

```bash
python -I -B tools/r17_upstream.py --out evidence/R17/UPSTREAM_PARITY.json --pinned dir/of/pinned/checkout
```

## Training, screens, full schedules

Arms and their options are in `PLAN.json`. A queue file holds one `ARM SEED SCALE STEPS` per line:

```bash
python -B tools/r17_experiments.py queue --queue QUEUE.txt --cache $C --r13 $R13 --jobs 4
```

- Screens: `ARM 1 0.5 run,screen` for every arm (`parent` also `probe:pick3,probe:switchq`; `r16parent 1 0.5 screen`).
- Full: `ARM SEED 1.0 run,full,sealed` for seeds 40001, 7, 123, arms `parent`, `zproj`, `rproj`, `zshuf`,
  `nocounter`, `factored_nocounter`, `combo_z_stop`, `reader_composer`; add `interventions` for all but `rproj` and
  `zshuf`.
- Seed-1 sealed re-scores and amendment 4: `parent 1 0.5 sealed`, `factored_nocounter 1 0.5 sealed`,
  `names_parent 1 0.5 run,screen,sealed`, `names_factored_nocounter 1 0.5 run,screen,sealed`.

## Tables, gates and diagnostics

```bash
python -B tools/r17_summarize.py --cache $C --out evidence/R17/SCREENS.json --markdown evidence/R17/SCREENS.md
python -B tools/r17_summarize.py --cache $C --out evidence/R17/FULL_RUNS.json --markdown evidence/R17/FULL_RUNS.md --full
python -B tools/r17_summarize.py --cache $C --out evidence/R17/INTERVENTIONS.json \
  --markdown evidence/R17/INTERVENTIONS.md --interventions
for a in parent factored_nocounter nocounter combo_z_stop zproj reader_composer rproj zshuf; do
  python -B tools/r17_gates.py $a --cache $C --r13 $R13 --q16 QUAL/R16/q16_native.json --out evidence/R17/gates/gates_$a.json
done
python -B tools/r17_summarize.py --cache $C --out evidence/R17/RETENTION.json --retention
python -B tools/r17_unseen.py --cache $C --r13 $R13 --out evidence/R17/UNSEEN_IDENTITY.json
python -B tools/r17_ownership.py reader_composer 40001 --cache $C --r13 $R13 \
  --out evidence/R17/OWNERSHIP_reader_composer.json
python -B tools/r17_matched.py --r13 $R13 --out evidence/R17/MATCHED_BUDGETS.json \
  --markdown evidence/R17/MATCHED_BUDGETS.md
python -B tools/r17_ownership.py parent 1 --cache $C --r13 $R13 --out evidence/R17/OWNERSHIP_parent.json
python -B tools/r17_ownership.py factored_nocounter 40001 --cache $C --r13 $R13 \
  --out evidence/R17/OWNERSHIP_factored_nocounter.json
python -B tools/r17_export.py factored_nocounter 40001 --cache $C --r13 $R13 --onnx ONNX_DIR \
  --out evidence/R17/EXPORT_REPORT.json
python -B tools/r17_export.py parent 40001 --cache $C --r13 $R13 --onnx ONNX_DIR_PARENT \
  --out evidence/R17/EXPORT_REPORT_parent.json
```

## Runtime (idle host)

```bash
python -B tools/r17_runtime.py parity factored_nocounter 40001 --cache $C --r13 $R13 \
  --out evidence/R17/runtime/parity_factored_nocounter.json
python -B tools/r17_runtime.py cuda factored_nocounter 40001 --cache $C --r13 $R13 --out evidence/R17/runtime/cuda.json
python -B tools/r17_runtime.py temporal parent 1 --cache $C --r13 $R13 --out evidence/R17/TEMPORAL_INFLUENCE.json
python -B tools/r17_runtime.py matrix parent,factored_nocounter,reader_composer 40001 --cache $C --r13 $R13 --out DIR
python -B tools/r17_runtime.py report parent 40001 --cache $C --r13 $R13 --from DIR \
  --out evidence/R17/runtime/RUNTIME.json
```

## Full qualification (before at `c5686817`, after at the tested commit)

```bash
python -B qualification/run_all.py --evidence QUAL
```
