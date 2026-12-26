# R15 reproduction

CPU only; Python 3.11, PyTorch 2.8. Every training run is one process with one thread and deterministic
algorithms. Weights go to local caches and are never published. Run from `Elpis_PyTorch/`.

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e .            # see environment/ for the pinned setup
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
R13=/path/to/r13-cache; R14=/path/to/r14-cache; R15=/path/to/r15-cache; RUNS=evidence/R15
```

## Qualification and mechanics

```bash
python -B qualification/run_all.py        # before and after; q6_experts fails by design (R6 contribution gate)
python -B qualification/suites/q15_control.py
python -B qualification/suites/q15_diagnosis.py
python -B examples/control_demo.py        # optional: a trained checkpoint path as the argument
```

## Reference checkpoints (unchanged R13/R14 code)

Regenerate with the commands of `evidence/R13` and `evidence/R14/REPRODUCTION_COMMANDS.md`: R13
`compact_cost_0.05` and R14 `integ_integrated-random` for seeds 40001, 7 and 123. Then:

```bash
python -B tools/r15_reference.py --r13-cache $R13 --r14-cache $R14 --out $RUNS/reference_reproduction.json
cp $R13/compact_cost_0.05-{40001,7,123}.pt $R14/integ_integrated-random-{40001,7,123}.pt $R15/
```

## Calibration (seed 1, dev graphs) and its follow-up

```bash
python -B tools/r15_experiments.py calibrate --cache $R15 --jobs 3                        # PROTOCOL.md
python -B tools/r15_experiments.py select --cache $R15                                    # -> calibration.json
python -B tools/r15_diagnose.py --cache $R15                                  # -> calibration_diagnosis.json
python -B tools/r15_experiments.py calibrate --cache $R15 --jobs 4 \
  --arms f_balanced,f_tensor,f_balanced_tensor,f_staged                      # PROTOCOL_FOLLOWUP_2026-12-26.md
python -B tools/r15_experiments.py select --cache $R15 --out $RUNS/calibration_followup.json \
  --arms base,lr1e-3,costtogo,recursive,gated,price,price_late,f_balanced,f_tensor,f_balanced_tensor,f_staged
```

## Confirmation (evaluation seeds 40001, 7, 123, test graphs, once per arm)

```bash
python -B tools/r15_experiments.py confirm --cache $R15 --jobs 4 \
  --arms r15,r14_balanced,r13,r14,r15_d2,r15_d4,r15_nolabels,r15_annealed,r15_entangled,r15_copy \
  --set lr=0.001 --set balance=true --set clip=tensor --set stage_end=0.3333333333333333
python -B tools/r15_gates.py --cache $R15 --evidence $RUNS
python -B tools/r15_traces.py --cache $R15 --seed 40001 --out $RUNS/traces.json --failures $RUNS/failures.json
python -B tools/r15_ownership.py --cache $R15 --seed 40001                    # -> PARAMETER_OWNERSHIP.json
```

`confirm` never retrains an arm whose checkpoint exists. Each arm's named factor overrides the `--set` values.

## Diagnostics and the results report

```bash
python -B tools/r15_copy_agreement.py --cache $R15 --out $RUNS/copy_agreement.json
python -B tools/r15_estimator.py --out $RUNS/estimator_bias.json
python -B tools/r15_memory_addressing.py --out $RUNS/memory_addressing.json
python -B tools/r15_curves.py --cache $R15 --out $RUNS/learning_curves.json
python -B tools/r15_report.py --evidence $RUNS                                  # -> RESULTS.md
```

`r15_gates.py` reads the mechanics suites from `$RUNS/qualification/R15/` once the full run below exists:
`python -B qualification/run_all.py --evidence $RUNS/qualification`.

## Latency and swarm (idle machine)

```bash
python -B tools/r15_profile.py single --cache $R15 --r13-cache $R13 --r14-cache $R14 --out $RUNS/latency_single.json
for t in 4 1; do for n in 1 4 16 64 256 1024; do python -B tools/r15_profile.py swarm --cache $R15 --size $n \
  --threads $t --out $RUNS/swarm_${n}_t$t.json; done; done
```

The code commit behind each result set is listed in `FINDINGS.md`.
