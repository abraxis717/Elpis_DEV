# R14 reproduction

CPU only; Python 3.11, PyTorch 2.8. Every run is one process with one thread and deterministic algorithms. Weights
go to local cache directories and are never published. Run from `Elpis_PyTorch/`.

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e .            # see environment/ for the pinned setup
export PYTHONDONTWRITEBYTECODE=1
R13=/path/to/r13-cache; R14=/path/to/r14-cache; RUNS=evidence/R14/runs
```

## R13 reference (unchanged R13 code, commit e7d439d)

```bash
python -B tools/r13_experiments.py --cost 0.05 --study economy_selected,stimulation,credit,retrieval,composition \
  --only compact_cost_0.05,stim_feedback,stim_both,credit_retention,retrieval_operand,compose_learned \
  --cache $R13 --workers 3 --out /tmp/r13-reference
```

The diagnostics below use the R13 weights of the R13 studies (`compact_cost_0.05`, `stim_*`, `retrieval_operand`,
`compose_learned`, the post-hoc no-evidence control and `tools/relational_experiments.py --pretrain SEED`).

## Mechanical qualification

```bash
python -B qualification/suites/q14_memory_contracts.py
python -B qualification/suites/q14_events.py
python -B qualification/suites/q14_device.py  # CPU checks; CUDA gates BLOCKED without a device
OMP_NUM_THREADS=1 python -B qualification/run_all.py   # every suite; q6_experts fails by design (R6 contribution gate)
```

## Training studies

The calibration selects the memory training settings on seed 1. The second command runs every other study in
dependency order (integration waits for the memory, second-hop and selection results and applies the predeclared
qualification rules); priorities only change the order of execution, not the results.

```bash
cp $R13/retrieval_operand-{40001,7,123}.pt $R14/ && for s in 40001 7 123; do
  mv $R14/retrieval_operand-$s.pt $R14/r13_retrieval_operand-$s.pt
  cp $R13/compose_learned-$s.pt $R14/r13_compose_learned-$s.pt
  cp $R13/pretrained-$s.pt $R14/pretrained-$s.pt; done
python -B tools/r14_experiments.py --study calibration --workers 4 --cache $R14 --out $RUNS
python -B tools/r14_experiments.py \
  --study memory,hop2_calibration,selection,hop2,integrated_calibration,integrated_steps,integrated,credit,temporal,frozen,stimulation,commitment \
  --workers 4 --cache $R14 --out $RUNS
python -B tools/r14_experiments.py --study retrieval_probe,lr_probe --workers 4 --cache $R14 --out $RUNS
python -B tools/r14_experiments.py --study retrieval_paths,followup,curriculum,integrated_lr,stimulation_bounded \
  --workers 4 --cache $R14 --out $RUNS
```

`integrated_lr` runs nothing unless a lower-learning-rate candidate wins the seed-1 rule (it did not).

## Diagnostics (evaluation only)

```bash
python -B tools/r14_inventory.py --out evidence/R14/ERSA_MEMORY_AUTHORITY.json
python -B tools/r14_capacity.py --out evidence/R14
python -B tools/r14_localize.py --cache $R13 --out evidence/R14/second_hop_localization.json
python -B tools/r14_localize.py --cache $R13 --r14-cache $R14 --models successor_content \
  --out evidence/R14/second_hop_localization.json          # after the hop2 study
python -B tools/r14_commitment.py --cache $R13 --out evidence/R14
python -B tools/r14_commitment.py --cache $R14 --out evidence/R14 --only instability --steps 200
python -B tools/r14_causal.py --cache $R13 --models selected,composition,composition_retrained_no_access \
  --out evidence/R14/CAUSAL_ACCESS_MATRIX.json
python -B tools/r14_causal.py --cache $R13 --r14-cache $R14 --models explicit_memory,integrated,integrated_no_access \
  --out evidence/R14/CAUSAL_ACCESS_MATRIX.json          # after the training studies
python -B tools/r14_frozen.py --cache $R14 --out evidence/R14/readout_expressibility.json
python -B tools/r14_value_retrieval.py --cache $R14 --out evidence/R14/value_retrieval.json \
  --runs memory:mem_exact,integrated_calibration,integrated_steps,integrated,retrieval_paths,followup:integ_zero_cost
python -B tools/r14_held_value.py --cache $R14 --out evidence/R14/held_value_diagnostic.json
```

## Runtime, swarm, retirement (idle machine)

```bash
python -B tools/r14_profile.py --weights $R13/compact_cost_0.05-40001.pt --memory-weights $R14/mem_exact-random-40001.pt
python -B tools/r14_swarm.py --weights $R13/compact_cost_0.05-40001.pt --memory-weights $R14/mem_exact-random-40001.pt \
  --out evidence/R14/swarm_conservation.json
python -B tools/r14_retirement.py --out evidence/R14/retirement_memory.json
```

## Evidence assembly

The full qualification writes into the R14 evidence directory, so earlier receipts are not rewritten; the report
reads the three R14 receipts beside the other evidence:

```bash
python -B qualification/run_all.py --evidence evidence/R14/qualification
cp evidence/R14/qualification/R14/q14_{memory_contracts,events,device}.json evidence/R14/
cp evidence/R14/qualification/summary.json evidence/summary.json
python -B tools/r14_report.py --evidence evidence/R14
```
