# R16 reproduction

CPU only; Python 3.11, PyTorch 2.8. Each training run is one process with one thread and deterministic
algorithms. Weights stay in local caches. Run from `Elpis_PyTorch/`.

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e .
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
R13=/path/to/r13-cache; R15=/path/to/r15-cache; C=/path/to/r16-cache; E=evidence/R16
```

R13 compact checkpoints `compact_cost_0.05-{1,40001,7,123}.pt` come from `evidence/R13` reproduction.

## Audit of R15, addressing study, mechanics

```bash
python -B tools/r16_audit.py --cache $R15 --out $E          # R15 confirmation cache (evidence/R15 commands)
python -B tools/r16_memory.py --out $E/ASSOCIATIVE_ADDRESSING.json
python -B tools/r16_evidence.py --out $E/EVIDENCE_REPRESENTATION.json       # R16D representation comparison
python -B qualification/suites/q16_native.py
python -B qualification/run_all.py                           # before and after; q6_experts fails by design
```

## Calibration (seed 1, development graphs)

```bash
python -B tools/r16_experiments.py batch --jobs 4 --do run,eval --cache $C --r13 $R13 --scale 0.5 \
  --suite calibration --split dev --runs native:1,anchored:1,recursive:1,gated:1,interpretation:1,joint:1,\
compact:1,expanded:1,slots2:1,slots8:1,modulo:1,joint_forced:1,joint_self:1,joint_answer:1,joint_cf:1,large:1
python -B tools/r16_experiments.py batch --jobs 1 --do run,eval --cache $C --r13 $R13 --scale 0.1 \
  --suite calibration --split dev --runs xl:1
python -B tools/r16_experiments.py batch --jobs 1 --do run,eval --cache $C --r13 $R13 --scale 0.5 \
  --suite calibration --split dev --runs c_all:1,c_compute:1,c_memory:1,c_sampling:1   # PROTOCOL_AMENDMENT_1
python -B tools/r16_calibration.py --cache $C --out $E/CALIBRATION.json
```

## Confirmation (seeds 40001, 7, 123, test graphs, once)

Runs from the commits named in `PROTOCOL_AMENDMENT_4.md`: `c_all2 c2_joint c2_depth4` from `34f3e2c`, the
secondary `c_all3` from `658966e`.

```bash
python -B tools/r16_experiments.py batch --jobs 4 --do run,eval --cache $C --r13 $R13 \
  --runs ARM:40001,ARM:7,ARM:123,joint:40001,joint:7,joint:123,depth4:40001,depth4:7,depth4:123
for s in 40001 7 123; do
  python -B tools/r16_experiments.py direct ARM $s --cache $C --r13 $R13
  python -B tools/r16_experiments.py interventions ARM $s --cache $C --r13 $R13
done
python -B tools/r16_gates.py --cache $C --r13 $R13 --evidence $E --arm ARM
python -B tools/r16_analysis.py --cache $C --r13 $R13 --evidence $E --arm ARM
python -B tools/r16_binding.py --cache $C --r13 $R13 --arm ARM --evidence $E       # after the gates
python -B tools/r16_memory.py --controller $C --r13 $R13 --arm ARM --out $E/MEMORY_CONTROLLER.json
for s in 40001 7 123; do python -B tools/r16_experiments.py interventions c_all3 $s --cache $C --r13 $R13; done
python -B tools/r16_gates.py --cache $C --r13 $R13 --evidence $E --out $E/secondary_c_all3 --arm c_all3 \
  --joint c3_joint --depth4 c3_depth4
python -B tools/r16_report.py --evidence $E
```

## Runtime (idle machine)

```bash
python -B tools/r16_profile.py single --cache $C --r13 $R13 --arm ARM --out $E/latency_single.json
for t in 4 1; do for n in 1 4 16 64 256 1024; do python -B tools/r16_profile.py swarm --cache $C --r13 $R13 \
  --arm ARM --size $n --threads $t --out $E/swarm_${n}_t$t.json; done; done
python -B tools/r16_report.py --evidence $E
```

`ARM` is the calibration selection (`CALIBRATION.json`). For a corrective arm use `c_joint` and `c_depth4` in place
of `joint` and `depth4`, and pass `--joint c_joint --depth4 c_depth4` to the gates (`PROTOCOL_AMENDMENT_1.md`).
