# R19 reproduction

Environment: `environment/setup_env.sh` (Python 3.11, torch 2.8.0); one thread per process. `R13` holds the selected
R13 checkpoints `compact_cost_0.05-{40001,7,123}.pt` (`tools/r13_experiments.py`); `R18` holds the R18 confirmation
records (`tools/r18_experiments.py`), used only for paired comparisons. `CACHE` is any directory outside the checkout.

```bash
python -B qualification/run_ci.py --profile regression
```

```bash
python -I tools/r19_upstream.py --upstream Superintelligence-1 --out evidence/R19/UPSTREAM_PARITY.json
```

```bash
python -B tools/r19_experiments.py isolation --seed 7 --out evidence/R19/OPTIMIZER_ISOLATION.json
```

```bash
python -B tools/r19_experiments.py overfit --seed 7 --r13 R13 --out evidence/R19/SMALL_OVERFIT.json
```

```bash
for s in 40001 7 123; do python -B tools/r19_experiments.py train --seed $s --scale 1.3 --cache CACHE --r13 R13; done
python -B tools/r19_experiments.py train --seed 40001 --arm gru_controller --scale 1.3 --cache CACHE --r13 R13
```

```bash
for a in "base 40001" "base 7" "base 123" "gru_controller 40001"; do set -- $a
  python -B tools/r19_experiments.py evaluate --arm $1 --seed $2 --suite full --cache CACHE --r13 R13
  python -B tools/r19_experiments.py evaluate --arm $1 --seed $2 --suite sealed --cache CACHE --r13 R13
  python -B tools/r19_experiments.py interventions --arm $1 --seed $2 --cache CACHE --r13 R13
done
for s in 40001 7 123; do
  python -B tools/r19_experiments.py localize --seed $s --suite screen --cache CACHE --r13 R13
  python -B tools/r19_experiments.py diagnose --seed $s --cache CACHE --r13 R13
  python -B tools/r19_experiments.py refinements --seed $s --cache CACHE --r13 R13 --out evidence/R19/APRA_REFINEMENTS_$s.json
done
python -B tools/r19_experiments.py traces --seed 40001 --cache CACHE --r13 R13 --out evidence/R19/EVENT_TRACES.json
python -B tools/r19_report.py --cache CACHE --r18 R18 --r13 R13 --out evidence/R19
python -B tools/r19_runtime.py --seed 40001 --cache CACHE --r13 R13 --out evidence/R19/PERFORMANCE.json
```

The reference task (Stage A) is `dispatch/synthetic.py`; `TOY_REPRODUCTION.json` records the reference script and the
repository runs over 15 seeds.
