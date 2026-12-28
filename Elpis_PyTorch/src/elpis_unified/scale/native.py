"""Stage 0: the frozen native components of a new model are the R13 compact reference (hop cost 0.05) trained with the
study's own recorded configuration (tools/r13_experiments.py), one seed per model. They stay frozen afterwards."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[3] / 'tools'
CODE = """import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import r13_experiments as r13
seed, cache = int(sys.argv[2]), Path(sys.argv[3])
cfg = r13.relational('compact_cost_0.05', seed, relational_config=dict(r13.COMPACT),
                     train={'steps': r13.STEPS, 'cost': 0.05},
                     evaluation={'interventions': list(r13.r12.LIGHT_EVAL['interventions'])}, save=True)
result = r13.launch(cfg, cache)
assert 'error' not in result, result.get('error')
"""


def reference_path(cache: Path, seed: int) -> Path:
    return Path(cache) / f'compact_cost_0.05-{seed}.pt'


def train_reference(seed: int, cache: str | Path, *, report=print) -> Path:
    """The trained reference for ``seed`` in ``cache`` (about 20 minutes on one CPU core; reused if present)."""
    target = reference_path(cache, seed)
    if target.exists():
        report(f'native reference {target} exists')
        return target
    if not (TOOLS / 'r13_experiments.py').exists():
        raise FileNotFoundError(f'{TOOLS} is missing: training the native reference needs a source checkout; '
                                'or pass --native PATH')
    Path(cache).mkdir(parents=True, exist_ok=True)
    report(f'training the native reference for seed {seed} into {cache}')
    subprocess.run([sys.executable, '-B', '-c', CODE, str(TOOLS), str(seed), str(cache)], check=True)
    if not target.exists():
        raise RuntimeError(f'the reference run finished without writing {target}')
    return target
