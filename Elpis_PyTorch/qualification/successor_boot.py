#!/usr/bin/env python3
"""Run a conserved UCB suite, unmodified, against the successor modules.

    python -B qualification/successor_boot.py UCB/tests/<NAME>.py

``temporal.temp_policy``, ``backbone.typed_state`` and the Sophontic operator
module resolve to ``elpis_unified``. Exit status is the suite's own; 97 means
a successor module was replaced or a predecessor implementation was loaded.
"""
from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for rel in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src'):
    sys.path.insert(0, str(ROOT / rel))

import elpis_unified.geometry  # noqa: E402
import elpis_unified.state  # noqa: E402
import elpis_unified.temporal  # noqa: E402

SUBSTITUTES = {
    'temporal.temp_policy': elpis_unified.temporal,
    'backbone.typed_state': elpis_unified.state,
    'geometry.sophontic_ops': elpis_unified.geometry,
    'sophontic_ops': elpis_unified.geometry,
}
PREDECESSORS = {ROOT / 'UCB' / 'src' / p for p in
                ('temporal/temp_policy.py', 'backbone/typed_state.py', 'geometry/sophontic_ops.py')}


def main() -> int:
    test = Path(sys.argv[1]).resolve()
    for package in ('temporal', 'backbone', 'geometry'):
        module = types.ModuleType(package)
        module.__path__ = []          # nothing else can be imported from these names
        sys.modules[package] = module
    sys.modules.update(SUBSTITUTES)
    sys.argv = [str(test)]
    try:
        runpy.run_path(str(test), run_name='__main__')
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    replaced = [name for name, module in SUBSTITUTES.items() if sys.modules.get(name) is not module]
    loaded = [str(m.__file__) for m in list(sys.modules.values())
              if getattr(m, '__file__', None) and Path(m.__file__).resolve() in PREDECESSORS]
    print(f'SUCCESSOR replaced={replaced} predecessor_loaded={loaded}')
    return 97 if replaced or loaded else code


if __name__ == '__main__':
    sys.exit(main())
