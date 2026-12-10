"""Execute every archived verifier without changing their implementation."""
from pathlib import Path
import runpy
r=Path(__file__).resolve().parent
for name in ('verify_n0v_parent.py','verify_n0u_ancestry.py'):
 p=r/name
 if not p.is_file() or p.is_symlink():raise ValueError('unsafe ancestry verifier')
 runpy.run_path(str(p),run_name='__main__')
print('R20N0V_FULL_FROZEN_ANCESTRY=PASS')
