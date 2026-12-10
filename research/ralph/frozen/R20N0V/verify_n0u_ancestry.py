"""Run independently frozen predecessor verifiers in one Python interpreter.

No verification logic is replaced or bypassed. Each source script is executed
from its unchanged sealed bytes with __name__='__main__'.
"""
from pathlib import Path
import runpy
root=Path(__file__).resolve().parent
names=('verify_n0u_parent.py verify_n0t_parent.py verify_n0s_parent.py verify_n0r_parent.py '
       'verify_n0q_parent.py verify_n0p_parent.py verify_n0o_parent.py verify_n0n_parent.py '
       'verify_n0m_parent.py verify_n0l_parent.py verify_n0k_parent.py verify_n0j_parent.py '
       'verify_n0i_parent.py verify_n0h_parent.py verify_n0g_parent.py verify_n0f_parent.py '
       'verify_n0e_parent.py verify_n0d_parent.py verify_n0c_parent.py verify_n0b_parent.py '
       'verify_n0a_parent.py verify_parent_parity.py verify_r20m0a_parity.py '
       'verify_r20m0b_parity.py verify_r20m0c_parity.py verify_r20m0d_parity.py '
       'verify_r20m0e_r1_parity.py verify_r20m0f_parity.py verify_r20m0g_parity.py').split()
if len(names)!=29 or len(set(names))!=len(names):raise AssertionError('verifier list incorrectly bounded')
for name in names:
 f=root/name
 if not f.is_file() or f.is_symlink():raise ValueError('missing/unsafe inherited verifier '+name)
 runpy.run_path(str(f),run_name='__main__')
print('ALL_FROZEN_ANCESTORS=PASS_%d_VERIFIERS'%len(names))
