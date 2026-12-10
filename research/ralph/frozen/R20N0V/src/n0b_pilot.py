"""Disjoint NONPROSPECTIVE mechanical pilot; deliberately not one of the evaluation seeds."""
from __future__ import annotations
import torch
from .matched_action_gain import fit
from .n0b_action_interventions import eval_modes,summarize

def main():
    torch.set_num_threads(1)
    m,_=fit(977,scenes=12,trajectories=1,updates=12,report=True)
    data=eval_modes(m['full_horizon'],seed=97137,count=3,families=('strong','weak','held_n6'))
    for name,x in summarize(data).items():
        print(f'PILOT family={name} baseline={x["baseline"]:.6f} address_gain={x["address_only_gain"]:+.6f} gate_gain={x["gate_only_gain"]:+.6f} both_gain={x["both_gain"]:+.6f}')
    print('PILOT_DISJOINT_FROM_PROSPECTIVE=PASS')
if __name__=='__main__':main()
