"""Disjoint nonprospective smoke; never opens the frozen evaluation bank."""
from __future__ import annotations
import json
import torch
from .n0d_occupancy_learning import reconstruct_donor,paired_examples,bank_meta,fit_occupancy
from .n0d_runner import eval_arms,aggregate


def main():
    torch.set_num_threads(1)
    seed=979
    donor,meta,digest=reconstruct_donor(seed,scenes=8,trajectories=1,updates=6,groups_per_batch=2,check_historical=False)
    bank=paired_examples(seed,donor,scenes=14,trajectories=2)
    students=fit_occupancy(seed,donor,bank,updates=6,groups_per_batch=4,report=True)
    models=dict(donor=donor,**students)
    print('PILOT_DATA '+json.dumps(bank_meta(bank),sort_keys=True),flush=True)
    for fam in ('strong','weak','held_n6'):
        d=aggregate(eval_arms(models,97149,count=3,families=(fam,)))[fam]
        print('PILOT family=%s donor=%.6f random=%.6f occupancy=%.6f pair=%.6f'%(fam,d['donor'],d['depth_random'],d['frozen_occupancy'],d['pair']),flush=True)
    print('PILOT_SPLIT=NONPROSPECTIVE_DISJOINT',flush=True)
if __name__=='__main__':main()
