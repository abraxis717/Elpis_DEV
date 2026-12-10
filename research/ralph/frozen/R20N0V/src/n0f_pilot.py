"""Disjoint mechanical pilot; never imports the prospective seed bank."""
import json
import torch
from .n0d_occupancy_learning import reconstruct_donor
from .n0e_frozen_target_learning import construct_bank
from .n0f_refresh_learning import fit_refresh
from .n0f_runner import eval_matched,aggregate

def main():
    torch.set_num_threads(1)
    seed=2003
    donor,_,_=reconstruct_donor(seed,scenes=8,trajectories=1,updates=6,
                                groups_per_batch=2,check_historical=False)
    bank=construct_bank(seed,donor,scenes=12,trajectories=1)
    nets,meta=fit_refresh(seed,donor,bank,updates=6,midpoint=3,groups_per_batch=3,
                          scenes=12,trajectories=1,report=True)
    print('PILOT_REFRESH_META '+json.dumps(meta['refresh'],sort_keys=True),flush=True)
    print('PILOT_PRE_REFRESH_IDENTICAL='+str(len(set(meta['pre_refresh_hashes'].values()))==1),flush=True)
    models=dict(donor=donor,**nets)
    for fam in ('strong','weak','held_n6'):
        d=aggregate(eval_matched(models,200391,count=3,families=(fam,)))[fam]
        print('PILOT family=%s fixed=%.6f refreshed=%.6f pair=%.6f'%(
            fam,d['fixed_qpi'],d['refreshed_qpi'],d['pair']),flush=True)
    print('PILOT_SPLIT=DISJOINT_NONPROSPECTIVE',flush=True)
if __name__=='__main__':main()
