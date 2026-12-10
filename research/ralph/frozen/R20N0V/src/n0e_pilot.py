"""Disjoint mechanical pilot (seed 1019), NEVER uses prospective scenes."""
import json
import torch
from .n0e_frozen_target_learning import reconstruct_donor,construct_bank,fit_targets,bank_meta
from .n0e_runner import eval_arms,aggregate

def main():
    torch.set_num_threads(1)
    seed=1019
    donor,_,digest=reconstruct_donor(seed,scenes=8,trajectories=1,updates=6,
                                    groups_per_batch=2,check_historical=False)
    bank=construct_bank(seed,donor,scenes=14,trajectories=2)
    nets=fit_targets(seed,donor,bank,updates=6,groups_per_batch=4,report=True)
    print('PILOT_TEACHER_META '+json.dumps(bank_meta(bank),sort_keys=True),flush=True)
    models=dict(donor=donor,**nets)
    for family in ('strong','weak','held_n6'):
        d=aggregate(eval_arms(models,101991,count=3,families=(family,)))[family]
        print('PILOT family=%s donor=%.6f qstar=%.6f qpi=%.6f pair=%.6f'%(
            family,d['donor'],d['optimal_target'],d['donor_policy_target'],d['pair']),flush=True)
    print('PILOT_SPLIT=DISJOINT_NONPROSPECTIVE',flush=True)
if __name__=='__main__':main()
