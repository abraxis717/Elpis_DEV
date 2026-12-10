"""Nonprospective bounded mechanical pilot: never uses registered training/eval seeds."""
from __future__ import annotations
import json,torch
from .matched_action_gain import GainNet
from .n0e_frozen_target_learning import construct_bank
from .n0i_neutral_rank_learning import construct_aux_bank,fit_rank_aux
from .n0a_runner import weight_digest
from .n0i_runner import make_scene,paired_eval,aggregate

def main():
    torch.set_num_threads(1)
    seed=109
    torch.manual_seed(seed*73+19)
    donor=GainNet()
    before=weight_digest(donor)
    bank=construct_bank(seed,donor,scenes=16,trajectories=1)
    aux,meta=construct_aux_bank(seed,bank,scenes=16,trajectories=1)
    models,detail=fit_rank_aux(seed,donor,bank,aux,updates=12,groups_per_batch=8)
    if weight_digest(donor)!=before:raise AssertionError('pilot donor mutated')
    if detail['final_hashes']['n_blind']==detail['final_hashes']['n_rank_aux']:
        raise AssertionError('auxiliary treatment did not change student weights')
    # Disjoint tiny smoke only; prospective seeds not touched.
    score=paired_eval({'donor':donor,**models},eval_seed=940109,count=2,
                      families=('held_n6','weak','held_n6_neutral_lowcost'))
    s=aggregate(score)
    print('PILOT='+json.dumps(dict(seed=seed,groups=len(bank.pairs),aux=meta,
           rank_diagnostics=detail['aux'],trained_parameter_count=2705,
           reward_held_n6=s['held_n6']['n_rank_aux'],
           return_gain_held_n6=s['held_n6']['rank_gain_vs_blind'],
           weak_return=s['weak']['n_rank_aux']),sort_keys=True),flush=True)
    print('PILOT_STATUS=MECHANICS_ONLY_NO_PROSPECTIVE_EVALUATION',flush=True)

if __name__=='__main__':main()
