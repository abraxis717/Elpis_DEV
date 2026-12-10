"""Disjoint nonprospective objective smoke; never opens the frozen N0C bank."""
from __future__ import annotations
import torch
from .matched_action_gain import fit
from .n0c_component_objectives import fit_matched,verify_group_parity
from .n0c_runner import eval_learners, aggregate,ALL_ARMS

def main():
    torch.set_num_threads(1)
    count,n=verify_group_parity(977,scenes=12,trajectories=1)
    print(f'GROUPED_PARENT_PARITY=PASS rows={count} groups={n}',flush=True)
    hist,_=fit(977,scenes=12,trajectories=1,updates=12,report=True)
    matched,meta=fit_matched(977,scenes=12,trajectories=1,updates=12,groups_per_batch=8,report=True)
    models={**matched,'historical_full':hist['full_horizon']}
    assert set(models)==set(ALL_ARMS)
    eval_rows=eval_learners(models,seed=97137,count=3,families=('strong','weak','held_n6'))
    for f,detail in aggregate(eval_rows).items():
        print(f'PILOT {f} regression={detail["regression"]:.6f} address={detail["address"]:.6f} gate={detail["gate"]:.6f} joint={detail["joint"]:.6f} pair={detail["pair"]:.6f}',flush=True)
    print('PILOT_EVALUATION_SPLIT=DISJOINT_FROM_PROSPECTIVE',flush=True)

if __name__=='__main__':main()
