"""R20N0J historical N0I frozen-weight transfer / admitted fresh bank."""
from __future__ import annotations
import json, math, statistics
import torch
from .n0d_occupancy_learning import reconstruct_donor,HISTORICAL_N0C_REGRESSION
from .n0e_frozen_target_learning import construct_bank
from .n0f_refresh_learning import fit_refresh,HISTORICAL_N0E_FIXED_QPI
from .n0g_runner import HISTORICAL_N0F_REFRESHED
from .n0i_neutral_rank_learning import construct_aux_bank,fit_rank_aux
from .n0a_runner import weight_digest
from .n0j_cardinality_transfer import FAMILIES_J,TARGETS,paired_eval,aggregate,gates

SEEDS=(11,23,37)
EVAL_SEEDS={11:4158111,23:4258123,37:4358137}
COUNT=96
HISTORICAL_N0I={
 11:{'n_blind':'64e2e7381f1cdd8c195ebefbf4f08d26ca2c813a3102c054c8f9dd998ac8301d',
     'n_rank_aux':'fb992abf5a9241ce5295c66d3ee3ad1ce2e72d6b841418e1a6ce1574e2367d33'},
 23:{'n_blind':'7d2a04c20705be5ebd03bd5cbbd80acda3b41c08513e2f9c46b04ecfd8efc58b',
     'n_rank_aux':'c6cec5efb90ab7995584752d671f8225937769f8472a9d685605433aa9d2da8e'},
 37:{'n_blind':'8db64b2429fbe3422229b3cd495a1383dd83f89df0dff576c30f24b3eea76a73',
     'n_rank_aux':'661989c5af304be4387fae5abf161ffefbe3e3943c752b2c7662007afc60fb3c'},
}

def reconstruct_historical(seed:int,*,report=False):
    if seed not in SEEDS:raise ValueError('unknown historical training seed')
    donor,_,digest=reconstruct_donor(seed,check_historical=True,report=report)
    if digest!=HISTORICAL_N0C_REGRESSION[seed]:raise AssertionError('historical N0C failure')
    bank=construct_bank(seed,donor,scenes=140,trajectories=2)
    prev,meta=fit_refresh(seed,donor,bank,updates=120,midpoint=60,
        groups_per_batch=24,scenes=140,trajectories=2,report=report)
    prior=meta['final_hashes']
    if prior['fixed_qpi']!=HISTORICAL_N0E_FIXED_QPI[seed] or prior['refreshed_qpi']!=HISTORICAL_N0F_REFRESHED[seed]:
        raise AssertionError('N0F parent parity failed; prospective bank unopened')
    frozen=prev['refreshed_qpi']
    aux,auxmeta=construct_aux_bank(seed,bank,scenes=140,trajectories=2)
    trained,meta=fit_rank_aux(seed,frozen,bank,aux,updates=120,groups_per_batch=24,report=report)
    if meta['final_hashes']!=HISTORICAL_N0I[seed]:
        print('TRAINED_HISTORICAL_MISMATCH seed=%d expected=%s observed=%s'%(seed,
            json.dumps(HISTORICAL_N0I[seed],sort_keys=True),json.dumps(meta['final_hashes'],sort_keys=True)),flush=True)
        raise AssertionError('N0I trained weights mismatch; prospective bank unopened')
    return {'donor':frozen,**trained},dict(parent=prior,trained=meta['final_hashes'],aux=auxmeta)


def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0J_FROZEN_LEARNED_ADMISSION_CARDINALITY_AND_ORDER_TRANSFER',flush=True)
    print('DESIGN=NO_RETRAINING_HISTORICAL_N0I_WEIGHTS_PLUS_QUALIFIED_N_GUARD',flush=True)
    print('FRESH_EVAL_SEEDS='+str(tuple(EVAL_SEEDS.values()))+' COUNT='+str(COUNT),flush=True)
    admitted={}
    for seed in SEEDS:
        print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
        trained,meta=reconstruct_historical(seed,report=True)
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
        admitted[seed]=(trained,{k:weight_digest(m) for k,m in trained.items()})
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,before=admitted[seed]
        for fam in FAMILIES_J:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            sample=paired_eval(models,EVAL_SEEDS[seed],count=COUNT,families=(fam,))
            rows.extend(sample)
            s=aggregate(sample)[fam]
            print('EVAL seed=%d family=%s learned=%.6f learned_neutral=%.3f guard=%.6f guard_neutral=%.3f pair=%.6f'%(
                seed,fam,s['n_rank_aux'],s['n_rank_aux_neutral_reads'],s['rank_guard'],
                s['rank_guard_neutral_reads'],s['pair']),flush=True)
        if {k:weight_digest(v) for k,v in models.items()}!=before:
            raise AssertionError('inference weights mutated')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows


def report(rows):
    agg=aggregate(rows)
    for fam,s in agg.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in s.items()},sort_keys=True),flush=True)
    per={}
    for seed in SEEDS:
        subset=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        per[seed]=statistics.mean(subset[f]['guard_gain_vs_learned'] for f in TARGETS)
        print('PER_SEED seed=%d guard_gain=%+.6f'%(seed,per[seed]),flush=True)
    avg=statistics.mean(per.values())
    half=4.30265273*statistics.stdev(tuple(per.values()))/math.sqrt(3)
    print('TARGET_MEAN_GUARD_GAIN=%+.6f'%avg,flush=True)
    print('DESCRIPTIVE_3SEED_T95_CI=[%+.6f,%+.6f]'%(avg-half,avg+half),flush=True)
    gs=gates(agg,per,True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    result=('LEARNED_SYNTHETIC_OOD_ADMISSION_TRANSFER_QUAL' if all(gs.values())
            else 'LEARNED_SYNTHETIC_OOD_ADMISSION_TRANSFER_NONQUAL')
    print('SCIENTIFIC_DISPOSITION='+result,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)

if __name__=='__main__':report(run_study())
