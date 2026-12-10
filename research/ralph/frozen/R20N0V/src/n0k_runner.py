"""Exact historical N0I weights; fresh prospective public A/B addressing ablation."""
from __future__ import annotations
import json,math,statistics,torch
from .n0j_runner import SEEDS,reconstruct_historical
from .n0a_runner import weight_digest
from .n0k_informative_address import FAMILIES_K,TARGETS,paired_eval,aggregate,gates
EVAL_SEEDS={11:5159111,23:5259123,37:5359137}
COUNT=96

def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0K_INFORMATIVE_SOURCE_PUBLIC_ADDRESS_REORDERING',flush=True)
    print('DESIGN=FROZEN_R20N0I_WEIGHTS_N_GUARD_ALL_ARMS_ADDRESS_ONLY_PAIRED',flush=True)
    admitted={}
    for seed in SEEDS:
        print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
        models,meta=reconstruct_historical(seed,report=True)
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
        admitted[seed]=(models,{k:weight_digest(net) for k,net in models.items()})
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,before=admitted[seed]
        for fam in FAMILIES_K:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            part=paired_eval(models['n_rank_aux'],EVAL_SEEDS[seed],count=COUNT,families=(fam,))
            rows.extend(part)
            s=aggregate(part)[fam]
            print('EVAL seed=%d family=%s base=%.6f role=%.6f root=%.6f all=%.6f pair=%.6f'%(
                seed,fam,s['learned_guard'],s['role_completion'],s['root_maxp'],s['all_maxp'],s['pair']),flush=True)
        if {k:weight_digest(net) for k,net in models.items()}!=before:
            raise AssertionError('inference model weights mutated')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows

def report(rows):
    agg=aggregate(rows)
    for fam,data in agg.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in data.items()},sort_keys=True),flush=True)
    per={}
    for seed in SEEDS:
        subset=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        per[seed]={m:statistics.mean(subset[f]['delta_'+m] for f in TARGETS) for m in ('root_maxp','all_maxp','role_completion')}
        print('PER_SEED seed=%d '%seed+json.dumps({k:round(v,6) for k,v in per[seed].items()},sort_keys=True),flush=True)
    avg={m:statistics.mean(per[s][m] for s in SEEDS) for m in ('root_maxp','all_maxp','role_completion')}
    print('MEAN_GAINS '+json.dumps({k:round(v,6) for k,v in avg.items()},sort_keys=True),flush=True)
    gs=gates(agg,per,True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    qualified=all(gs.values())
    print('SCIENTIFIC_DISPOSITION=LEARNED_SYNTHETIC_INFORMATIVE_ADDRESS_UTILITY_'+('QUAL' if qualified else 'NONQUAL'),flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)

if __name__=='__main__':report(run_study())
