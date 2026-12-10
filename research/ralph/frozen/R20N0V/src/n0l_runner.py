"""R20N0L fresh matched root-gate x address factorial; no retraining."""
from __future__ import annotations
import json,statistics,torch
from .n0j_runner import SEEDS,reconstruct_historical
from .n0a_runner import weight_digest
from .n0l_root_gate import FAMILIES_L,TARGETS,paired_eval,aggregate,gates
EVAL_SEEDS={11:6159111,23:6259123,37:6359137}
COUNT=96

def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0L_PUBLIC_ROOT_VIABILITY_GATE_X_ROLE_ADDRESS',flush=True)
    print('DESIGN=FROZEN_N0I_4_ARMS_PUBLIC_ONLY_N_GUARD_NO_RETRAINING',flush=True)
    admitted={}
    for seed in SEEDS:
        print(f'RECONSTRUCT_BEGIN seed={seed}',flush=True)
        models,meta=reconstruct_historical(seed,report=True)
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
        admitted[seed]=(models,{k:weight_digest(net) for k,net in models.items()})
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,before=admitted[seed]
        for fam in FAMILIES_L:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            sub=paired_eval(models['n_rank_aux'],EVAL_SEEDS[seed],count=COUNT,families=(fam,))
            rows.extend(sub)
            s=aggregate(sub)[fam]
            print('EVAL seed=%d family=%s base=%.6f root=%.6f role=%.6f joint=%.6f pair=%.6f forced=%.3f'%(
                seed,fam,s['learned_guard'],s['root_gate'],s['role_address'],s['joint'],s['pair'],s['root_forced_rate']),flush=True)
        if {k:weight_digest(net) for k,net in models.items()}!=before:raise AssertionError('inference weights mutated')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows

def report(rows):
    agg=aggregate(rows)
    for fam,s in agg.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in s.items()},sort_keys=True),flush=True)
    per={}
    for seed in SEEDS:
        sub=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        per[seed]={a:statistics.mean(sub[f]['delta_'+a] for f in TARGETS) for a in ('root_gate','role_address','joint')}
        print('PER_SEED seed=%d '%seed+json.dumps({k:round(v,6) for k,v in per[seed].items()},sort_keys=True),flush=True)
    print('MEAN_GAINS '+json.dumps({a:round(statistics.mean(per[s][a] for s in SEEDS),6) for a in ('root_gate','role_address','joint')},sort_keys=True),flush=True)
    gs=gates(agg,per,True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    print('SCIENTIFIC_DISPOSITION=LEARNED_SYNTHETIC_ROOT_GATE_ADDRESS_FACTORIAL_'+('QUAL' if all(gs.values()) else 'NONQUAL'),flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)

if __name__=='__main__':report(run_study())
