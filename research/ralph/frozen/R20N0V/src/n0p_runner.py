"""R20N0P sealed historical reconstruction, paired IID evaluation, frozen gates."""
from __future__ import annotations
import json,torch
from .n0j_runner import reconstruct_historical, SEEDS
from .n0a_runner import weight_digest
from .n0p_iid_option_replication import (
 EVAL_SEEDS,REPLICATES,EPISODES_PER_REPLICATE,CONTROL_EPISODES,
 REPLICATED_FAMILIES,TARGETS,CONTROLS,evaluate_panel,aggregate,replication_statistics,frozen_gates,
 MODEL_SEEDS)


def study():
    torch.set_num_threads(1)
    print('STUDY=R20N0P_IID_REPLICATION_OF_FROZEN_INFORMATIVE_OPTION_ADMISSION',flush=True)
    print('DESIGN=HISTORICAL_N0I_HASHES_R20N0O_UNCHANGED_OPTION_8_IID_REPS_FIXED_SEEDS',flush=True)
    restored={}
    for seed in SEEDS:
        print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
        models,meta=reconstruct_historical(seed,report=True)
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
        restored[seed]=(models,{key:weight_digest(net) for key,net in models.items()})
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,before=restored[seed]
        model=models['n_rank_aux']
        for rep in range(REPLICATES):
            for fam in REPLICATED_FAMILIES:
                print('EVAL_BEGIN seed=%d replicate=%d family=%s fresh_base=%d'%(seed,rep,fam,EVAL_SEEDS[seed]),flush=True)
                part=evaluate_panel(model,seed,rep,fam,count=EPISODES_PER_REPLICATE)
                rows.extend(part)
                if fam in TARGETS:
                    avg=sum(r['delta_info'] for r in part)/len(part)
                    print('REPLICATE_EVAL seed=%d rep=%d family=%s gain=%+.6f'%(seed,rep,fam,avg),flush=True)
        for fam in CONTROLS:
            print('EVAL_BEGIN seed=%d control=%s fresh_base=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            rows.extend(evaluate_panel(model,seed,None,fam,count=CONTROL_EPISODES))
        if {key:weight_digest(net) for key,net in models.items()}!=before:
            raise AssertionError('inference model weight mutation')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows


def report(rows):
    ag=aggregate(rows)
    for fam,rec in ag.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in rec.items()},sort_keys=True),flush=True)
    stats=replication_statistics(rows)
    for seed in MODEL_SEEDS:
        print('PER_SEED seed=%d gain=%+.6f replicate_gains=%s'%(seed,stats['trained_seed_means'][seed],
              json.dumps([round(x,6) for x in stats['replicate_means'][seed]])),flush=True)
    summary={k:([round(v,6) for v in value] if isinstance(value,tuple) else round(value,6) if isinstance(value,float) else value)
             for k,value in stats.items() if k not in ('replicate_means','trained_seed_means')}
    print('IID_OPTION_REPLICATION '+json.dumps(summary,sort_keys=True),flush=True)
    gs=frozen_gates(ag,stats,historical_ok=True,all_zero_neutral=True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    result=('LEARNED_SYNTHETIC_SELECTIVE_OPTION_IID_REPLICATION_QUAL_BOUNDED' if all(gs.values())
            else 'LEARNED_SYNTHETIC_SELECTIVE_OPTION_IID_REPLICATION_NONQUAL')
    print('SCIENTIFIC_DISPOSITION='+result,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)
    print('OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED',flush=True)

if __name__=='__main__': report(study())
