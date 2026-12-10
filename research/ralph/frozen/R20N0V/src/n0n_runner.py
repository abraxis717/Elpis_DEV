"""R20N0N sealed fresh-bank execution; actual six-source IID replication."""
from __future__ import annotations
import json,statistics
import torch
from .n0j_runner import SEEDS,reconstruct_historical
from .n0a_runner import weight_digest
from .n0n_iid_alias_replication import (alias_proof,paired_eval,summary,n6_replication,gates,
    IID_FAMILIES,FAMILIES_N,EPISODES_PER_REPLICATE)

EVAL_SEEDS={11:8159241,23:8259253,37:8359267}
COUNT=EPISODES_PER_REPLICATE


def study():
    torch.set_num_threads(1)
    print('STUDY=R20N0N_EQUIVALENT_DISTRIBUTION_IID_REPLICATION',flush=True)
    print('DESIGN=EXACT_ALIAS_PROOF_PLUS_8_INDEPENDENT_N6_REPLICATES_3_TRAINED_MODELS_NO_RETRAINING',flush=True)
    alias=alias_proof()
    print('IDENTICAL_GENERATOR_CONTRACT '+json.dumps(alias,sort_keys=True),flush=True)
    restored={}
    for seed in SEEDS:
        print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
        models,meta=reconstruct_historical(seed,report=True)
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
        restored[seed]=(models,{name:weight_digest(net) for name,net in models.items()})
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,before=restored[seed]
        for fam in FAMILIES_N:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            part=paired_eval(models['n_rank_aux'],EVAL_SEEDS[seed],count=COUNT,families=(fam,))
            rows.extend(part)
            s=summary(part)[fam]
            print('EVAL seed=%d family=%s base=%.6f option=%.6f terminal=%.6f pair=%.6f delta=%.6f'%(
                 seed,fam,s['learned_guard'],s['pair_start_completion'],s['pair_start_completion_exit'],
                 s['pair'],s['delta_option']),flush=True)
        if {k:weight_digest(net) for k,net in models.items()}!=before:
            raise AssertionError('inference weight mutation')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows


def report(rows):
    fams=summary(rows)
    for fam,s in fams.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v
                                         for k,v in s.items()},sort_keys=True),flush=True)
    repl=n6_replication(rows,EVAL_SEEDS)
    for seed,s in sorted(repl['seed_summaries'].items()):
        print('N6_SEED seed=%d '%seed+json.dumps({k:round(v,6) for k,v in s.items()},sort_keys=True),flush=True)
    print('IID_N6_REPLICATION '+json.dumps({
        k:([round(v,6) for v in val] if isinstance(val,tuple) else round(val,6) if isinstance(val,float) else val)
        for k,val in repl.items() if k!='seed_summaries'},sort_keys=True),flush=True)
    gs=gates(fams,repl,parity=True,alias_ok=True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    status=('LEARNED_SYNTHETIC_IID_OPTION_UTILITY_QUAL_BOUNDED' if all(gs.values())
            else 'LEARNED_SYNTHETIC_IID_OPTION_UTILITY_NONQUAL')
    print('METHODOLOGICAL_STATUS=EXACT_SCENE_ALIAS_CONFIRMED_IID_REPLICATION_COMPLETED',flush=True)
    print('SCIENTIFIC_DISPOSITION='+status,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)


if __name__=='__main__':report(study())
