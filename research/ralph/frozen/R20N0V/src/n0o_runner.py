"""R20N0O sealed public option-admission study; new prospective seeds only."""
from __future__ import annotations
import json,statistics
import torch
from .n0j_runner import SEEDS,reconstruct_historical
from .n0a_runner import weight_digest
from .n0o_selective_admission import paired_eval,summary,gates,FAMILIES_O,TARGETS

EVAL_SEEDS={11:9259731,23:9359743,37:9459757}
COUNT=96


def study():
    torch.set_num_threads(1)
    print('STUDY=R20N0O_PUBLIC_INFORMATIVE_COUNT_OPTION_ADMISSION',flush=True)
    print('DESIGN=FROZEN_N0I_RANK_POLICY_AND_N0M_OPTION_PUBLIC_INFO_COUNT_GATE_NO_RETRAINING',flush=True)
    restored={}
    for seed in SEEDS:
        print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
        models,meta=reconstruct_historical(seed,report=True)
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
        restored[seed]=(models,{k:weight_digest(m) for k,m in models.items()})
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,before=restored[seed]
        for fam in FAMILIES_O:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            part=paired_eval(models['n_rank_aux'],EVAL_SEEDS[seed],count=COUNT,families=(fam,))
            rows.extend(part)
            s=summary(part)[fam]
            print('EVAL seed=%d family=%s base=%.6f always=%.6f info=%.6f total=%.6f pair=%.6f delta_info=%.6f'%(
                seed,fam,s['learned_guard'],s['always_option'],s['info_gate'],s['total_gate'],s['pair'],s['gain_info']),flush=True)
        if {k:weight_digest(m) for k,m in models.items()}!=before:
            raise AssertionError('inference weights mutated')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows


def report(rows):
    s=summary(rows)
    for fam,rec in s.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in rec.items()},sort_keys=True),flush=True)
    per={}
    for seed,evaluation_seed in EVAL_SEEDS.items():
        items=[r for r in rows if r['seed']==evaluation_seed and r['family'] in TARGETS and r['family']!='n7_informative']
        per[seed]=statistics.mean(r['delta_info'] for r in items)
        print('PER_SEED seed=%d info_gain=%+.6f'%(seed,per[seed]),flush=True)
    gs=gates(s,per,True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    print('TARGET_MEAN_INFO_GAIN=%+.6f'%statistics.mean(s[f]['gain_info'] for f in TARGETS if f!='n7_informative'),flush=True)
    print('R20N0N_N6_REPLICATION=CONSUMED_UNTOUCHED',flush=True)
    print('SCIENTIFIC_DISPOSITION='+('LEARNED_SYNTHETIC_PUBLIC_OPTION_ADMISSION_UTILITY_QUAL_BOUNDED' if all(gs.values())
                                else 'LEARNED_SYNTHETIC_PUBLIC_OPTION_ADMISSION_UTILITY_NONQUAL'),flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)

if __name__=='__main__':report(study())
