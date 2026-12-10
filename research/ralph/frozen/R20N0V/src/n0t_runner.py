"""R20N0T: frozen N0I option execution factorial, fresh exact public scenes."""
from __future__ import annotations
import json,math,statistics
import torch
from .n0a_runner import weight_digest
from .n0j_runner import SEEDS,reconstruct_historical,HISTORICAL_N0I
from .n0t_option_execution_factorial import (
    SEEDS_T,COUNT_T,ARMS_T,TARGETS,FAMILIES_Q,MAX_SCENES,
    evaluated_rows,summarize_t,seed_summary_t,frozen_diagnostics_t,
)

def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0T_FROZEN_PUBLIC_OPTION_EXECUTION_FACTORIAL',flush=True)
    print('DESIGN=EXACT_FROZEN_EXPECTED_RETURN_2X2_PUBLIC_FIRST_ADDRESS_X_POST_PAIR_EXIT',flush=True)
    print('FRESH_PUBLIC_SEEDS='+json.dumps(SEEDS_T,sort_keys=True),flush=True)
    print('FROZEN_SCENES=%d PER_FAMILY_AND_MODEL=%d'%(MAX_SCENES,COUNT_T),flush=True)
    trained={}
    for seed in SEEDS:
        print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
        models,meta=reconstruct_historical(seed,report=True)
        observed={name:weight_digest(models[name]) for name in ('n_blind','n_rank_aux')}
        if observed!=HISTORICAL_N0I[seed]:raise AssertionError('historical trained N0I hash mismatch, evaluation unopened')
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(observed,sort_keys=True),flush=True)
        trained[seed]=(models,{n:weight_digest(m) for n,m in models.items()})
    print('HISTORICAL_ADMISSION=3OF3_FROZEN_N0I_DIGESTS_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,original=trained[seed]
        for fam in FAMILIES_Q:
            print('EVAL_BEGIN seed=%d family=%s public_seed=%d'%(seed,fam,SEEDS_T[seed]),flush=True)
            rows.extend(evaluated_rows(models['n_rank_aux'],seed,fam))
        if {n:weight_digest(m) for n,m in models.items()}!=original:
            raise AssertionError('inference model weights mutated')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    if len(rows)!=MAX_SCENES:raise AssertionError('incomplete frozen public-scene bank')
    return rows

def report(rows):
    families=summarize_t(rows)
    for fam,z in families.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if type(v) is float else v for k,v in z.items()},sort_keys=True),flush=True)
    per=seed_summary_t(rows)
    for seed,z in per.items():
        print('PER_SEED seed=%d '%seed+json.dumps({k:round(v,6) if type(v) is float else v for k,v in z.items()},sort_keys=True),flush=True)
    target=[r for r in rows if r['family'] in TARGETS]
    effect={name:statistics.mean(r[name]-r['legacy'] for r in target) for name in ARMS_T}
    effect['hindsight_execution_ceiling']=statistics.mean(r['hindsight_execution_ceiling'] for r in target)
    effect['mean_root_address_changed']=statistics.mean(r['root_address_changed'] for r in target)
    effect['legacy_gap_vs_pair']=statistics.mean(r['legacy']-r['pair_value'] for r in target)
    effect['public_first_terminal_gap_vs_pair']=statistics.mean(r['public_first_terminal']-r['pair_value'] for r in target)
    print('OFFLINE_EXECUTION_ATTRIBUTION '+json.dumps(effect,sort_keys=True),flush=True)
    for name in ('public_first','pair_terminal','public_first_terminal','hindsight_execution_ceiling'):
        values=[per[s][name] for s in SEEDS]
        m=statistics.mean(values)
        half=4.302652729696142*statistics.stdev(values)/math.sqrt(3)
        print('DESCRIPTIVE_3SEED_T95_CI '+name+' [%+.6f,%+.6f]'%(m-half,m+half),flush=True)
    gates=frozen_diagnostics_t(rows,per,historical=True,immutable=True)
    safety={k:v for k,v in gates.items() if not k.startswith('descriptive_')}
    if not all(safety.values()):raise AssertionError('frozen execution integrity gates failed: '+repr(safety))
    print('FROZEN_DIAGNOSTIC_CHECKS '+json.dumps(gates,sort_keys=True),flush=True)
    print('DESCRIPTIVE_EXECUTION_CLASS='+( 'MATERIAL_FACTORIAL_EXECUTION_HEADROOM' if gates['descriptive_execution_ceiling_ge_0_020'] else 'SMALL_OR_UNCERTAIN_FACTORIAL_EXECUTION_HEADROOM'),flush=True)
    print('SCIENTIFIC_DISPOSITION=LEARNED_SYNTHETIC_OPTION_EXECUTION_FACTORIAL_DIAGNOSTIC_ONLY',flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED',flush=True)

if __name__=='__main__':report(run_study())
