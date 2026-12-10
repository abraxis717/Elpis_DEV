"""R20N0B prospective diagnostic; test-run ONLY after protocol is frozen."""
from __future__ import annotations
import hashlib,json,statistics,sys
import torch
from .matched_action_gain import FAMILIES,fit
from .n0a_runner import weight_digest
from .n0b_action_interventions import MODES,eval_modes,summarize

SEEDS=(11,23,37)
EVALUATION_SEEDS={11:173911,23:273923,37:373937}
EPISODES_PER_FAMILY=96
HISTORICAL={
 11:{'full_horizon':'820102cd8f33551b373f71689744257c544d6091157cdd6f22be9c2a2161b619','myopic':'85c9ff491f5cc3e7fc5207673c20a80102b7a1c159e97fd361289922e07435cb'},
 23:{'full_horizon':'bb2b00266b27da68320d173d638050d37c905ff73f193f2b0aec4b157d79d017','myopic':'fee0bfea27ef71c73998437da0ba96d756eab5fe92f26b56d1d4ac937abcc6f6'},
 37:{'full_horizon':'52d742f0e1e2b793fd4c24977218bdc3910ba5077a9506845461eb4f748dfe28','myopic':'338ad4fad6792d13dac550b7863a38597111be4eb44514824cf3a37c82ca4592'}}


def digest_check(seed,models):
    if set(models)!={'full_horizon','myopic'}:raise AssertionError('missing trained arm')
    if any(v.count()!=2705 for v in models.values()):raise AssertionError('parameter drift')
    observed={k:weight_digest(v) for k,v in models.items()}
    # Cross-version Torch numerical kernels may change exact weight bit patterns.
    # A mismatch MUST NOT be advertised as historical model reproduction; the
    # fresh paired within-model intervention nevertheless remains well-defined.
    return observed, (observed==HISTORICAL[seed])


def run_prospective():
    torch.set_num_threads(1)
    print('STUDY=R20N0B OFFLINE SOURCE ADDRESS VS READ/EXIT GATE INTERVENTIONS',flush=True)
    print('NOTE=ORACLE_INTERVENTIONS_ARE_OFFLINE_DIAGNOSTICS_NOT_DEPLOYABLE_POLICIES',flush=True)
    print(f'TRAIN_SEEDS={SEEDS} EVAL_SEEDS={tuple(EVALUATION_SEEDS.values())} FAMILY_COUNT={len(FAMILIES)} SCENES_PER_FAMILY_SEED={EPISODES_PER_FAMILY}',flush=True)
    all_rows=[]; parity=[]
    for seed in SEEDS:
        print(f'TRAIN_BEGIN seed={seed} 240 updates, 140 scenes, 2 trajectories; RAM only',flush=True)
        models,rows=fit(seed,scenes=140,trajectories=2,updates=240,report=True)
        hashes,matched=digest_check(seed,models)
        parity.append(matched)
        print('TRAINED_PARENT_PARITY seed='+str(seed)+' status='+('MATCH' if matched else 'MISMATCH')+' torch='+torch.__version__+' '+json.dumps(hashes,sort_keys=True),flush=True)
        print('EVAL_BEGIN seed='+str(seed)+' bank='+str(EVALUATION_SEEDS[seed]),flush=True)
        for fam in FAMILIES:
            ret=eval_modes(models['full_horizon'],seed=EVALUATION_SEEDS[seed],count=EPISODES_PER_FAMILY,families=(fam,))
            all_rows.extend(ret)
            x=summarize(ret)[fam]
            print(f'EVAL seed={seed} family={fam} baseline={x["baseline"]:.6f} address={x["address_only"]:.6f} gate={x["gate_only"]:.6f} both={x["both"]:.6f}',flush=True)
        if {k:weight_digest(v) for k,v in models.items()}!=hashes:
            raise AssertionError('policy inference mutated trained weights')
        print('EVAL_SEED_DONE seed='+str(seed)+' weights_immutable=PASS',flush=True)
    print('HISTORICAL_WEIGHT_PARITY='+('3/3_MATCH' if all(parity) else f'{sum(parity)}/3_MATCH_INCOMPLETE'),flush=True)
    return all_rows


def report(rows):
    stats=summarize(rows)
    if set(stats)!=set(FAMILIES):raise AssertionError('family coverage incomplete')
    for fam,s in stats.items():
        display={k:round(v,6) for k,v in s.items() if isinstance(v,float)}
        print('FAMILY '+fam+' '+json.dumps(display,sort_keys=True),flush=True)
    means={k:statistics.mean(stats[f][k+'_gain'] for f in FAMILIES) for k in ('address_only','gate_only','both')}
    means['baseline_pair_gap']=statistics.mean(stats[f]['pair_gap'] for f in FAMILIES)
    for seed in SEEDS:
        sub=[r for r in rows if r['seed']==EVALUATION_SEEDS[seed]]
        per=summarize(sub)
        print('PER_SEED seed='+str(seed)+' '+json.dumps({k:round(statistics.mean(per[f][k+'_gain'] for f in FAMILIES),6) for k in ('address_only','gate_only','both')},sort_keys=True),flush=True)
    print('AGGREGATE_MEAN '+json.dumps(means,sort_keys=True),flush=True)
    # These changes are NOT additive under changing state distributions.
    if means['address_only']>means['gate_only']+.02:
        verdict='ADDRESS_REPAIR_LARGER_THAN_GATE_REPAIR'
    elif means['gate_only']>means['address_only']+.02:
        verdict='GATE_REPAIR_LARGER_THAN_ADDRESS_REPAIR'
    else:
        verdict='INTERVENTION_GAINS_COMPARABLE_OR_MIXED'
    print('RELATIVE_DIAGNOSTIC='+verdict,flush=True)
    print('NONADDITIVE_INTERACTIONS=YES_RECOMPUTED_CONTINUATION_TRAJECTORIES',flush=True)
    print('POLICY_ORACLE_RUNTIME=OFFLINE_COMPARATOR_ONLY',flush=True)
    print('SCIENTIFIC_DISPOSITION=DIAGNOSTIC_ONLY_NO_NATIVE_CONTROLLER_UTILITY_CLAIM',flush=True)
    return stats


def main():
    rows=run_prospective()
    report(rows)

if __name__=='__main__':main()
