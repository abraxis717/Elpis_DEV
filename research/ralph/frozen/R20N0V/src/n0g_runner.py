"""R20N0G: diagnostic native-learning surrogate, matched zero-information suppression.

All evaluation worlds fresh. Historical R20N0F weight parity is required
before EVAL_BEGIN. The guard is toy-specific and NOT a native Elpis controller.
"""
from __future__ import annotations
import json
import math
import statistics
import torch
from .matched_action_gain import FAMILIES,LearnedPolicy,public_pair_policy,generate_scene
from .n0c_runner import scenes_worlds
from .n0d_occupancy_learning import reconstruct_donor,HISTORICAL_N0C_REGRESSION
from .n0e_frozen_target_learning import construct_bank
from .n0f_refresh_learning import fit_refresh,HISTORICAL_N0E_FIXED_QPI
from .n0a_runner import weight_digest
from .trace_bridge import EvidenceTrace, execute_ordered
from .n0g_neutral_dominance import NoNeutralReads,neutral_stats
from .voi_reference import ExactVOI,PublicState,feasible_after
from .rollout_audit import choose

SEEDS=(11,23,37)
EVAL_SEEDS={11:1749911,23:1849923,37:1949937}
COUNT=96
HISTORICAL_N0F_REFRESHED={
    11:'2c754538f4e20281b3583aeb7fe10b6f7298d49423713dc1dd586104c013dfe5',
    23:'b5ade6525cbaae188ff8fb4837ca9a67bc25f692ac0f8e84c136fd35034f2be2',
    37:'e2c24d6719c713f204a3600fd3168c1522f8628ff5ce87bb980f7319bb1643f6',
}


def root_decision_diagnostic(scene,policies):
    # OFFLINE comparator only; policy APIs never see this oracle.
    state=PublicState()
    ref=ExactVOI(scene,max_nodes=12000).solve(state)
    vals=dict(ref.read_q)
    results={}
    for name,p in policies.items():
        scores=p.score(scene,EvidenceTrace())
        choice=choose(scene,state,scores,mode='joint_mask')
        optimal_action_value=ref.exit_value if choice.startswith('EXIT(') else vals[int(choice[5:-1])]
        if choice.startswith('READ(') and int(choice[5:-1]) not in vals:
            raise AssertionError('unsupported offline read')
        regret=ref.value-optimal_action_value
        if regret < -1e-8:raise AssertionError('negative optimal regret')
        results[name+'_root_regret']=max(0.,regret)
        results[name+'_wrong_address']=int(choice.startswith('READ(') and
                 optimal_action_value<max(vals.values(),default=ref.exit_value)-1e-10)
        results[name+'_root_neutral']=int(choice.startswith('READ(') and
                         scene.sources[int(choice[5:-1])].role=='N')
    return results


def evaluate_paired(models,eval_seed,*,count=COUNT,families=FAMILIES):
    if not 2<=count<=128:raise ValueError('evaluation count bound')
    if set(models)!=set(('fixed_qpi','refreshed_qpi')):raise ValueError('unexpected model set')
    policy={name:LearnedPolicy(model) for name,model in models.items()}
    paired={**{name+'_base':p for name,p in policy.items()},
            **{name+'_guard':NoNeutralReads(p) for name,p in policy.items()}}
    rows=[]
    for family,i,scene,world in scenes_worlds(eval_seed,count,families):
        pair,pr=public_pair_policy(scene,world)
        row={'family':family,'episode':i,'seed':eval_seed,'pair':pair,'pair_reads':pr}
        for name,pol in paired.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),pol,selection_mode='joint_mask')
            metrics=neutral_stats(scene,actions)
            row[name]=reward
            for k,v in metrics.items():row[name+'_'+k]=v
        row.update(root_decision_diagnostic(scene,paired))
        if any(v!=v or not math.isfinite(float(v)) for v in row.values() if isinstance(v,(int,float))):
            raise AssertionError('nonfinite episode metrics')
        # Strong invariant: no source N => every guarded trajectory and return identical.
        if not any(s.role=='N' for s in scene.sources):
            for name in models:
                if row[name+'_base']!=row[name+'_guard'] or row[name+'_base_total_reads']!=row[name+'_guard_total_reads']:
                    raise AssertionError('non-neutral policy changed without neutral candidates')
    
        rows.append(row)
    return rows


def aggregate(rows):
    summary={}
    for fam in FAMILIES:
        items=[r for r in rows if r['family']==fam]
        if not items:continue
        rec={'n':len(items)}
        for key in ('pair','pair_reads'):
            rec[key]=statistics.mean(r[key] for r in items)
        for name in ('fixed_qpi','refreshed_qpi'):
            for branch in ('base','guard'):
                pref=name+'_'+branch
                for key in ('','_total_reads','_neutral_reads','_neutral_cost',
                            '_any_neutral','_root_neutral','_root_regret','_wrong_address'):
                    rec[pref+key]=statistics.mean(r[pref+key] for r in items)
            rec[name+'_guard_gain']=rec[name+'_guard']-rec[name+'_base']
            rec[name+'_guard_pair_gap']=rec[name+'_guard']-rec['pair']
        summary[fam]=rec
    return summary


def preregistered_gates(summary,per_seed,parity):
    held=summary['held_n6']
    gain=held['refreshed_qpi_guard_gain']
    return {
       'historical_model_digests_3of3':parity,
       'fresh_held_n6_gain_ge_0_03':gain>=0.03,
       'fresh_held_n6_pair_gap_ge_minus_0_03':held['refreshed_qpi_guard_pair_gap']>=-0.03,
       'held_n6_neutral_reads_zero':held['refreshed_qpi_guard_neutral_reads']==0,
       'held_n6_mean_reads_reduction_ge_0_25':(
           held['refreshed_qpi_base_total_reads']-held['refreshed_qpi_guard_total_reads'])>=.25,
       'held_n6_guard_gain_all_seeds_positive':all(x>1e-10 for x in per_seed.values()),
       'other_families_exact_parity':all(abs(summary[f]['refreshed_qpi_guard_gain'])<1e-10 for f in FAMILIES if f!='held_n6'),
       'no_negative_family_regressions':min(summary[f]['refreshed_qpi_guard_gain'] for f in FAMILIES)>=-1e-10,
       'weak_reward_at_least_0_275':summary['weak']['refreshed_qpi_guard']>=.275,
       'redundant_reward_at_least_0_299':summary['redundant']['refreshed_qpi_guard']>=.299,
    }


def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0G_HELD_NEUTRAL_OOD_DOMINANCE',flush=True)
    print('DESIGN=FROZEN_R20N0F_MODELS+PUBLIC_N_ROLE_GUARD; NO_RETRAINING',flush=True)
    print('TRAINING_SEEDS=%s FRESH_EVAL_SEEDS=%s COUNT=%d'%(SEEDS,tuple(EVAL_SEEDS.values()),COUNT),flush=True)
    # Admission: reconstruct and verify ALL frozen historical models before any
    # fresh prospective scene is touched. Three pairs of 2705-param models are
    # kept in bounded volatile memory (6 * 2705 weights).
    admitted={}
    for seed in SEEDS:
        print('TRAIN_BEGIN seed=%d'%seed,flush=True)
        donor,_,dg=reconstruct_donor(seed,check_historical=True,report=True)
        if dg!=HISTORICAL_N0C_REGRESSION[seed]:raise AssertionError('historical donor mismatch')
        bank=construct_bank(seed,donor,scenes=140,trajectories=2)
        models,meta=fit_refresh(seed,donor,bank,updates=120,midpoint=60,
                  groups_per_batch=24,scenes=140,trajectories=2,report=True)
        observed=meta['final_hashes']
        parity=(observed['fixed_qpi']==HISTORICAL_N0E_FIXED_QPI[seed] and
                observed['refreshed_qpi']==HISTORICAL_N0F_REFRESHED[seed])
        print('HISTORICAL_WEIGHT_PARITY seed=%d status=%s '%(seed,'MATCH' if parity else 'MISMATCH')+
              json.dumps(observed,sort_keys=True),flush=True)
        if not parity:raise AssertionError('historical N0F weights mismatch; prospective UNOPENED')
        print('NEUTRAL_TRAIN_EXPOSURE seed=%d neutral_rows=0 (frozen scene generator contract)'%seed,flush=True)
        admitted[seed]=(models,{n:weight_digest(net) for n,net in models.items()})
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    records=[]
    for seed in SEEDS:
        models,before=admitted[seed]
        for family in FAMILIES:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,family,EVAL_SEEDS[seed]),flush=True)
            rows=evaluate_paired(models,EVAL_SEEDS[seed],count=COUNT,families=(family,))
            records.extend(rows)
            s=aggregate(rows)[family]
            print('EVAL seed=%d family=%s base=%.6f guard=%.6f pair=%.6f neutral_reads_base=%.3f neutral_reads_guard=%.3f'%(
                seed,family,s['refreshed_qpi_base'],s['refreshed_qpi_guard'],s['pair'],
                s['refreshed_qpi_base_neutral_reads'],s['refreshed_qpi_guard_neutral_reads']),flush=True)
        if before!={n:weight_digest(net) for n,net in models.items()}:
            raise AssertionError('inference mutated weights')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return records


def report(rows):
    summary=aggregate(rows)
    for fam,rec in summary.items():
        useful={k:round(v,6) if isinstance(v,float) else v for k,v in rec.items() if (
            k=='n' or k=='pair' or k.startswith('refreshed_qpi_') or k.startswith('fixed_qpi_guard_gain'))}
        print('FAMILY '+fam+' '+json.dumps(useful,sort_keys=True),flush=True)
    per_seed={}
    for seed in SEEDS:
        sub=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        per_seed[seed]=sub['held_n6']['refreshed_qpi_guard_gain']
        print('PER_SEED seed=%d held_n6_gain=%+.6f'%(seed,per_seed[seed]),flush=True)
    average=summary['held_n6']['refreshed_qpi_guard_gain']
    print('HELD_N6_GUARD_GAIN=%+.6f'%average,flush=True)
    seed_values=tuple(per_seed.values())
    half=4.30265273*statistics.stdev(seed_values)/math.sqrt(3)
    print('DESCRIPTIVE_3SEED_T95_CI=[%+.6f,%+.6f]'%(average-half,average+half),flush=True)
    print('HELD_N6_NEUTRAL_READS_BASE=%.6f'%summary['held_n6']['refreshed_qpi_base_neutral_reads'],flush=True)
    print('HELD_N6_NEUTRAL_READS_GUARD=%.6f'%summary['held_n6']['refreshed_qpi_guard_neutral_reads'],flush=True)
    print('HELD_N6_PAIR_GAP_GUARD=%+.6f'%summary['held_n6']['refreshed_qpi_guard_pair_gap'],flush=True)
    gates=preregistered_gates(summary,per_seed,True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gates,sort_keys=True),flush=True)
    outcome='LEARNED_SYNTHETIC_NEUTRAL_DOMINANCE_UTILITY_QUAL' if all(gates.values()) else 'LEARNED_SYNTHETIC_NEUTRAL_DOMINANCE_UTILITY_NONQUAL'
    print('SCIENTIFIC_DISPOSITION='+outcome,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)

if __name__=='__main__':
    records=run_study();report(records)
