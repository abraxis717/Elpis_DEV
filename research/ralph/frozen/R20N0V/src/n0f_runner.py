"""Prospective R20N0F: exact Qpi refresh on fixed training states.

DO NOT invoke on earlier evaluation banks. This is a new frozen protocol.
"""
from __future__ import annotations
import json
import math
import statistics
import torch
from .matched_action_gain import (FAMILIES,LearnedPolicy,public_pair_policy,root_attribution)
from .n0c_runner import scenes_worlds
from .n0d_occupancy_learning import reconstruct_donor,HISTORICAL_N0C_REGRESSION
from .n0e_frozen_target_learning import construct_bank,bank_meta
from .n0f_refresh_learning import fit_refresh,HISTORICAL_N0E_FIXED_QPI,ARMS
from .n0a_runner import weight_digest
from .trace_bridge import EvidenceTrace,execute_ordered

SEEDS=(11,23,37)
EVAL_SEEDS={11:1147911,23:1247923,37:1347937}
EPISODES_PER_FAMILY=96
MODEL_NAMES=('donor',*ARMS)


def eval_matched(models,evalseed,*,count=EPISODES_PER_FAMILY,families=FAMILIES):
    if set(models)!=set(MODEL_NAMES):raise ValueError('wrong evaluation arm set')
    if not 2<=count<=128:raise ValueError('invalid evaluation count')
    policies={name:LearnedPolicy(net) for name,net in models.items()}
    rows=[]
    for fam,i,scene,world in scenes_worlds(evalseed,count,families):
        pair,pair_reads=public_pair_policy(scene,world)
        row=dict(seed=evalseed,family=fam,episode=i,pair=pair,pair_reads=pair_reads)
        for name,pol in policies.items():
            val,actions=execute_ordered(scene,world,EvidenceTrace(),pol,selection_mode='joint_mask')
            row[name]=val
            row[name+'_reads']=sum(a.startswith('READ(') for a in actions)
        row.update(root_attribution(scene,models))
        if not all(math.isfinite(float(x)) for x in row.values() if isinstance(x,(int,float))):
            raise AssertionError('nonfinite evaluation')
        rows.append(row)
    return rows


def aggregate(rows):
    if not rows:raise ValueError('no evaluation rows')
    out={}
    for family in FAMILIES:
        group=[r for r in rows if r['family']==family]
        if not group:continue
        entry={'n':len(group)}
        for name in ('pair',*MODEL_NAMES):
            entry[name]=statistics.mean(r[name] for r in group)
        for name in MODEL_NAMES:
            for metric in ('reads','root_action_regret','premature_exit','overread','wrong_address'):
                entry[name+'_'+metric]=statistics.mean(r[name+'_'+metric] for r in group)
            entry[name+'_vs_pair']=entry[name]-entry['pair']
        entry['delta_refresh_vs_fixed']=entry['refreshed_qpi']-entry['fixed_qpi']
        out[family]=entry
    return out


def seed_interval(seed_gains):
    if len(seed_gains)!=3:raise ValueError('three-seed interval requires 3')
    vals=list(seed_gains.values())
    mean=statistics.mean(vals)
    half=4.30265273*statistics.stdev(vals)/math.sqrt(3)
    return mean-half,mean+half


def promotion_gates(summary,per_seed,history_ok,refresh_changed):
    d=[summary[f]['delta_refresh_vs_fixed'] for f in FAMILIES]
    held=summary['held_n6']
    return {
        'historical_fixed_student_hash_parity_3of3':history_ok,
        'refreshed_labels_changed_all_3':refresh_changed,
        'mean_refresh_gain_ge_0_012':statistics.mean(d)>=.012,
        'families_improved_ge_6of8':sum(x>1e-10 for x in d)>=6,
        'seed_gains_all_positive':all(per_seed[s]>0 for s in SEEDS),
        'worst_family_regression_ge_minus_0_025':min(d)>=-.025,
        'pair_gap_ge_minus_0_03':statistics.mean(summary[f]['refreshed_qpi_vs_pair'] for f in FAMILIES)>=-.03,
        'held_n6_gain_ge_0_025':held['delta_refresh_vs_fixed']>=.025,
        'held_n6_read_reduction_ge_0_25':held['fixed_qpi_reads']-held['refreshed_qpi_reads']>=.25,
        'held_n6_wrong_address_not_worse_0_05':held['refreshed_qpi_wrong_address']<=held['fixed_qpi_wrong_address']+.05,
        'weak_reward_ge_0_275':summary['weak']['refreshed_qpi']>=.275,
        'redundant_reward_ge_0_299':summary['redundant']['refreshed_qpi']>=.299,
        'expensive_overread_nonincrease_0_005':summary['expensive']['refreshed_qpi_overread']<=summary['expensive']['fixed_qpi_overread']+.005,
        'mixed_overread_nonincrease_0_01':summary['mixed']['refreshed_qpi_overread']<=summary['mixed']['fixed_qpi_overread']+.01,
    }


def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0F_ONE_POLICY_REFRESH_VS_FROZEN_QPI',flush=True)
    print('DESIGN=FIXED_IDENTICAL_STATES_AND_FIRST_60_UPDATES; TEACHER_REFRESH_ONCE_AT_60',flush=True)
    print('TRAIN_SEEDS=%s EVAL_SEEDS=%s COUNT=%d'%(SEEDS,tuple(EVAL_SEEDS.values()),EPISODES_PER_FAMILY),flush=True)
    records=[];historical=[];changed=[]
    for seed in SEEDS:
        print('DONOR_BEGIN seed=%d'%seed,flush=True)
        donor,_,donor_hash=reconstruct_donor(seed,check_historical=True,report=True)
        assert donor_hash==HISTORICAL_N0C_REGRESSION[seed]
        print('HISTORICAL_DONOR seed=%d %s'%(seed,donor_hash),flush=True)
        bank=construct_bank(seed,donor,scenes=140,trajectories=2)
        print('BANK_META seed=%d '%seed+json.dumps(bank_meta(bank),sort_keys=True),flush=True)
        students,meta=fit_refresh(seed,donor,bank,updates=120,midpoint=60,
                                  groups_per_batch=24,scenes=140,trajectories=2,report=True)
        is_match=meta['final_hashes']['fixed_qpi']==HISTORICAL_N0E_FIXED_QPI[seed]
        historical.append(is_match)
        changed.append(meta['refresh']['labels_changed']>0)
        print('HISTORICAL_FIXED_QPI seed=%d status=%s expected=%s observed=%s'%(
            seed,'MATCH' if is_match else 'MISMATCH',HISTORICAL_N0E_FIXED_QPI[seed],
            meta['final_hashes']['fixed_qpi']),flush=True)
        print('TRAINED_DIGESTS seed=%d '%seed+json.dumps(meta['final_hashes'],sort_keys=True),flush=True)
        # Mechanical authority / treatment admission happens before EVAL_BEGIN.
        # Do not burn prospective scenes on an invalid historical reproduction.
        if not is_match:
            raise AssertionError('R20N0E historical fixed-Qpi trained-weight digest mismatch before prospective admission')
        if meta['refresh']['labels_changed']==0:
            raise AssertionError('R20N0F teacher refresh had zero label intervention; prospective bank stays unopened')
        models=dict(donor=donor,**students)
        before={k:weight_digest(v) for k,v in models.items()}
        for fam in FAMILIES:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            data=eval_matched(models,EVAL_SEEDS[seed],count=EPISODES_PER_FAMILY,families=(fam,))
            records.extend(data)
            d=aggregate(data)[fam]
            print('EVAL seed=%d family=%s fixed=%.6f refreshed=%.6f pair=%.6f reads_refreshed=%.3f'%(
                seed,fam,d['fixed_qpi'],d['refreshed_qpi'],d['pair'],d['refreshed_qpi_reads']),flush=True)
        if before!={k:weight_digest(v) for k,v in models.items()}:
            raise AssertionError('inference mutated weights')
        print('INFERENCE_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return records,all(historical),all(changed)


def report(rows,history_ok,refresh_changed):
    summary=aggregate(rows)
    for fam,d in summary.items():
        keys=('donor','fixed_qpi','refreshed_qpi','pair','delta_refresh_vs_fixed',
              'fixed_qpi_vs_pair','refreshed_qpi_vs_pair',
              'fixed_qpi_reads','refreshed_qpi_reads',
              'fixed_qpi_wrong_address','refreshed_qpi_wrong_address',
              'fixed_qpi_overread','refreshed_qpi_overread',
              'fixed_qpi_root_action_regret','refreshed_qpi_root_action_regret',
              'fixed_qpi_premature_exit','refreshed_qpi_premature_exit')
        print('FAMILY '+fam+' '+json.dumps({k:round(d[k],6) for k in keys},sort_keys=True),flush=True)
    per_seed={}
    for seed in SEEDS:
        summaries=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        per_seed[seed]=statistics.mean(summaries[f]['delta_refresh_vs_fixed'] for f in FAMILIES)
        print('PER_SEED seed=%d gain=%+.6f'%(seed,per_seed[seed]),flush=True)
    mean=statistics.mean(summary[f]['delta_refresh_vs_fixed'] for f in FAMILIES)
    pair_gap=statistics.mean(summary[f]['refreshed_qpi_vs_pair'] for f in FAMILIES)
    print('MEAN_GAIN_REFRESH_VS_FIXED=%+.6f'%mean,flush=True)
    print('MEAN_REFRESH_PAIR_GAP=%+.6f'%pair_gap,flush=True)
    print('FAMILY_WINS=%d/8'%sum(summary[f]['delta_refresh_vs_fixed']>1e-10 for f in FAMILIES),flush=True)
    print('DESCRIPTIVE_3_SEED_T95_CI=[%+.6f,%+.6f]'%seed_interval(per_seed),flush=True)
    gates=promotion_gates(summary,per_seed,history_ok,refresh_changed)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gates,sort_keys=True),flush=True)
    status=('LEARNED_SYNTHETIC_REFRESHED_QPI_UTILITY_QUAL' if all(gates.values())
            else 'LEARNED_SYNTHETIC_REFRESHED_QPI_UTILITY_NONQUAL')
    print('SCIENTIFIC_DISPOSITION='+status,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)
    return status

if __name__=='__main__':
    rows,h,c=run_study()
    report(rows,h,c)
