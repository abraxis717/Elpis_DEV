"""R20N0I learned public-neutral ranking, fresh-bank three-seed study."""
from __future__ import annotations
import json,random,statistics,math
import torch
from .matched_action_gain import (LearnedPolicy,FAMILIES,generate_scene,
                                  public_pair_policy)
from .n0d_occupancy_learning import reconstruct_donor,HISTORICAL_N0C_REGRESSION
from .n0e_frozen_target_learning import construct_bank
from .n0f_refresh_learning import fit_refresh,HISTORICAL_N0E_FIXED_QPI
from .n0g_runner import HISTORICAL_N0F_REFRESHED
from .n0a_runner import weight_digest
from .n0g_neutral_dominance import NoNeutralReads,neutral_stats
from .n0i_neutral_rank_learning import construct_aux_bank,fit_rank_aux
from .rollout_audit import sample_world
from .trace_bridge import EvidenceTrace,execute_ordered
from .voi_reference import PublicScene,PublicSource

SEEDS=(11,23,37)
EVAL_SEEDS={11:3158111,23:3258123,37:3358137}
COUNT=96
NEW_FAMILIES=('held_n6_neutral_lowcost','held_n6_neutral_highcost')
ALL_FAMILIES=(*FAMILIES,*NEW_FAMILIES)


def make_scene(seed:int,family:str):
    if family in FAMILIES:return generate_scene(seed,family)
    if family not in NEW_FAMILIES:raise ValueError('invalid family')
    base=generate_scene(seed,'held_n6')
    rel=.5
    c=.015 if family=='held_n6_neutral_lowcost' else .16
    return PublicScene(tuple(PublicSource(s.role,rel,c) if s.role=='N' else s
                             for s in base.sources),max_reads=base.max_reads)


def fresh_worlds(seed:int,*,count=COUNT,families=ALL_FAMILIES):
    if not 2<=count<=128 or not families or len(families)!=len(set(families)):
        raise ValueError('episode limit or duplicate families')
    for family in families:
        if family not in ALL_FAMILIES:raise ValueError('invalid evaluation family')
        fi=ALL_FAMILIES.index(family)
        for i in range(count):
            scene=make_scene(seed*1625147+i*10007+fi*49297,family)
            world=sample_world(scene,random.Random(seed*4931+i*1009+fi*7711))
            yield family,i,scene,world


def paired_eval(models,eval_seed:int,*,count=COUNT,families=ALL_FAMILIES):
    if set(models)!=set(('donor','n_blind','n_rank_aux')):raise ValueError('unexpected arm set')
    raw={k:LearnedPolicy(net) for k,net in models.items()}
    policies={**raw,'donor_guard':NoNeutralReads(raw['donor']),
                   'rank_guard':NoNeutralReads(raw['n_rank_aux'])}
    rows=[]
    for family,i,scene,world in fresh_worlds(eval_seed,count=count,families=families):
        pair,_=public_pair_policy(scene,world)
        row={'family':family,'seed':eval_seed,'episode':i,'pair':pair}
        for name,pol in policies.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),pol,selection_mode='joint_mask')
            stats=neutral_stats(scene,actions)
            row[name]=reward
            for key,value in stats.items():row[name+'_'+key]=value
        if any(not math.isfinite(float(v)) for v in row.values() if isinstance(v,(float,int))):
            raise AssertionError('nonfinite reward')
        if family!='held_n6' and family not in NEW_FAMILIES:
            if row['donor']!=row['donor_guard'] or row['n_rank_aux']!=row['rank_guard']:
                raise AssertionError('guard modified non-N family')
        rows.append(row)
    return rows


def aggregate(rows):
    summary={}
    for fam in ALL_FAMILIES:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        s={'n':len(sub),'pair':statistics.mean(r['pair'] for r in sub)}
        for arm in ('donor','n_blind','n_rank_aux','donor_guard','rank_guard'):
            for attr in ('','_neutral_reads','_any_neutral','_total_reads'):
                s[arm+attr]=statistics.mean(r[arm+attr] for r in sub)
        s['rank_gain_vs_blind']=s['n_rank_aux']-s['n_blind']
        s['rank_gain_vs_donor']=s['n_rank_aux']-s['donor']
        s['rank_pair_gap']=s['n_rank_aux']-s['pair']
        s['rank_gap_vs_guard']=s['n_rank_aux']-s['donor_guard']
        s['rank_guard_gain']=s['rank_guard']-s['n_rank_aux']
        summary[fam]=s
    return summary


def gates(summary,per_seed,parity:bool):
    target=('held_n6','held_n6_neutral_lowcost','held_n6_neutral_highcost')
    gain=statistics.mean(summary[f]['rank_gain_vs_blind'] for f in target)
    neutral_reduction=statistics.mean(summary[f]['n_blind_neutral_reads']-
                                      summary[f]['n_rank_aux_neutral_reads'] for f in target)
    return {
        'historical_trained_weights_3of3':parity,
        'mean_target_gain_ge_0_04':gain>=.04,
        'three_seeds_target_gain_positive':all(x>0 for x in per_seed.values()),
        'rank_neutral_reads_reduction_ge_0_50':neutral_reduction>=.5,
        'held_n6_neutral_reads_le_0_25':summary['held_n6']['n_rank_aux_neutral_reads']<=.25,
        'held_n6_vs_pair_gap_ge_minus_0_035':summary['held_n6']['rank_pair_gap']>=-.035,
        'target_family_wins_3of3':all(summary[f]['rank_gain_vs_blind']>0 for f in target),
        'weak_reward_ge_0_275':summary['weak']['n_rank_aux']>=.275,
        'redundant_reward_ge_0_299':summary['redundant']['n_rank_aux']>=.299,
        'worst_nonN_regression_ge_minus_0_025':min(summary[f]['rank_gain_vs_blind'] for f in FAMILIES if f!='held_n6')>=-.025,
    }


def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0I_LEARNED_NEUTRAL_ACTION_RANK_SUPERVISION',flush=True)
    print('DESIGN=MATCHED_N0E_QPI_STATES_AND_N0F_INITIAL_WEIGHTS+PUBLIC_NEUTRAL_AUX_ONLY',flush=True)
    print('FRESH_EVAL_SEEDS='+str(tuple(EVAL_SEEDS.values()))+' COUNT='+str(COUNT),flush=True)
    admitted={}
    for seed in SEEDS:
        print('TRAIN_BEGIN seed=%d'%seed,flush=True)
        donor0,_,digest=reconstruct_donor(seed,check_historical=True,report=True)
        if digest!=HISTORICAL_N0C_REGRESSION[seed]:raise AssertionError('historical N0C mismatch')
        bank=construct_bank(seed,donor0,scenes=140,trajectories=2)
        old,oldmeta=fit_refresh(seed,donor0,bank,updates=120,midpoint=60,
                       groups_per_batch=24,scenes=140,trajectories=2,report=True)
        observed=oldmeta['final_hashes']
        parity=observed['fixed_qpi']==HISTORICAL_N0E_FIXED_QPI[seed] and observed['refreshed_qpi']==HISTORICAL_N0F_REFRESHED[seed]
        print('HISTORICAL_WEIGHT_PARITY seed=%d status=%s '%(seed,'MATCH' if parity else 'MISMATCH')+
              json.dumps(observed,sort_keys=True),flush=True)
        if not parity:raise AssertionError('historical N0F mismatch; bank unopened')
        hist=old['refreshed_qpi']
        aux,auxmeta=construct_aux_bank(seed,bank,scenes=140,trajectories=2)
        new,meta=fit_rank_aux(seed,hist,bank,aux,updates=120,groups_per_batch=24,report=True)
        if meta['final_hashes']['n_blind']==meta['final_hashes']['n_rank_aux']:
            raise AssertionError('identical trained students; treatment absent, evaluation UNOPENED')
        if not (meta['aux']['n_rank_aux']['violation_rate'] <
                meta['aux']['n_blind']['violation_rate']-0.001):
            raise AssertionError('rank treatment inadequacy; evaluation UNOPENED')
        print('N0I_AUX_BANK seed=%d '%seed+json.dumps(auxmeta,sort_keys=True),flush=True)
        print('N0I_RANK_DIAGNOSTICS seed=%d '%seed+json.dumps(meta['aux'],sort_keys=True),flush=True)
        print('TRAINED_DIGESTS seed=%d '%seed+json.dumps(meta['final_hashes'],sort_keys=True),flush=True)
        admitted[seed]={'donor':hist,**new}
        admitted[seed]['before']={k:weight_digest(v) for k,v in admitted[seed].items() if k!='before'}
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models={k:v for k,v in admitted[seed].items() if k!='before'}
        for fam in ALL_FAMILIES:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            sub=paired_eval(models,EVAL_SEEDS[seed],count=COUNT,families=(fam,));rows.extend(sub)
            rec=aggregate(sub)[fam]
            print('EVAL seed=%d family=%s blind=%.6f rank=%.6f donor_guard=%.6f neutral_blind=%.3f neutral_rank=%.3f'%(
                seed,fam,rec['n_blind'],rec['n_rank_aux'],rec['donor_guard'],rec['n_blind_neutral_reads'],rec['n_rank_aux_neutral_reads']),flush=True)
        if {k:weight_digest(v) for k,v in models.items()}!=admitted[seed]['before']:
            raise AssertionError('inference model weights changed')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows


def report(rows):
    agg=aggregate(rows)
    for fam,s in agg.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in s.items()},sort_keys=True),flush=True)
    targets=('held_n6','held_n6_neutral_lowcost','held_n6_neutral_highcost')
    per={}
    for seed in SEEDS:
        ss=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        per[seed]=statistics.mean(ss[f]['rank_gain_vs_blind'] for f in targets)
        print('PER_SEED seed=%d target_gain=%+.6f'%(seed,per[seed]),flush=True)
    mean=statistics.mean(per.values());half=4.30265273*statistics.stdev(tuple(per.values()))/math.sqrt(3)
    print('TARGET_MEAN_GAIN=%+.6f'%mean,flush=True)
    print('DESCRIPTIVE_3SEED_T95_CI=[%+.6f,%+.6f]'%(mean-half,mean+half),flush=True)
    gs=gates(agg,per,True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    outcome=('LEARNED_SYNTHETIC_NEUTRAL_RANK_DISTILLATION_QUAL' if all(gs.values())
             else 'LEARNED_SYNTHETIC_NEUTRAL_RANK_DISTILLATION_NONQUAL')
    print('SCIENTIFIC_DISPOSITION='+outcome,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)

if __name__=='__main__':report(run_study())
