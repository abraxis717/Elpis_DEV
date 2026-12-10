"""R20N0H: fresh-bank study of a public exact-zero-information admission guard.

Frozen historical R20N0F weights; no training, oracle, or target at inference.
The exact offline solver is used only in deterministic preflight proof probes.
"""
from __future__ import annotations
import json,math,random,statistics
import torch
from .matched_action_gain import FAMILIES,LearnedPolicy,generate_scene,public_pair_policy
from .n0d_occupancy_learning import reconstruct_donor,HISTORICAL_N0C_REGRESSION
from .n0e_frozen_target_learning import construct_bank
from .n0f_refresh_learning import fit_refresh,HISTORICAL_N0E_FIXED_QPI
from .n0g_runner import HISTORICAL_N0F_REFRESHED
from .n0a_runner import weight_digest
from .n0g_neutral_dominance import NoNeutralReads
from .n0h_public_information_admission import NoZeroInformationReads,action_information_counts,publicly_zero_information
from .rollout_audit import sample_world
from .trace_bridge import EvidenceTrace,execute_ordered
from .voi_reference import PublicScene,PublicSource,PublicState,ExactVOI,posterior

SEEDS=(11,23,37)
EVAL_SEEDS={11:2056111,23:2156123,37:2256137}
COUNT=96
NEW_FAMILIES=('held_n6_zero_AB','held_n6_zero_AB_highcost','held_n6_near_AB')
ALL_FAMILIES=(*FAMILIES,*NEW_FAMILIES)


def generate_probe_scene(seed:int,family:str)->PublicScene:
    if family in FAMILIES:return generate_scene(seed,family)
    if family not in NEW_FAMILIES:raise ValueError('unregistered new family')
    baseline=generate_scene(seed,'held_n6')
    sources=list(baseline.sources)
    nuisance=[i for i,s in enumerate(sources) if s.role=='N']
    if len(nuisance)!=2:raise AssertionError('expected exactly two N sources')
    roles=['A','B']
    random.Random(seed+19477).shuffle(roles)
    for idx,role in zip(nuisance,roles):
        rel=.500001 if family=='held_n6_near_AB' else .5
        cost=.16 if family=='held_n6_zero_AB_highcost' else .045
        sources[idx]=PublicSource(role,rel,cost)
    assert len(sources)==6 and not any(s.role=='N' for s in sources)
    return PublicScene(tuple(sources),max_reads=baseline.max_reads)


def scenes_worlds(seed:int,count:int=COUNT,families=ALL_FAMILIES):
    if not 2<=count<=128:raise ValueError('count outside [2,128]')
    if len(set(families))!=len(families) or not families or any(f not in ALL_FAMILIES for f in families):
        raise ValueError('unknown or duplicate family')
    for family in families:
        fi=ALL_FAMILIES.index(family)
        for i in range(count):
            scene=generate_probe_scene(seed*1214333+i*9971+fi*31783,family)
            world=sample_world(scene,random.Random(seed*33187+i*1997+fi*1019))
            yield family,i,scene,world


def exact_information_dominance(scene:PublicScene,state:PublicState=PublicState())->dict:
    """Offline exact proof probe: V*(s) >= Q*(s,zero source)+cost.

    Not called by runtime policy or the prospective episode evaluator.
    """
    state.validate(scene)
    dec=ExactVOI(scene,max_nodes=16000).solve(state)
    q=dict(dec.read_q)
    count=0;max_delta=0.
    for i,val in q.items():
        src=scene.sources[i]
        if publicly_zero_information(src.role,src.reliability):
            # The source cannot change the posterior, so a positive-cost read
            # cannot improve optimally achievable expected terminal reward.
            gap=val+src.cost-dec.value
            if gap>3e-9:raise AssertionError('zero-information dominance violated')
            max_delta=max(max_delta,gap)
            count+=1
            for sign in (-1,+1):
                after=state.append(scene,i,sign)
                if any(abs(a-b)>1e-11 for a,b in zip(posterior(scene,state),posterior(scene,after))):
                    raise AssertionError('zero-information observation changed posterior')
    return {'checked':count,'max_inequality_excess':max_delta,'nodes':dec.visited_states}


def evaluate_paired(model,eval_seed:int,*,count:int=COUNT,families=ALL_FAMILIES):
    policy=LearnedPolicy(model)
    arms={'base':policy,'neutral_guard':NoNeutralReads(policy),
          'zero_guard':NoZeroInformationReads(policy)}
    rows=[]
    for family,i,scene,world in scenes_worlds(eval_seed,count,families):
        pair,pair_reads=public_pair_policy(scene,world)
        row={'family':family,'episode':i,'seed':eval_seed,'pair':pair,'pair_reads':pair_reads}
        for arm,pol in arms.items():
            value,actions=execute_ordered(scene,world,EvidenceTrace(),pol,selection_mode='joint_mask')
            row[arm]=value
            for k,v in action_information_counts(scene,actions).items():row[arm+'_'+k]=v
        if not any(publicly_zero_information(s.role,s.reliability) for s in scene.sources):
            for a,b in (('base','neutral_guard'),('base','zero_guard')):
                if row[a]!=row[b] or row[a+'_reads']!=row[b+'_reads']:
                    raise AssertionError('nonzero-information family changed')
        if family=='held_n6':
            if row['neutral_guard']!=row['zero_guard'] or row['neutral_guard_reads']!=row['zero_guard_reads']:
                raise AssertionError('general guard changed N-only family beyond N suppression')
        if family=='held_n6_near_AB':
            if row['base']!=row['zero_guard'] or row['base_reads']!=row['zero_guard_reads']:
                raise AssertionError('near-half informative source was filtered')
        if row['zero_guard_zero_reads']!=0:raise AssertionError('zero-information action escaped guard')
        if not all(math.isfinite(float(v)) for v in row.values() if isinstance(v,(float,int))):
            raise AssertionError('non-finite evaluated reward')
        rows.append(row)
    return rows


def aggregate(rows):
    out={}
    for family in ALL_FAMILIES:
        sub=[r for r in rows if r['family']==family]
        if not sub:continue
        d={'n':len(sub)}
        for name in ('pair','base','neutral_guard','zero_guard'):
            d[name]=statistics.mean(r[name] for r in sub)
        for arm in ('base','neutral_guard','zero_guard'):
            for field in ('reads','zero_reads','zero_cost','any_zero','root_zero','half_AB_reads','neutral_reads','near_half_reads'):
                d[arm+'_'+field]=statistics.mean(r[arm+'_'+field] for r in sub)
        d['gain_vs_neutral_guard']=d['zero_guard']-d['neutral_guard']
        d['gain_vs_base']=d['zero_guard']-d['base']
        d['pair_gap']=d['zero_guard']-d['pair']
        out[family]=d
    return out


def preregistered_gates(summary,per_seed,parity:bool):
    z=('held_n6_zero_AB','held_n6_zero_AB_highcost')
    gains=[summary[f]['gain_vs_neutral_guard'] for f in z]
    n=summary['held_n6']
    return {
        'historical_weights_3of3':parity,
        'public_neutral_family_parity':abs(n['zero_guard']-n['neutral_guard'])<1e-12,
        'near_half_exact_parity':abs(summary['held_n6_near_AB']['gain_vs_base'])<1e-12,
        'zero_source_reads_eliminated_all_families':all(summary[f]['zero_guard_zero_reads']==0 for f in ALL_FAMILIES),
        'target_gains_positive_both_families':all(g>0 for g in gains),
        'target_mean_gain_at_least_0_02':statistics.mean(gains)>=.02,
        'target_all_three_seeds_positive':all(v>0 for v in per_seed.values()),
        'target_read_reduction_ge_0_25':statistics.mean(summary[f]['neutral_guard_reads']-summary[f]['zero_guard_reads'] for f in z)>=.25,
        'target_pair_gap_ge_minus_0_03':statistics.mean(summary[f]['pair_gap'] for f in z)>=-.03,
        'no_family_regressions':all(summary[f]['gain_vs_neutral_guard']>=-1e-10 for f in ALL_FAMILIES),
        'weak_reward_ge_0_275':summary['weak']['zero_guard']>=.275,
        'redundant_reward_ge_0_299':summary['redundant']['zero_guard']>=.299,
    }


def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0H_EXACT_PUBLIC_ZERO_INFORMATION_ADMISSION',flush=True)
    print('DESIGN=HISTORICAL_R20N0F_FROZEN+BASE_N_GUARD_ZERO_INFORMATION_GUARD',flush=True)
    print('PROSPECTIVE_SEEDS='+str(tuple(EVAL_SEEDS.values())),flush=True)
    admitted={}
    # Historical authentication MUST finish before the first evaluation seed
    # or episode is materialized; failure is pre-prospective dependency FAIL.
    for seed in SEEDS:
        print('TRAIN_BEGIN seed=%d'%seed,flush=True)
        donor,_,dg=reconstruct_donor(seed,check_historical=True,report=True)
        if dg!=HISTORICAL_N0C_REGRESSION[seed]:raise AssertionError('donor mismatch')
        bank=construct_bank(seed,donor,scenes=140,trajectories=2)
        models,meta=fit_refresh(seed,donor,bank,updates=120,midpoint=60,
                        groups_per_batch=24,scenes=140,trajectories=2,report=True)
        dig=meta['final_hashes']
        parity=(dig['fixed_qpi']==HISTORICAL_N0E_FIXED_QPI[seed] and
                dig['refreshed_qpi']==HISTORICAL_N0F_REFRESHED[seed])
        print('HISTORICAL_WEIGHT_PARITY seed=%d status=%s '%(seed,'MATCH' if parity else 'MISMATCH')+json.dumps(dig,sort_keys=True),flush=True)
        if not parity:raise AssertionError('historical source weight mismatch (eval UNOPENED)')
        admitted[seed]=(models['refreshed_qpi'],weight_digest(models['refreshed_qpi']))
    print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        model,before=admitted[seed]
        for family in ALL_FAMILIES:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,family,EVAL_SEEDS[seed]),flush=True)
            sub=evaluate_paired(model,EVAL_SEEDS[seed],count=COUNT,families=(family,))
            rows+=sub
            s=aggregate(sub)[family]
            print('EVAL seed=%d family=%s base=%.6f neutral=%.6f zero=%.6f pair=%.6f zero_reads_base=%.3f'%(
                seed,family,s['base'],s['neutral_guard'],s['zero_guard'],s['pair'],s['base_zero_reads']),flush=True)
        if weight_digest(model)!=before:raise AssertionError('inference weights changed')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows


def report(rows):
    summary=aggregate(rows)
    keys=('n','pair','base','neutral_guard','zero_guard','gain_vs_neutral_guard','gain_vs_base','pair_gap',
          'base_reads','neutral_guard_reads','zero_guard_reads','base_zero_reads','neutral_guard_zero_reads',
          'zero_guard_zero_reads','base_root_zero','neutral_guard_root_zero','base_half_AB_reads','zero_guard_near_half_reads')
    for fam,s in summary.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(s[k],6) if isinstance(s[k],float) else s[k] for k in keys},sort_keys=True),flush=True)
    per_seed={}
    for seed in SEEDS:
        sm=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        per_seed[seed]=statistics.mean(sm[f]['gain_vs_neutral_guard'] for f in ('held_n6_zero_AB','held_n6_zero_AB_highcost'))
        print('PER_SEED seed=%d target_gain=%+.6f'%(seed,per_seed[seed]),flush=True)
    z=('held_n6_zero_AB','held_n6_zero_AB_highcost')
    gain=statistics.mean(summary[f]['gain_vs_neutral_guard'] for f in z)
    print('TARGET_MEAN_GAIN_VS_N_GUARD=%+.6f'%gain,flush=True)
    vals=tuple(per_seed.values())
    half=4.30265273*statistics.stdev(vals)/math.sqrt(3)
    print('DESCRIPTIVE_3SEED_T95_CI=[%+.6f,%+.6f]'%(gain-half,gain+half),flush=True)
    gates=preregistered_gates(summary,per_seed,True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gates,sort_keys=True),flush=True)
    status='LEARNED_SYNTHETIC_ZERO_INFORMATION_DOMINANCE_GENERALIZATION_QUAL' if all(gates.values()) else 'LEARNED_SYNTHETIC_ZERO_INFORMATION_DOMINANCE_GENERALIZATION_NONQUAL'
    print('SCIENTIFIC_DISPOSITION='+status,flush=True)
    return status


def main():report(run_study())

if __name__=='__main__':main()
