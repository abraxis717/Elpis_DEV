"""R20N0O: public-only, bounded admission of frozen two-read option.

This is a *stratified causal diagnostic*, not a dominance theorem and not a
learned selector. No hidden latent, sampled signs or exact VOI at inference.
Cardinality rule and gates frozen before any prospective episode.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,random,statistics
from .voi_reference import PublicScene,PublicSource
from .trace_bridge import EvidenceTrace,execute_ordered
from .rollout_audit import sample_world
from .matched_action_gain import LearnedPolicy,public_pair_policy,generate_scene
from .n0g_neutral_dominance import NoNeutralReads,neutral_stats
from .n0m_two_read_option import PublicOption,public_pair_indices
from .n0k_informative_address import scene_for as scene_k
from .n0j_cardinality_transfer import scene_for as scene_j

COUNT_THRESHOLD=8
NEW_FAMILIES=('n7_informative','n9_informative','n10_informative','n10_expensive')
K_FAMILIES=('n8_informative','n12_informative','n16_informative')
J_FAMILIES=('n8_neutral_four','n8_one_neutral','n12_neutral_eight','n16_neutral_twelve','n6_neutral_back')
FAMILIES_O=('n6_iid_alias',*NEW_FAMILIES,*K_FAMILIES,*J_FAMILIES,'weak_negative','redundant_negative')
TARGETS=('n7_informative','n9_informative','n10_informative','n8_informative','n12_informative','n16_informative')
ARMS=('learned_guard','always_option','info_gate','total_gate','info_terminal','pair')


def scene_for(seed:int,family:str)->PublicScene:
    if not isinstance(seed,int) or seed<0:raise ValueError('invalid scene seed')
    if family=='n6_iid_alias':return scene_k(seed,'n6_informative')
    if family in K_FAMILIES:return scene_k(seed,family)
    if family in J_FAMILIES:return scene_j(seed,family)
    if family=='weak_negative':return generate_scene(seed,'weak')
    if family=='redundant_negative':return generate_scene(seed,'redundant')
    if family not in NEW_FAMILIES:raise ValueError('invalid family')
    rng=random.Random(seed)
    n=int(family.split('_')[0][1:])
    cost=.16 if family=='n10_expensive' else .045
    roles=['A']*(n//2)+['B']*(n-n//2)
    src=[PublicSource(role,rng.uniform(.55,.99),cost) for role in roles]
    rng.shuffle(src)
    return PublicScene(tuple(src),max_reads=4)


def eligible(scene:PublicScene,mode:str)->bool:
    """Public ex-ante coarse test; no learned score, no sampled observations.

    Informative cardinality and total cardinality are *competing heuristics*.
    Both also demand a strictly profitable public two-read reference plan.
    """
    if mode not in ('info','total'):raise ValueError('invalid admission mode')
    if scene.max_reads<2:return False
    n=sum(s.role in ('A','B') for s in scene.sources) if mode=='info' else len(scene.sources)
    if n<COUNT_THRESHOLD:return False
    pair=public_pair_indices(scene)
    return pair is not None and pair[2]>.30+1e-11


@dataclass(frozen=True)
class SceneConditionalOption:
    base:object
    option:object
    mode:str
    def __post_init__(self):
        if self.mode not in ('info','total'):raise ValueError('unknown mode')
    def score(self,scene:PublicScene,trace:EvidenceTrace):
        trace.validate(scene)
        return (self.option if eligible(scene,self.mode) else self.base).score(scene,trace)


def policies(model):
    base=NoNeutralReads(LearnedPolicy(model))
    option=PublicOption(base,root=True,pair_start=True,completion=True)
    terminal=PublicOption(base,root=True,pair_start=True,completion=True,exit_after_pair=True)
    return {
      'learned_guard':base,
      'always_option':option,
      'info_gate':SceneConditionalOption(base,option,'info'),
      'total_gate':SceneConditionalOption(base,option,'total'),
      'info_terminal':SceneConditionalOption(base,terminal,'info'),
    }


def fresh_worlds(seed:int,*,count:int=96,families=FAMILIES_O):
    if type(seed) is not int or seed<0 or type(count) is not int or not 2<=count<=128:
        raise ValueError('invalid bounded bank specification')
    if not families or len(set(families))!=len(families) or any(f not in FAMILIES_O for f in families):
        raise ValueError('invalid or duplicated family list')
    for family in families:
        fi=FAMILIES_O.index(family)
        for episode in range(count):
            scene_seed=seed*15485867 + fi*32452843 + episode*49979687 + 7027
            world_seed=seed*1000003 + fi*1000033 + episode*1000211 + 8119
            scene=scene_for(scene_seed,family)
            world=sample_world(scene,random.Random(world_seed))
            yield family,episode,scene,world


def paired_eval(model,seed:int,*,count:int=96,families=FAMILIES_O):
    pol=policies(model)
    rows=[]
    for family,episode,scene,world in fresh_worlds(seed,count=count,families=families):
        pair,_=public_pair_policy(scene,world)
        row={'seed':seed,'family':family,'episode':episode,'pair':pair,
             'n_informative':sum(s.role in ('A','B') for s in scene.sources),
             'n_total':len(scene.sources),
             'eligible_info':int(eligible(scene,'info')),
             'eligible_total':int(eligible(scene,'total'))}
        for name,policy in pol.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),policy,selection_mode='joint_mask')
            stat=neutral_stats(scene,actions)
            if stat['neutral_reads']!=0 or not math.isfinite(reward) or not 0<=stat['total_reads']<=4:
                raise AssertionError('inference safety invariant')
            row[name]=reward
            row[name+'_reads']=stat['total_reads']
            row[name+'_root']=actions[0]
            row[name+'_completed']=int({'A','B'}.issubset(
                scene.sources[int(a[5:-1])].role for a in actions if a.startswith('READ(')))
        # A structurally ineligible option must be EXACTLY equivalent to baseline.
        if not row['eligible_info']:
            for suffix in ('','_reads','_root','_completed'):
                if row['info_gate'+suffix]!=row['learned_guard'+suffix] or row['info_terminal'+suffix]!=row['learned_guard'+suffix]:
                    raise AssertionError('information gate changed an ineligible scene')
        if not row['eligible_total']:
            for suffix in ('','_reads','_root','_completed'):
                if row['total_gate'+suffix]!=row['learned_guard'+suffix]:
                    raise AssertionError('total gate changed an ineligible scene')
        row['delta_info']=row['info_gate']-row['learned_guard']
        row['delta_total']=row['total_gate']-row['learned_guard']
        row['delta_always']=row['always_option']-row['learned_guard']
        rows.append(row)
    return rows


def summary(rows):
    if not rows:raise ValueError('empty evaluation')
    out={}
    for fam in FAMILIES_O:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        x={'n':len(sub),'eligible_info':statistics.mean(r['eligible_info'] for r in sub),
           'eligible_total':statistics.mean(r['eligible_total'] for r in sub),
           'n_informative':sub[0]['n_informative'],'n_total':sub[0]['n_total']}
        for name in ARMS:
            x[name]=statistics.mean(r[name] for r in sub)
            if name!='pair':
                x[name+'_reads']=statistics.mean(r[name+'_reads'] for r in sub)
                x[name+'_completed']=statistics.mean(r[name+'_completed'] for r in sub)
        for mode in ('always','info','total'):
            k={'always':'always_option','info':'info_gate','total':'total_gate'}[mode]
            x['gain_'+mode]=x[k]-x['learned_guard']
            x['gap_'+mode+'_vs_pair']=x[k]-x['pair']
        x['gain_terminal']=x['info_terminal']-x['learned_guard']
        out[fam]=x
    return out


def gates(fam:dict,per_seed:dict[int,float],historical_ok:bool)->dict[str,bool]:
    """Frozen exploratory promotion. No post-hoc family tuning."""
    needed=set(FAMILIES_O)
    if not needed<=set(fam) or set(per_seed)!={11,23,37}:raise ValueError('missing scientific panels')
    target=[fam[f] for f in TARGETS if f!='n7_informative'] # n7 is boundary negative control
    avg=lambda field:statistics.mean(s[field] for s in target)
    n6=fam['n6_iid_alias']; n16=fam['n16_informative']
    return {
      'historical_n0i_weights_3of3':bool(historical_ok),
      'n6_exact_policy_nonintervention':abs(n6['gain_info'])<1e-12,
      'n7_exact_policy_nonintervention':abs(fam['n7_informative']['gain_info'])<1e-12,
      'weak_abstention':fam['weak_negative']['info_gate']>=.299,
      'redundant_abstention':fam['redundant_negative']['info_gate']>=.299,
      'n8_info_option_exposed':fam['n8_informative']['eligible_info']>=.15,
      'n10_info_option_exposed':fam['n10_informative']['eligible_info']>=.15,
      'n16_info_option_exposed':n16['eligible_info']>=.50,
      'n16_info_gain_ge_0_10':n16['gain_info']>=.10,
      'n16_info_pair_gap_ge_minus_0_12':n16['gap_info_vs_pair']>=-.12,
      'info_target_mean_gain_ge_0_025':avg('gain_info')>=.025,
      'info_target_wins_ge_3of5':sum(s['gain_info']>0 for s in target)>=3,
      'info_target_worst_regression_ge_minus_0_035':min(s['gain_info'] for s in target)>=-.035,
      'seeds_mean_gain_positive_2of3':sum(v>0 for v in per_seed.values())>=2,
      'n16_neutral_not_regressed':fam['n16_neutral_twelve']['gain_info']>=-1e-12,
      'n10_expensive_regression_ge_minus_0_02':fam['n10_expensive']['gain_info']>=-.02,
    }
