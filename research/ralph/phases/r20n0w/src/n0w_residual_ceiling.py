"""R20N0W: diagnostic-only exact residual VOI after a qualified public A/B pair.

Imports a pinned R20N0V parent at runtime. Offline exact value MUST NOT be
used as an inference policy. No learned models, hidden outcomes, or persistence.
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, statistics, sys
from dataclasses import dataclass
from pathlib import Path

from src.voi_reference import (PublicScene, PublicSource, PublicState,
  ExactVOI, expected_terminal, feasible_after, predictive_sign_probability)
from src.n0v_independent_reference import best_pair, guard, pair_return

SCENE_STREAMS=(20116901, 20116913, 20116937)
PER_FAMILY=24
FAMILIES=('n8_informative','n10_informative','n12_informative','n16_informative',
          'n8_cheap_repeat','n12_cheap_repeat','n10_expensive','n8_asymmetric',
          'n7_nonintervention','n8_neutral_guard','n8_perfect','n8_max2')
TARGETS=('n8_informative','n10_informative','n12_informative','n16_informative',
         'n8_cheap_repeat','n12_cheap_repeat','n10_expensive','n8_asymmetric')
CONTROLS=tuple(f for f in FAMILIES if f not in TARGETS)
MAX_EXACT_NODES=80000


def scene_for(seed:int,family:str)->PublicScene:
    if type(seed) is not int or seed<0 or family not in FAMILIES:raise ValueError('invalid scene request')
    rng=random.Random(seed)
    n=int(family.split('_')[0][1:])
    if family=='n8_neutral_guard': roles=['A']*3+['B']*3+['N']*2
    else:roles=['A']*(n//2)+['B']*(n-n//2)
    rng.shuffle(roles)
    sources=[]
    for i,role in enumerate(roles):
        if role=='N':p=.5;cost=.045
        elif family=='n8_perfect':p=1.;cost=.045
        elif family=='n8_asymmetric':p=rng.uniform(.60,.99) if role=='A' else rng.uniform(.55,.90);cost=.045
        elif family=='n10_expensive':p=rng.uniform(.72,.96);cost=.16
        elif 'cheap_repeat' in family:p=rng.uniform(.68,.94);cost=.005
        else:p=rng.uniform(.67,.95);cost=.045
        sources.append(PublicSource(role,p,cost))
    return PublicScene(tuple(sources), max_reads=2 if family=='n8_max2' else 4)


def one_step_value(scene:PublicScene,state:PublicState):
    """Exact single-additional-read Bayes return, excluding sunk pair costs."""
    stop,_=expected_terminal(scene,state)
    best=stop;action='EXIT'
    for i,s in enumerate(scene.sources):
        if s.role=='N' or not feasible_after(scene,state,i):continue
        p=predictive_sign_probability(scene,state,i)
        qp=expected_terminal(scene,state.append(scene,i,+1))[0] if p>0. else 0.
        qn=expected_terminal(scene,state.append(scene,i,-1))[0] if p<1. else 0.
        value=-s.cost+p*qp+(1-p)*qn
        if value>best+1e-11:best,action=value,f'READ({i})'
    return best,action


def audit(scene:PublicScene):
    """Four pair-observation branches are equally likely under symmetric independent A/B priors."""
    plan=best_pair(scene)
    if plan is None or not guard(scene):
        return {'eligible':0,'pair':.30,'one_gain':0.,'two_gain':0.,
                'fourth_gain':0.,'positive_branches':0,'first_recommend_read':0,
                'nodes':0,'terminal':.30,'after_two':.30}
    a,b=plan.a,plan.b
    stops=[];one=[];two=[];continue_count=0;nodes=0
    for sa in (-1,+1):
        for sb in (-1,+1):
            st=PublicState().append(scene,a,sa).append(scene,b,sb)
            stop,_=expected_terminal(scene,st)
            one_val,_=one_step_value(scene,st)
            exact=ExactVOI(scene,MAX_EXACT_NODES).solve(st)
            if exact.value+1e-10<one_val or one_val+1e-10<stop:
                raise AssertionError('exact residual value monotonicity')
            stops.append(stop);one.append(one_val);two.append(exact.value)
            continue_count+=int(exact.choice.startswith('READ('))
            nodes+=exact.visited_states
    base=(sum(stops)/4)-scene.sources[a].cost-scene.sources[b].cost
    if abs(base-plan.expected_return)>1e-9:
        raise AssertionError('independent public pair return disagrees with posterior reference')
    one_gain=(sum(one)-sum(stops))/4
    two_gain=(sum(two)-sum(stops))/4
    if two_gain+1e-10<one_gain or one_gain< -1e-10:raise AssertionError('negative residual gain')
    return {'eligible':1,'pair':base,'one_gain':one_gain,'two_gain':two_gain,
            'fourth_gain':two_gain-one_gain,'positive_branches':continue_count,
            'first_recommend_read':int(continue_count>0),'nodes':nodes,
            'terminal':sum(stops)/4,'after_two':sum(two)/4}


def fresh_seed(stream:int,family:str,index:int)->int:
    if stream not in SCENE_STREAMS or family not in FAMILIES or not 0<=index<PER_FAMILY:
        raise ValueError('prospective bank specification')
    # Fixed bank; deterministic, independent of all inherited phase seeds.
    return stream*15485867+FAMILIES.index(family)*32452843+index*49979687+38041


def summarize(rows:list[dict]):
    if len(rows)!=len(SCENE_STREAMS)*len(FAMILIES)*PER_FAMILY:raise AssertionError('bank incomplete')
    if len({(r['stream'],r['family'],r['index']) for r in rows})!=len(rows):raise AssertionError('duplicates')
    family={}
    for fam in FAMILIES:
        sub=[r for r in rows if r['family']==fam]
        family[fam]={k:round(statistics.mean(r[k] for r in sub),9) for k in
          ('eligible','pair','one_gain','two_gain','fourth_gain','positive_branches')}
        family[fam]['scenes']=len(sub)
    stream={}
    for s in SCENE_STREAMS:
        sub=[r for r in rows if r['stream']==s and r['family'] in TARGETS]
        stream[s]=round(statistics.mean(r['two_gain'] for r in sub),9)
    targets=[r for r in rows if r['family'] in TARGETS]
    gain=statistics.mean(r['two_gain'] for r in targets)
    worst=min(stream.values())
    # Stream-level descriptive CI, not independently trained model CI.
    se=statistics.stdev(stream.values())/math.sqrt(len(stream))
    ci=[round(gain-4.302653*se,9),round(gain+4.302653*se,9)]
    checks={
      'all_controls_zero':all(r['two_gain']==0 and r['one_gain']==0 for r in rows if r['family'] in CONTROLS),
      'nonnegative_residual':all(r['two_gain']>=-1e-10 and r['fourth_gain']>=-1e-10 for r in rows),
      'finite_bounded':all(math.isfinite(r['two_gain']) and r['two_gain']<=1.3 for r in rows),
      'cost_and_horizon_respected':all(0<=r['nodes']<=4*MAX_EXACT_NODES for r in rows),
      'complete_bank':True,
    }
    diag={'material_target_gain_ge_0_010':gain>=.010,
          'material_gain_2of3_streams':sum(v>=.005 for v in stream.values())>=2,
          'positive_exposure':sum(r['positive_branches']>0 for r in targets)>0}
    return family,stream,{'target_mean_two_gain':round(gain,9),
         'target_mean_one_gain':round(statistics.mean(r['one_gain'] for r in targets),9),
         'target_mean_fourth_gain':round(statistics.mean(r['fourth_gain'] for r in targets),9),
         'target_positive_scene_fraction':round(statistics.mean(r['two_gain']>1e-11 for r in targets),9),
         'target_scenes':len(targets),'all_scenes':len(rows),'stream_descriptive_t95_ci':ci,
         'worst_stream':worst},checks,diag


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pilot','evaluate'));args=p.parse_args()
    print('PHASE=R20N0W_EXACT_POST_PAIR_RESIDUAL_CEILING_R0',flush=True)
    if args.mode=='pilot':
        # Fixed mechanical fixtures only; no prospective evaluation seeds.
        for s in (scene_for(71,'n8_informative'),scene_for(139,'n8_cheap_repeat'),scene_for(233,'n8_max2')):
            x=audit(s);print('PILOT',json.dumps(x,sort_keys=True),flush=True)
        print('PILOT_STATUS=PASS',flush=True);return 0
    print('R20N0W_PROSPECTIVE_PUBLIC_BANK=CONSUMED_ON_EVALUATION_START_OR_ERROR',flush=True)
    print('EVAL_BEGIN',flush=True)
    rows=[]
    for stream in SCENE_STREAMS:
        for fam in FAMILIES:
            for index in range(PER_FAMILY):
                r=audit(scene_for(fresh_seed(stream,fam,index),fam))
                rows.append({'stream':stream,'family':fam,'index':index,**r})
            print('CHECKPOINT',f'stream={stream}',f'family={fam}',f'scenes={len(rows)}',flush=True)
    family,streams,total,checks,diag=summarize(rows)
    print('=== SEND BACK ===')
    for f,d in family.items():print('FAMILY',f,json.dumps(d,sort_keys=True))
    for s,v in streams.items():print('STREAM',s,'residual_gain='+str(v))
    print('RESIDUAL_CEILING',json.dumps(total,sort_keys=True))
    print('SAFETY_CHECKS',json.dumps(checks,sort_keys=True))
    print('DESCRIPTIVE_DIAGNOSTICS',json.dumps(diag,sort_keys=True))
    disposition=('SYNTHETIC_POST_PAIR_RESIDUAL_CEILING_DIAGNOSTIC_ONLY'
                 if all(checks.values()) else 'NONQUAL_SAFETY_CHECK_FAILURE')
    print('SCIENTIFIC_DISPOSITION='+disposition)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT')
    print('EXIT_STATUS='+str(0 if all(checks.values()) else 1))
    return 0 if all(checks.values()) else 1

if __name__=='__main__':raise SystemExit(main())
