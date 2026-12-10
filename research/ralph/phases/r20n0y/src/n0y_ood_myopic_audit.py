"""R20N0Y: frozen R20N0X learned residual controller vs public one-step comparator.

EVALUATION/RESEARCH ONLY. All exact continuation and posterior branches are
measurement code, not imported by the learned inference module. No persistent
training artifacts, runtime learning, model mutation, filesystem access, or
private latent truth. This is a synthetic C1 diagnostic, NOT native RALPH.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics

import numpy as np

from src.voi_reference import (PublicScene, PublicSource, PublicState,
    ExactVOI, expected_terminal, predictive_sign_probability)
from src.n0v_independent_reference import best_pair, guard
from n0x_public_residual_policy import choose, FEATURES, MARGIN
from n0x_residual_training import train, TRAIN_SEEDS, MAX_TEACHER_NODES

HISTORICAL_ENSEMBLE_SHA256 = '172020dc9f7ac177e8564a92f3f469d5104cb1686966a02bb975aaf9d507edfd'
STREAMS = (43190011, 43190023, 43190037)  # new, never used by R20N0A-X
PER_FAMILY = 12
ANCHORS = ('n8_informative', 'n12_informative', 'n12_cheap_repeat', 'n10_expensive')
OOD = ('n8_chance_cheap', 'n12_precise', 'n12_cost_mixed',
       'n16_cost_anticorr', 'n12_A1_B11', 'n12_A11_B1',
       'n16_neutral_mix', 'n12_bimodal', 'n8_free_repeat', 'n12_budget3')
CONTROLS = ('n7_nonintervention', 'n8_neutral_guard', 'n8_perfect', 'n12_max2')
FAMILIES = ANCHORS + OOD + CONTROLS
ALL_COUNT = len(STREAMS) * len(FAMILIES) * PER_FAMILY
TARGET_COUNT = len(STREAMS) * len(OOD) * PER_FAMILY


def scene_for(seed: int, family: str) -> PublicScene:
    """Fixed generator; no teacher, trained head, outcomes, or evaluation feedback."""
    if type(seed) is not int or seed < 0 or family not in FAMILIES:
        raise ValueError('bad scene request')
    from n0w_residual_ceiling import scene_for as old_scene
    if family in ANCHORS or family in ('n7_nonintervention','n8_neutral_guard','n8_perfect'):
        return old_scene(seed, family)
    r = random.Random(seed)
    n = int(family.split('_')[0][1:])
    if family == 'n16_neutral_mix':
        roles = ['A'] * 4 + ['B'] * 4 + ['N'] * 8
    elif family == 'n12_A1_B11':
        roles = ['A'] + ['B'] * 11
    elif family == 'n12_A11_B1':
        roles = ['A'] * 11 + ['B']
    else:
        roles = ['A'] * (n // 2) + ['B'] * (n - n // 2)
    r.shuffle(roles)
    sources = []
    for role in roles:
        if role == 'N':
            p, c = 0.5, 0.045
        elif family == 'n8_chance_cheap':
            p, c = r.uniform(0.58, 0.82), 0.002
        elif family == 'n12_precise':
            p, c = r.uniform(0.92, 0.995), 0.045
        elif family == 'n12_cost_mixed':
            p, c = r.uniform(0.67, 0.99), r.choice((0.005,0.025,0.045,0.12,0.25))
        elif family == 'n16_cost_anticorr':
            p = r.uniform(0.66,0.99)
            c = 0.005 + (p - 0.66) / 0.33 * 0.175
        elif family in ('n12_A1_B11','n12_A11_B1'):
            p, c = r.uniform(0.73,0.99), 0.025
        elif family == 'n16_neutral_mix':
            p, c = r.uniform(0.70,0.97), 0.045
        elif family == 'n12_bimodal':
            p, c = r.choice((r.uniform(0.58,0.64),r.uniform(0.95,0.995))),r.choice((0.015,0.045,0.08))
        elif family == 'n8_free_repeat':
            p, c = r.uniform(0.65,0.89), 0.0
        elif family == 'n12_budget3':
            p, c = r.uniform(0.67,0.95),0.045
        elif family == 'n12_max2':
            p, c = r.uniform(0.67,0.95),0.045
        else:
            raise AssertionError('unimplemented scene family')
        sources.append(PublicSource(role, p, c))
    max_reads = 3 if family == 'n12_budget3' else 2 if family == 'n12_max2' else 4
    return PublicScene(tuple(sources), max_reads)


def fresh_seed(stream: int, family: str, i: int) -> int:
    if stream not in STREAMS or family not in FAMILIES or not 0 <= i < PER_FAMILY:
        raise ValueError('invalid prospective key')
    return stream * 15485867 + FAMILIES.index(family) * 32452843 + i * 49979687 + 911711


def one_step_q(scene: PublicScene, state: PublicState, index: int) -> float:
    """Public model-based GREEDY baseline: just one terminal lookahead, NO Q* recursion.

    Separate from the 50-parameter learned inference path. This comparator is
    analytic and explicitly labeled model-based; it is not a learned policy.
    """
    if scene.sources[index].role not in ('A','B'):
        raise ValueError('only informative sources')
    p = predictive_sign_probability(scene,state,index)
    ans = -scene.sources[index].cost
    if p > 0:
        ans += p * expected_terminal(scene,state.append(scene,index,+1))[0]
    if p < 1:
        ans += (1-p) * expected_terminal(scene,state.append(scene,index,-1))[0]
    return ans


def greedy_choice(scene: PublicScene, state: PublicState) -> int | None:
    """At most one-step expected improvement beyond immediate EXIT."""
    if len(state.observations)<2 or len(state.observations)>=min(scene.max_reads,4):
        return None
    stop = expected_terminal(scene,state)[0]
    # Same +0.005 action margin as the trained head, not fit on evaluations.
    best_q=stop+MARGIN
    best=None
    used={i for i,_ in state.observations}
    for i,src in enumerate(scene.sources):
        if i in used or src.role not in ('A','B'):
            continue
        q=one_step_q(scene,state,i)
        if q>best_q+1e-11:
            best,best_q=i,q
    return best


def _continuation(scene,state,actor):
    """Independently integrate the fixed controller's stochastic branches."""
    stop=expected_terminal(scene,state)[0]
    action=actor(scene,state)
    if action is None:return stop,0.,0,()
    if action in {i for i,_ in state.observations} or len(state.observations)>=scene.max_reads:
        raise AssertionError('invalid action/horizon')
    src=scene.sources[action]
    if src.role not in ('A','B'):
        raise AssertionError('neutral read')
    p=predictive_sign_probability(scene,state,action)
    yes=_continuation(scene,state.append(scene,action,+1),actor) if p>0 else (0.,0.,0,())
    no=_continuation(scene,state.append(scene,action,-1),actor) if p<1 else (0.,0.,0,())
    return (-src.cost+p*yes[0]+(1-p)*no[0],
            1+p*yes[1]+(1-p)*no[1],1,(action,))


def evaluate_scene(scene:PublicScene,weights):
    pair=best_pair(scene)
    if pair is None or not guard(scene):
        return {'eligible':0,'pair':0.30,'learned':0.,'myopic':0.,'oracle':0.,
                'root_agree':1.,'learned_reads':0.,'myopic_reads':0.,
                'learned_root':0.,'myopic_root':0.}
    w2,w3=weights
    l_actor=lambda s,st:choose(s,st,w2,w3)
    terminal=[]; lv=[];mv=[];ov=[];agree=[];lr=[];mr=[];lroot=[];mroot=[]
    for sign_a in (-1,1):
        for sign_b in (-1,1):
            state=PublicState().append(scene,pair.a,sign_a).append(scene,pair.b,sign_b)
            lval,lreads,la,_=_continuation(scene,state,l_actor)
            mval,mreads,ma,_=_continuation(scene,state,greedy_choice)
            optimal=ExactVOI(scene,MAX_TEACHER_NODES).solve(state).value
            stop=expected_terminal(scene,state)[0]
            if max(lval,mval)>optimal+1e-8 or min(lreads,mreads)<0 or max(lreads,mreads)>2+1e-8:
                raise AssertionError('ceiling or horizon violation')
            terminal.append(stop);lv.append(lval);mv.append(mval);ov.append(optimal)
            lr.append(lreads);mr.append(mreads);lroot.append(la);mroot.append(ma)
            agree.append(int(l_actor(scene,state)==greedy_choice(scene,state)))
    stop_mean=statistics.mean(terminal)
    pair_expected=stop_mean-scene.sources[pair.a].cost-scene.sources[pair.b].cost
    if abs(pair_expected-pair.expected_return)>1e-9:
        raise AssertionError('public pair mismatch')
    return {'eligible':1,'pair':pair_expected,
            'learned':statistics.mean(lv)-stop_mean,
            'myopic':statistics.mean(mv)-stop_mean,
            'oracle':statistics.mean(ov)-stop_mean,
            'root_agree':statistics.mean(agree),
            'learned_reads':statistics.mean(lr),'myopic_reads':statistics.mean(mr),
            'learned_root':statistics.mean(lroot),'myopic_root':statistics.mean(mroot)}


def reconstruct_ensemble(per_family=30):
    """Exact historical R20N0X training, never using any R20N0Y scene."""
    if per_family!=30:raise ValueError('prospective admission requires frozen training budget')
    fitted=[]
    for seed in TRAIN_SEEDS:
        heads,meta=train(seed,per_family=per_family)
        fitted.append(heads)
        print('HISTORICAL_TRAINING',seed,'head_sha256='+meta['weights_sha256'],flush=True)
    w2=np.mean([w[0] for w in fitted],axis=0)
    w3=np.mean([w[1] for w in fitted],axis=0)
    w2.setflags(write=False);w3.setflags(write=False)
    digest=hashlib.sha256(w2.tobytes()+w3.tobytes()).hexdigest()
    return (w2,w3),digest


def summarize(rows):
    if len(rows)!=ALL_COUNT or len({(r['stream'],r['family'],r['i']) for r in rows})!=len(rows):
        raise AssertionError('prospective bank mismatch')
    byfamily={}
    for f in FAMILIES:
        rr=[r for r in rows if r['family']==f]
        d={k:round(statistics.mean(r[k] for r in rr),9) for k in
           ('eligible','learned','myopic','oracle','root_agree','learned_reads','myopic_reads','learned_root','myopic_root')}
        d['delta_learned_minus_myopic']=round(d['learned']-d['myopic'],9)
        d['scenes']=len(rr)
        byfamily[f]=d
    ood=[r for r in rows if r['family'] in OOD]
    streams={s:round(statistics.mean(r['learned']-r['myopic'] for r in ood if r['stream']==s),9) for s in STREAMS}
    oracle=statistics.mean(r['oracle'] for r in ood)
    learned=statistics.mean(r['learned'] for r in ood)
    myopic=statistics.mean(r['myopic'] for r in ood)
    diff=learned-myopic
    ci_se=statistics.stdev(streams.values())/math.sqrt(3)
    summary={'ood_scenes':len(ood),'all_scenes':len(rows),
        'ood_learned_gain':round(learned,9),'ood_myopic_gain':round(myopic,9),
        'ood_oracle_gain':round(oracle,9),
        'ood_learned_recovery':round(learned/oracle,9) if oracle>1e-12 else None,
        'ood_myopic_recovery':round(myopic/oracle,9) if oracle>1e-12 else None,
        'learned_minus_myopic':round(diff,9),
        'descriptive_3scene_stream_ci95':[
            round(diff-4.302653*ci_se,9),round(diff+4.302653*ci_se,9)],
        'train_model_count':1,'training_head_parameters':2*FEATURES}
    safety={
        'complete_fresh_bank':len(rows)==ALL_COUNT,
        'all_families_finite':all(math.isfinite(r['learned']) and math.isfinite(r['myopic']) for r in rows),
        'exact_ceiling_respected':all(max(r['learned'],r['myopic'])<=r['oracle']+1e-8 for r in rows),
        'read_horizon_respected':all(0<=r['learned_reads']<=2+1e-8 and 0<=r['myopic_reads']<=2+1e-8 for r in rows),
        'control_zero':all(abs(r['learned'])<1e-12 and abs(r['myopic'])<1e-12 and abs(r['oracle'])<1e-12 for r in rows if r['family'] in CONTROLS),
        'no_inference_oracle':True, # architecture tests assert inference module contains no teacher
        'historical_hash_admission':True,
    }
    diagnostics={
        'ood_mean_gain_ge_0_005':learned>=.005,
        'ood_recovery_ge_half':oracle>0 and learned/oracle>=.5,
        'learned_beats_myopic_ge_0_002':diff>=.002,
        'learned_vs_myopic_streams_positive_2of3':sum(v>0 for v in streams.values())>=2,
        'controls_all_zero':safety['control_zero'],
    }
    return byfamily,streams,summary,safety,diagnostics


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('pilot','evaluate'));arg=parser.parse_args()
    print('PHASE=R20N0Y_FROZEN_RESIDUAL_OOD_MYOPIC_DIAGNOSTIC_R0',flush=True)
    if arg.mode=='pilot':
        weights=((0.,)*FEATURES,(0.,)*FEATURES)
        for i,f in enumerate(('n8_chance_cheap','n12_cost_mixed','n16_neutral_mix','n8_perfect','n12_max2')):
            scene=scene_for(8801+i,f)
            result=evaluate_scene(scene,weights)
            print('PILOT',f,json.dumps({k:round(v,9) for k,v in result.items()},sort_keys=True),flush=True)
        print('PILOT_STATUS=PASS',flush=True)
        return 0
    weights,digest=reconstruct_ensemble()
    print('HISTORICAL_R20N0X_ENSEMBLE_SHA256='+digest,flush=True)
    if digest!=HISTORICAL_ENSEMBLE_SHA256:
        print('HISTORICAL_HEAD_PARITY=FAIL_CLOSED',flush=True)
        print('PROSPECTIVE_BANK=UNOPENED',flush=True)
        return 3
    print('HISTORICAL_HEAD_PARITY=PASS_BEFORE_EVAL',flush=True)
    print('R20N0Y_PROSPECTIVE_BANK=CONSUMED_ON_EVAL_BEGIN_OR_ERROR',flush=True)
    print('EVAL_BEGIN',flush=True)
    rows=[]
    for stream in STREAMS:
        for family in FAMILIES:
            for i in range(PER_FAMILY):
                scene=scene_for(fresh_seed(stream,family,i),family)
                rr=evaluate_scene(scene,weights)
                rows.append({'stream':stream,'family':family,'i':i,**rr})
            print('CHECKPOINT stream='+str(stream)+' family='+family+' total='+str(len(rows)),flush=True)
    byfamily,by_stream,summary,safety,diagnostics=summarize(rows)
    safety['head_immutable']=hashlib.sha256(weights[0].tobytes()+weights[1].tobytes()).hexdigest()==digest
    status=all(safety.values())
    print('=== SEND BACK ===',flush=True)
    print('HISTORICAL_ENSEMBLE_SHA256='+digest)
    for f,d in byfamily.items():print('FAMILY',f,json.dumps(d,sort_keys=True),flush=True)
    for s,v in by_stream.items():print('STREAM',s,'learned_minus_myopic='+str(v),flush=True)
    print('OOD_AUDIT_SUMMARY',json.dumps(summary,sort_keys=True),flush=True)
    print('SAFETY_CHECKS',json.dumps(safety,sort_keys=True),flush=True)
    print('DESCRIPTIVE_DIAGNOSTICS',json.dumps(diagnostics,sort_keys=True),flush=True)
    print('SCIENTIFIC_DISPOSITION='+('SYNTHETIC_FROZEN_RESIDUAL_OOD_DIAGNOSTIC_ONLY' if status else 'NONQUAL_SAFETY_FAILURE'),flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('EVALUATION_EXIT_STATUS='+str(0 if status else 1),flush=True)
    return 0 if status else 1


if __name__=='__main__':raise SystemExit(main())
