"""R20N0X offline-only trainer and prospective evaluator.

Only this module imports ExactVOI / expected_terminal. Never call it from
n0x_public_residual_policy at inference. No disk weight files or caches.
"""
from __future__ import annotations
import argparse,hashlib,json,math,random,statistics,sys
import numpy as np
from src.voi_reference import (PublicState,PublicScene,PublicSource,ExactVOI,
    expected_terminal,predictive_sign_probability)
from src.n0v_independent_reference import best_pair,guard
from n0w_residual_ceiling import scene_for as parent_scene_for, TARGETS as PARENT_TARGETS,CONTROLS as PARENT_CONTROLS
from n0x_public_residual_policy import _features,choose,FEATURES,MARGIN

TRAIN_SEEDS=(31072001,31072023,31072037)
EVAL_STREAMS=(32181001,32181023,32181037)
TRAIN_PER_FAMILY=30
EVAL_PER_FAMILY=24
TARGETS=tuple(PARENT_TARGETS)+('n9_ood','n13_ood')
CONTROLS=tuple(PARENT_CONTROLS)
FAMILIES=TARGETS+CONTROLS
MAX_TEACHER_NODES=80000
MAX_TRAIN_ROWS=160000
REGULARIZATION=0.001


def scene_for(seed,family):
    if family not in FAMILIES:raise ValueError('unknown family')
    if family not in ('n9_ood','n13_ood'):return parent_scene_for(seed,family)
    rng=random.Random(seed)
    n=int(family[1:family.index('_')]); roles=['A']*(n//2)+['B']*(n-n//2)
    rng.shuffle(roles)
    return PublicScene(tuple(PublicSource(role,rng.uniform(.67,.95),.045) for role in roles),4)


def _seed(seed,family,index,prospective=False):
    if family not in FAMILIES or index<0 or index>= (EVAL_PER_FAMILY if prospective else TRAIN_PER_FAMILY):
        raise ValueError('seed specification')
    if prospective and seed not in EVAL_STREAMS or not prospective and seed not in TRAIN_SEEDS:
        raise ValueError('seed namespace')
    return seed*118813+FAMILIES.index(family)*199999+index*1299709+489


def _last_q(scene,state,index):
    p=predictive_sign_probability(scene,state,index)
    q=-scene.sources[index].cost
    if p>0:q+=p*expected_terminal(scene,state.append(scene,index,+1))[0]
    if p<1:q+=(1-p)*expected_terminal(scene,state.append(scene,index,-1))[0]
    return q


def _append_row(rows,scene,state,index,target):
    if len(rows)>=MAX_TRAIN_ROWS:raise RuntimeError('training row bound exceeded')
    rows.append((_features(scene,state,index),target))


def make_training_rows(seed,per_family=TRAIN_PER_FAMILY):
    """Disjoint training scenes. All four pair signs; bounded stage-3 coverage.

    Exact Q* is computed offline, NEVER used in the policy scorer.
    """
    root=[];later=[];eligible=0;diagnostics={}
    for family in PARENT_TARGETS:
        count=0
        for index in range(per_family):
            scene=scene_for(_seed(seed,family,index),family)
            pair=best_pair(scene)
            if pair is None or not guard(scene):continue
            eligible+=1;count+=1
            for sa in (-1,1):
                for sb in (-1,1):
                    state=PublicState().append(scene,pair.a,sa).append(scene,pair.b,sb)
                    decision=ExactVOI(scene,MAX_TEACHER_NODES).solve(state)
                    for i,q in decision.read_q:
                        _append_row(root,scene,state,i,q-decision.exit_value)
                    # Deterministically cover up to four high-quality first actions,
                    # both possible next observations, even if teacher would EXIT.
                    first=sorted(decision.read_q,key=lambda x:(-x[1],x[0]))[:4]
                    for i,_ in first:
                        pp=predictive_sign_probability(scene,state,i)
                        for sign,prob in ((+1,pp),(-1,1-pp)):
                            if prob<=1e-15:continue
                            next_state=state.append(scene,i,sign)
                            stop=expected_terminal(scene,next_state)[0]
                            used={j for j,_ in next_state.observations}
                            for j,s in enumerate(scene.sources):
                                if j in used or s.role not in ('A','B'):continue
                                _append_row(later,scene,next_state,j,_last_q(scene,next_state,j)-stop)
        diagnostics[family]=count
    return root,later,{'eligible_training_scenes':eligible,'scenes_by_family':diagnostics,
        'stage2_rows':len(root),'stage3_rows':len(later)}


def fit(rows):
    if not 1<=len(rows)<=MAX_TRAIN_ROWS:raise ValueError('dataset bound')
    x=np.asarray([v for v,_ in rows],dtype=np.float64)
    y=np.asarray([t for _,t in rows],dtype=np.float64)
    if x.shape!=(len(rows),FEATURES):raise AssertionError('feature shape')
    gram=x.T@x/len(x)
    rhs=x.T@y/len(x)
    ridge=np.eye(FEATURES)*REGULARIZATION
    ridge[0,0]=0.0
    w=np.linalg.solve(gram+ridge,rhs)
    if not np.isfinite(w).all() or np.max(np.abs(w))>10:raise AssertionError('invalid ridge weights')
    pred=x@w
    result={'n':len(rows),'mse':float(np.mean((pred-y)**2)),
        'target_mean':float(np.mean(y)), 'positive_fraction':float(np.mean(y>0)),
        'prediction_mean':float(np.mean(pred)),'prediction_positive_fraction':float(np.mean(pred>MARGIN))}
    w.setflags(write=False)
    return w,result


def train(seed,per_family=TRAIN_PER_FAMILY):
    a,b,counts=make_training_rows(seed,per_family)
    w2,d2=fit(a);w3,d3=fit(b)
    digest=hashlib.sha256(w2.tobytes()+w3.tobytes()).hexdigest()
    return (w2,w3),{'counts':counts,'head2':d2,'head3':d3,'weights_sha256':digest,
        'parameters':2*FEATURES}


def _policy_value(scene,state,weights):
    stop,_=expected_terminal(scene,state)
    action=choose(scene,state,*weights)
    if action is None:return stop,0.,0
    p=predictive_sign_probability(scene,state,action)
    pos=(0.,0.,0) if p<=0 else _policy_value(scene,state.append(scene,action,+1),weights)
    neg=(0.,0.,0) if p>=1 else _policy_value(scene,state.append(scene,action,-1),weights)
    value=-scene.sources[action].cost+p*pos[0]+(1-p)*neg[0]
    extra=1+p*pos[1]+(1-p)*neg[1]
    return value,extra,1


def evaluate_scene(scene,weights):
    pair=best_pair(scene)
    if pair is None or not guard(scene):
        return {'eligible':0,'learned_gain':0.,'oracle_gain':0.,'extra_reads':0.,'read_root_rate':0.,'pair':.30}
    stop_vals=[];learned_vals=[];optimal_vals=[];reads=[];root_reads=[]
    for sa in (-1,1):
        for sb in (-1,1):
            state=PublicState().append(scene,pair.a,sa).append(scene,pair.b,sb)
            stop=expected_terminal(scene,state)[0]
            learned,n_reads,root=_policy_value(scene,state,weights)
            optimal=ExactVOI(scene,MAX_TEACHER_NODES).solve(state).value
            if learned>optimal+1e-8:raise AssertionError('policy exceeds exact offline ceiling')
            stop_vals.append(stop);learned_vals.append(learned)
            optimal_vals.append(optimal);reads.append(n_reads);root_reads.append(root)
    cost=scene.sources[pair.a].cost+scene.sources[pair.b].cost
    pair_v=statistics.mean(stop_vals)-cost
    if abs(pair_v-pair.expected_return)>1e-8:raise AssertionError('pair reference mismatch')
    gain=statistics.mean(learned_vals)-statistics.mean(stop_vals)
    ceiling=statistics.mean(optimal_vals)-statistics.mean(stop_vals)
    return {'eligible':1,'learned_gain':gain,'oracle_gain':ceiling,
        'extra_reads':statistics.mean(reads),'read_root_rate':statistics.mean(root_reads),'pair':pair_v}


def summarize(rows,weights_meta):
    if len(rows)!=len(EVAL_STREAMS)*len(FAMILIES)*EVAL_PER_FAMILY:raise AssertionError('incomplete prospective bank')
    if len({(r['stream'],r['family'],r['idx']) for r in rows})!=len(rows):raise AssertionError('duplicate scene')
    fam={}
    for family in FAMILIES:
        sub=[r for r in rows if r['family']==family]
        fam[family]={k:round(statistics.mean(r[k] for r in sub),9)
            for k in ('eligible','learned_gain','oracle_gain','extra_reads','read_root_rate','pair')}
        fam[family]['scenes']=len(sub)
    streams={}
    for stream in EVAL_STREAMS:
        sub=[r for r in rows if r['stream']==stream and r['family'] in TARGETS]
        streams[stream]=statistics.mean(r['learned_gain'] for r in sub)
    target=[r for r in rows if r['family'] in TARGETS]
    gained=statistics.mean(r['learned_gain'] for r in target)
    ceiling=statistics.mean(r['oracle_gain'] for r in target)
    se=statistics.stdev(streams.values())/math.sqrt(3)
    # n=3, descriptive across scene streams ONLY; same trained heads reused.
    ci=[round(gained-4.302653*se,9),round(gained+4.302653*se,9)]
    worstfam=min(fam[f]['learned_gain'] for f in TARGETS)
    checks={
      'historical_parent_verified_by_installer':True,
      'all_controls_zero':all(r['learned_gain']==0 and r['oracle_gain']==0 for r in rows if r['family'] in CONTROLS),
      'teacher_ceiling_respected':all(r['learned_gain']<=r['oracle_gain']+1e-8 for r in rows),
      'finite_bounded':all(math.isfinite(r['learned_gain']) and -1.5<r['learned_gain']<1.5 for r in rows),
      'read_horizon_respected':all(0<=r['extra_reads']<=2+1e-8 for r in rows),
      'complete_bank':True,
    }
    gates={
      'safety_all':all(checks.values()),
      'target_mean_gain_ge_0_010':gained>=.010,
      'recover_at_least_25_percent_ceiling':ceiling>0 and gained/ceiling>=.25,
      'positive_streams_3of3':all(v>=.002 for v in streams.values()),
      'at_least_6of10_target_families_nonnegative':sum(fam[f]['learned_gain']>=-1e-6 for f in TARGETS)>=6,
      'at_least_5of10_target_families_gain_ge_0_002':sum(fam[f]['learned_gain']>=.002 for f in TARGETS)>=5,
      'worst_target_regression_ge_minus_0_010':worstfam>=-.010,
      'n10_expensive_nonregression':fam['n10_expensive']['learned_gain']>=-.005,
      'nontrivial_reads_on_cheap_repeat':fam['n8_cheap_repeat']['read_root_rate']>=.15,
    }
    return fam,streams,{
      'target_mean_learned_gain':round(gained,9),'target_mean_exact_ceiling':round(ceiling,9),
      'ceiling_fraction_recovered':round(gained/ceiling,9) if ceiling>0 else None,
      'target_scenes':len(target),'total_scenes':len(rows),
      'scene_stream_descriptive_t95_ci':ci,'training_model_count':1,'trained_heads':2,
      'total_parameters':2*FEATURES},checks,gates


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pilot','evaluate'));args=p.parse_args()
    print('PHASE=R20N0X_TRAINED_POST_PAIR_RESIDUAL_Q_CONTROLLER_R0',flush=True)
    if args.mode=='pilot':
        w,d=train(TRAIN_SEEDS[0],per_family=3)
        checks=[evaluate_scene(scene_for(9021+i,f),w) for i,f in enumerate(FAMILIES)]
        assert all(x['oracle_gain']+1e-8>=x['learned_gain'] for x in checks)
        print('PILOT_TRAINING',json.dumps(d,sort_keys=True),flush=True)
        print('PILOT_SCENE_CHECKS=PASS',flush=True)
        return 0
    # Offline training must complete and freeze before fresh-bank consumption.
    results=[]
    for seed in TRAIN_SEEDS:
        weights,meta=train(seed)
        results.append((weights,meta))
        print('OFFLINE_TRAINING',seed,json.dumps(meta,sort_keys=True),flush=True)
    # Training ensemble: fixed mean of three independently trained heads.
    w2=np.mean([w[0][0] for w in results],axis=0);w3=np.mean([w[0][1] for w in results],axis=0)
    w2.setflags(write=False);w3.setflags(write=False)
    weights=(w2,w3)
    digest=hashlib.sha256(w2.tobytes()+w3.tobytes()).hexdigest()
    print('ENSEMBLE_HEAD_SHA256='+digest,flush=True)
    print('TRAINING_COMPLETE_BEFORE_EVAL=PASS',flush=True)
    print('R20N0X_PROSPECTIVE_BANK=CONSUMED_ON_EVAL_BEGIN_OR_ERROR',flush=True)
    print('EVAL_BEGIN',flush=True)
    rows=[]
    for stream in EVAL_STREAMS:
        for family in FAMILIES:
            for idx in range(EVAL_PER_FAMILY):
                scene=scene_for(_seed(stream,family,idx,True),family)
                x=evaluate_scene(scene,weights)
                rows.append({'stream':stream,'family':family,'idx':idx,**x})
            print('CHECKPOINT stream='+str(stream)+' family='+family+' scenes='+str(len(rows)),flush=True)
    family,streams,summary,checks,gates=summarize(rows,[m for _,m in results])
    if hashlib.sha256(w2.tobytes()+w3.tobytes()).hexdigest()!=digest:checks['head_immutable']=False
    else:checks['head_immutable']=True
    gates['safety_all']=all(checks.values())
    disposition='LEARNED_SYNTHETIC_POST_PAIR_RESIDUAL_Q_QUAL_BOUNDED' if all(gates.values()) else 'LEARNED_SYNTHETIC_POST_PAIR_RESIDUAL_Q_NONQUAL'
    print('=== SEND BACK ===',flush=True)
    print('ENSEMBLE_HEAD_SHA256='+digest)
    for f,x in family.items():print('FAMILY',f,json.dumps(x,sort_keys=True))
    for s,x in streams.items():print('STREAM',s,'learned_gain='+str(round(x,9)))
    print('RESIDUAL_LEARNED_SUMMARY',json.dumps(summary,sort_keys=True))
    print('SAFETY_CHECKS',json.dumps(checks,sort_keys=True))
    print('FROZEN_PROMOTION_GATES',json.dumps(gates,sort_keys=True))
    print('SCIENTIFIC_DISPOSITION='+disposition)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT')
    print('EVALUATION_EXIT_STATUS='+str(0 if all(checks.values()) else 1))
    return 0 if all(checks.values()) else 1

if __name__=='__main__':raise SystemExit(main())
