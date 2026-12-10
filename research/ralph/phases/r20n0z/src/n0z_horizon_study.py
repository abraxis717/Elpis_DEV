"""R20N0Z: fresh budget-conditioned residual control study.

All exact Q labels and expected-reward integrals are OFFLINE ONLY. They are
forbidden in n0z_horizon_policy.py. No new runtime weights are written to disk.
The frozen R20N0X ensemble must reconstruct to its historical SHA *before*
training any new head or opening the prospective evaluation bank.
"""
from __future__ import annotations
import argparse,hashlib,json,math,random,statistics
import numpy as np
from src.voi_reference import PublicScene,PublicSource,PublicState,ExactVOI,expected_terminal
from src.n0v_independent_reference import best_pair,guard
from n0x_public_residual_policy import _features,FEATURES
from n0x_residual_training import fit
from n0y_ood_myopic_audit import (scene_for as y_scene,one_step_q,greedy_choice,
   _continuation,reconstruct_ensemble,HISTORICAL_ENSEMBLE_SHA256)
from n0z_horizon_policy import choose_horizon

TRAIN_STREAMS=(52372011,52372023,52372037)
EVAL_STREAMS=(54181011,54181023,54181037)
TRAIN_PER_FAMILY=12
EVAL_PER_FAMILY=16
TRAIN_FAMILIES=('n8_informative','n12_informative','n12_cheap_repeat',
 'n10_expensive','n8_chance_cheap','n12_cost_mixed','n12_A1_B11',
 'n12_A11_B1','n16_neutral_mix','n8_free_repeat','n12_precise',
 'n16_cost_anticorr','n12_bimodal','n12_budget3')
TARGETS=('n8_informative','n12_informative','n12_cheap_repeat',
 'n10_expensive','n8_chance_cheap','n12_cost_mixed','n12_A1_B11',
 'n12_A11_B1','n16_neutral_mix','n8_free_repeat','n12_precise',
 'n16_cost_anticorr','n12_bimodal','n12_budget3',
 'n9_informative_heldout','n13_informative_heldout')
FOUR_READ_CONTROLS=('n8_informative','n12_informative',
                    'n12_cheap_repeat','n12_cost_mixed')
ZERO_CONTROLS=('n7_nonintervention','n8_neutral_guard','n8_perfect','n12_max2')
MAX_ROWS=150000


def scene_for(seed,family,budget3=True):
    if type(seed)!=int or seed<0:raise ValueError('bad scene seed')
    if family in ('n9_informative_heldout','n13_informative_heldout'):
        r=random.Random(seed)
        n=9 if family.startswith('n9') else 13
        roles=['A']*(n//2)+['B']*(n-n//2);r.shuffle(roles)
        s=PublicScene(tuple(PublicSource(role,r.uniform(.67,.95),.045) for role in roles),4)
    else:
        s=y_scene(seed,family)
    if family=='n12_max2':return s  # immutable exhausted-horizon control
    return PublicScene(s.sources,3) if budget3 else PublicScene(s.sources,4)


def key(seed,family,index,prospective=False):
    pool=TARGETS+ZERO_CONTROLS
    if seed not in (EVAL_STREAMS if prospective else TRAIN_STREAMS):raise ValueError('wrong seed bank')
    if family not in pool or not 0<=index<(EVAL_PER_FAMILY if prospective else TRAIN_PER_FAMILY):
        raise ValueError('bad family/index')
    return seed*197032483+pool.index(family)*1000003+index*104729+577


def train_last_head(per_family=TRAIN_PER_FAMILY):
    if not 1<=per_family<=TRAIN_PER_FAMILY:raise ValueError('training budget outside cap')
    rows=[];counts={}
    for stream in TRAIN_STREAMS:
        for family in TRAIN_FAMILIES:
            accepted=0
            for i in range(per_family):
                scene=scene_for(key(stream,family,i),family)
                pair=best_pair(scene)
                if pair is None or not guard(scene):continue
                accepted+=1
                for a in (-1,1):
                    for b in (-1,1):
                        st=PublicState().append(scene,pair.a,a).append(scene,pair.b,b)
                        stop=expected_terminal(scene,st)[0]
                        for j,s in enumerate(scene.sources):
                            if s.role not in ('A','B') or j in (pair.a,pair.b):continue
                            rows.append((_features(scene,st,j),one_step_q(scene,st,j)-stop))
                            if len(rows)>MAX_ROWS:raise RuntimeError('training rows unbounded')
            counts[family]=counts.get(family,0)+accepted
    weights,meta=fit(rows)
    return weights,{'training_scenes_eligible_by_family':counts,'head':meta,
           'new_fitted_parameters':FEATURES,
           'new_head_sha256':hashlib.sha256(weights.tobytes()).hexdigest()}


def eval_scene(scene,original,last_head):
    pair=best_pair(scene)
    if pair is None or not guard(scene):
        return {'eligible':0,'pair':.30,'legacy':0.,'reuse_last':0.,'trained_final':0.,
                'myopic':0.,'oracle':0.,'reads_legacy':0.,'reads_trained':0.,
                'root_diff':0.,'four_read_mismatches':0}
    arms=('legacy','reuse_last','trained_final')
    out={x:[] for x in (*arms,'myopic','oracle','stop','root_diff','four_read_mismatches','reads_legacy','reads_trained')}
    for sa in (-1,1):
        for sb in (-1,1):
            st=PublicState().append(scene,pair.a,sa).append(scene,pair.b,sb)
            stop=expected_terminal(scene,st)[0]
            actors={name:(lambda sc,ss,name=name:choose_horizon(sc,ss,original,name,last_head)) for name in arms}
            for name,actor in actors.items():
                value,reads,_,_=_continuation(scene,st,actor)
                out[name].append(value)
                if name=='legacy':out['reads_legacy'].append(reads)
                if name=='trained_final':out['reads_trained'].append(reads)
            myopic,_,_,_=_continuation(scene,st,greedy_choice)
            oracle=ExactVOI(scene,80000).solve(st).value
            if max(out['legacy'][-1],out['reuse_last'][-1],out['trained_final'][-1],myopic)>oracle+1e-9:
                raise AssertionError('controller exceeds offline ceiling')
            out['myopic'].append(myopic);out['oracle'].append(oracle)
            out['stop'].append(stop)
            out['root_diff'].append(int(actors['legacy'](scene,st)!=actors['trained_final'](scene,st)))
            if scene.max_reads==4:
                # Stronger than reward equivalence: exact action identity at the root.
                if any(actors[x](scene,st)!=actors['legacy'](scene,st) for x in arms):
                    raise AssertionError('four-read action drift')
                out['four_read_mismatches'].append(0)
    base=statistics.mean(out['stop'])-scene.sources[pair.a].cost-scene.sources[pair.b].cost
    if abs(base-pair.expected_return)>1e-9:raise AssertionError('pair parity')
    result={x:statistics.mean(out[x])-statistics.mean(out['stop']) for x in (*arms,'myopic','oracle')}
    result.update({'eligible':1,'pair':base,'reads_legacy':statistics.mean(out['reads_legacy']),
       'reads_trained':statistics.mean(out['reads_trained']),
       'root_diff':statistics.mean(out['root_diff']),'four_read_mismatches':0})
    return result


def summarize(rows):
    families=TARGETS+ZERO_CONTROLS
    expect=len(EVAL_STREAMS)*EVAL_PER_FAMILY*(len(families)+len(FOUR_READ_CONTROLS))
    if len(rows)!=expect or len({(r['stream'],r['family'],r['index'],r['budget']) for r in rows})!=expect:
        raise AssertionError('bad prospective cardinality')
    byfamily={}
    for family in families:
        rr=[r for r in rows if r['family']==family and r['budget']==3]
        byfamily[family]={k:round(statistics.mean(r[k] for r in rr),9) for k in
          ('eligible','legacy','reuse_last','trained_final','myopic','oracle','reads_legacy','reads_trained','root_diff')}
        byfamily[family]['gain_new_vs_legacy']=round(byfamily[family]['trained_final']-byfamily[family]['legacy'],9)
        byfamily[family]['scenes']=len(rr)
    controls=[r for r in rows if r['budget']==4]
    bystream={s:statistics.mean(r['trained_final']-r['legacy'] for r in rows if r['stream']==s and r['family'] in TARGETS and r['budget']==3)
               for s in EVAL_STREAMS}
    primary=[r for r in rows if r['family'] in TARGETS and r['budget']==3]
    means={name:statistics.mean(r[name] for r in primary) for name in ('legacy','reuse_last','trained_final','myopic','oracle')}
    gain=means['trained_final']-means['legacy']
    se=statistics.stdev(bystream.values())/math.sqrt(3)
    summary={'target_scenes':len(primary),'all_scenes':len(rows),
       'budget4_controls':len(controls),'training_models':1,'historical_parameters':50,
       'extra_parameters':FEATURES,
       'mean_by_arm':{k:round(v,9) for k,v in means.items()},
       'new_vs_legacy':round(gain,9),
       'new_vs_myopic':round(means['trained_final']-means['myopic'],9),
       'new_oracle_recovery':round(means['trained_final']/means['oracle'],9) if means['oracle']>0 else 0,
       'stream_descriptive_t95_ci':[round(gain-4.302653*se,9),round(gain+4.302653*se,9)]}
    checks={'complete_bank':True,
       'budget4_exact_policy_invariance':all(abs(r['trained_final']-r['legacy'])<1e-12 and abs(r['reuse_last']-r['legacy'])<1e-12 for r in controls),
       'all_controls_zero':all(abs(r['trained_final'])<1e-12 and abs(r['oracle'])<1e-12 for r in rows if r['family'] in ZERO_CONTROLS and r['budget']==3),
       'all_values_finite':all(all(math.isfinite(r[x]) for x in ('legacy','reuse_last','trained_final','myopic','oracle')) for r in rows),
       'exact_ceiling_respected':all(max(r[x] for x in ('legacy','reuse_last','trained_final','myopic'))<=r['oracle']+1e-9 for r in rows),
       'read_budget_respected':all(0<=r['reads_trained']<=2 if r['budget']==4 else 0<=r['reads_trained']<=1 for r in rows),
       'no_new_persistent_model_artifacts':True}
    # Scientific merit is only sought relative to the 50-param frozen head.
    gates={'safety_all':all(checks.values()),
       'new_vs_legacy_ge_0_0015':gain>=.0015,
       'new_mean_nonnegative':means['trained_final']>=-1e-7,
       'positive_all_three_scene_streams':all(v>0 for v in bystream.values()),
       'budget3_family_nonregression_at_least_13of16':sum(byfamily[f]['gain_new_vs_legacy']>=-0.003 for f in TARGETS)>=13,
       'budget3_worst_regression_ge_minus_0_010':min(byfamily[f]['gain_new_vs_legacy'] for f in TARGETS)>=-.010,
       'new_at_least_myopic_minus_0_003':means['trained_final']>=means['myopic']-.003,
       'budget4_policy_invariant':checks['budget4_exact_policy_invariance']}
    return byfamily,bystream,summary,checks,gates


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pilot','evaluate'));a=p.parse_args()
    print('PHASE=R20N0Z_BUDGET_CONDITIONED_POST_PAIR_RESIDUAL_R0',flush=True)
    if a.mode=='pilot':
        head,meta=train_last_head(per_family=2)
        print('PILOT_OFFLINE_FIT',json.dumps(meta,sort_keys=True),flush=True)
        zero=(np.zeros(FEATURES),np.zeros(FEATURES))
        for i,f in enumerate(('n8_informative','n12_budget3','n12_cost_mixed','n8_perfect','n12_max2')):
            s=scene_for(90001+i,f)
            d=eval_scene(s,zero,head)
            assert d['trained_final']<=d['oracle']+1e-9
        print('PILOT_STATUS=PASS',flush=True);return 0
    weights,digest=reconstruct_ensemble()
    print('HISTORICAL_ENSEMBLE_SHA256='+digest,flush=True)
    if digest!=HISTORICAL_ENSEMBLE_SHA256:
        print('HISTORICAL_PARITY=FAIL_CLOSED')
        print('R20N0Z_PROSPECTIVE_BANK=UNOPENED')
        return 3
    print('HISTORICAL_PARITY=PASS_BEFORE_TRAINING_AND_EVAL',flush=True)
    new_head,training=train_last_head()
    frozen_digest=hashlib.sha256(new_head.tobytes()).hexdigest()
    print('OFFLINE_FIT',json.dumps(training,sort_keys=True),flush=True)
    print('R20N0Z_FRESH_BANK=CONSUMED_ON_EVAL_BEGIN_OR_ERROR',flush=True)
    print('EVAL_BEGIN',flush=True)
    rows=[]
    for stream in EVAL_STREAMS:
        for f in TARGETS+ZERO_CONTROLS:
            for i in range(EVAL_PER_FAMILY):
                sc=scene_for(key(stream,f,i,True),f)
                rows.append({'stream':stream,'family':f,'index':i,'budget':3,**eval_scene(sc,weights,new_head)})
            print('CHECKPOINT',stream,f,'scenes',len(rows),flush=True)
        for f in FOUR_READ_CONTROLS:
            for i in range(EVAL_PER_FAMILY):
                sc=scene_for(key(stream,f,i,True),f,budget3=False)
                rows.append({'stream':stream,'family':f,'index':i,'budget':4,**eval_scene(sc,weights,new_head)})
    families,streams,summary,checks,gates=summarize(rows)
    checks['historical_head_immutable']=hashlib.sha256(weights[0].tobytes()+weights[1].tobytes()).hexdigest()==digest
    checks['new_head_immutable']=hashlib.sha256(new_head.tobytes()).hexdigest()==frozen_digest
    gates['safety_all']=all(checks.values())
    qualified=all(gates.values())
    print('=== SEND BACK ===',flush=True)
    print('HISTORICAL_ENSEMBLE_SHA256='+digest)
    print('NEW_FINAL_HEAD_SHA256='+frozen_digest)
    for f,d in families.items():print('FAMILY',f,json.dumps(d,sort_keys=True),flush=True)
    for s,v in streams.items():print('STREAM',s,'gain_vs_legacy='+str(round(v,9)),flush=True)
    print('HORIZON_COMPARISON',json.dumps(summary,sort_keys=True),flush=True)
    print('SAFETY_CHECKS',json.dumps(checks,sort_keys=True),flush=True)
    print('FROZEN_PROMOTION_GATES',json.dumps(gates,sort_keys=True),flush=True)
    print('SCIENTIFIC_DISPOSITION='+('LEARNED_SYNTHETIC_BUDGET_CONDITIONED_RESIDUAL_QUAL_BOUNDED' if qualified else 'LEARNED_SYNTHETIC_BUDGET_CONDITIONED_RESIDUAL_NONQUAL'),flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('EVALUATION_EXIT_STATUS='+str(0 if all(checks.values()) else 1),flush=True)
    return 0 if all(checks.values()) else 1

if __name__=='__main__':raise SystemExit(main())
