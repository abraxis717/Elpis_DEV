"""R20N0AB prospective repair: original public last-read contract on fresh scenes.

R20N0AA bank was consumed on evaluation error. Parent AA inference module,
head digests, scene generators, policies and promotion gates remain frozen.
No source change in any parent. This successor fixes only a false four-read
cross-policy dominance assertion; it preserves strict three-read optimality.
"""
from __future__ import annotations
import argparse,hashlib,json,math,random,statistics
from src.voi_reference import PublicScene,PublicSource,PublicState,ExactVOI,expected_terminal
from src.n0v_independent_reference import best_pair,guard
from n0x_public_residual_policy import choose
from n0y_ood_myopic_audit import (_continuation,greedy_choice,
    reconstruct_ensemble,HISTORICAL_ENSEMBLE_SHA256)
from n0z_horizon_study import (TARGETS as Z_TARGETS,ZERO_CONTROLS,
    FOUR_READ_CONTROLS,scene_for as z_scene,train_last_head)
from n0z_horizon_policy import choose_horizon
from n0aa_public_last_read import (choose_hybrid,choose_last_public,one_read_value)

HISTORICAL_FINAL_SHA256='69c7ea3d6d07692b284e470db0c4912bed5fef3e071d99d820fa5b25ecac0384'
STREAMS=(79441011,79441023,79441037)
PER_FAMILY=12
NEW_FAMILIES=('n8_weak_strong_mixed','n12_varied_costs','n12_repeat_lowcost','n16_higher_cost')
TARGETS=Z_TARGETS+NEW_FAMILIES
ZERO=ZERO_CONTROLS
BUDGET4=FOUR_READ_CONTROLS
ALL_FAMILIES=TARGETS+ZERO
SCENES=len(STREAMS)*PER_FAMILY*(len(ALL_FAMILIES)+len(BUDGET4))
TARGET_SCENES=len(STREAMS)*PER_FAMILY*len(TARGETS)


def scene_for(seed,family,budget=3):
    if type(seed)!=int or seed<0 or family not in ALL_FAMILIES+BUDGET4:
        raise ValueError('invalid scene specification')
    if family not in NEW_FAMILIES:
        return z_scene(seed,family,budget3=budget==3)
    rng=random.Random(seed)
    n=int(family.split('_')[0][1:])
    roles=['A']*(n//2)+['B']*(n-n//2)
    rng.shuffle(roles)
    sources=[]
    for role in roles:
        if family=='n8_weak_strong_mixed':
            p=rng.uniform(.88,.99) if rng.random()<.38 else rng.uniform(.58,.75)
            c=rng.choice((.0,.005,.045))
        elif family=='n12_varied_costs':
            p=rng.uniform(.74,.99);c=rng.choice((.005,.015,.045,.10,.18))
        elif family=='n12_repeat_lowcost':
            p=rng.uniform(.73,.93);c=rng.choice((0.,.002,.01))
        elif family=='n16_higher_cost':
            p=rng.uniform(.70,.99);c=rng.choice((.035,.045,.065,.12,.20))
        else:raise AssertionError('unhandled family')
        sources.append(PublicSource(role,p,c))
    return PublicScene(tuple(sources),budget)


def key(stream,family,i,budget=3):
    if stream not in STREAMS or family not in ALL_FAMILIES+BUDGET4 or not 0<=i<PER_FAMILY or budget not in (3,4):
        raise ValueError('not a prospective schedule member')
    return stream*37677141+(ALL_FAMILIES+BUDGET4).index(family)*179424673+i*104729+budget*18401


def evaluate_scene(scene,heads,last):
    p=best_pair(scene)
    if p is None or not guard(scene):
        return {'eligible':0,'stop':0.,'legacy':0.,'trained_z':0.,
            'budget3_public':0.,'all_last_public_005':0.,'all_last_public_opt':0.,
            'myopic':0.,'oracle':0.,'reads_budget3_public':0.,'reads_opt':0.,
            'first_action_mismatch':0.,'max_branch_opt_error':0.}
    buckets={key:[] for key in ('stop','legacy','trained_z','budget3_public',
        'all_last_public_005','all_last_public_opt','myopic','oracle',
        'reads_budget3_public','reads_opt','first_action_mismatch','max_branch_opt_error')}
    for sa in (-1,+1):
        for sb in (-1,+1):
            st=PublicState().append(scene,p.a,sa).append(scene,p.b,sb)
            stop=expected_terminal(scene,st)[0]
            vals={'stop':stop}
            for arm in ('legacy','budget3_public','all_last_public_005','all_last_public_opt'):
                actor=lambda sc,ss,arm=arm:choose_hybrid(sc,ss,heads,arm)
                v,reads,_,_=_continuation(scene,st,actor)
                vals[arm]=v
                if arm=='budget3_public':buckets['reads_budget3_public'].append(reads)
                if arm=='all_last_public_opt':buckets['reads_opt'].append(reads)
            z_actor=lambda sc,ss:choose_horizon(sc,ss,heads,'trained_final',last)
            vals['trained_z']=_continuation(scene,st,z_actor)[0]
            vals['myopic']=_continuation(scene,st,greedy_choice)[0]
            if scene.max_reads==3:
                vals['oracle']=ExactVOI(scene,4000).solve(st).value
                gap=abs(vals['all_last_public_opt']-vals['oracle'])
                if gap>5e-10:raise AssertionError('analytic terminal read differs from exact finite-horizon optimum')
                if choose_hybrid(scene,st,heads,'all_last_public_005')!=greedy_choice(scene,st):
                    raise AssertionError('margin-matched one-step comparator action disagreement')
            else:
                # Avoid costly two-read offline Q* in budget-four invariant control.
                vals['oracle']=max(vals[k] for k in ('stop','legacy','trained_z','budget3_public','all_last_public_005','all_last_public_opt','myopic'))
                gap=0.
            for name in ('stop','legacy','trained_z','budget3_public',
                'all_last_public_005','all_last_public_opt','myopic','oracle'):
                buckets[name].append(vals[name])
            buckets['max_branch_opt_error'].append(gap)
            root=choose(scene,st,*heads)
            if scene.max_reads==4:
                if any(choose_hybrid(scene,st,heads,arm)!=root for arm in ('legacy','budget3_public','all_last_public_005','all_last_public_opt')):
                    raise AssertionError('four-read root action was not frozen')
            buckets['first_action_mismatch'].append(int(choose_hybrid(scene,st,heads,'budget3_public') != root) if scene.max_reads==3 else 0)
            # With one remaining read (budget=3), analytic choice is globally
            # optimal, so it must dominate every competing single-step arm.
            # At budget=4 all_last_public_opt retains the *learned* first
            # action. Greedy may choose another first action and outperform;
            # comparing across distinct roots is not an optimality theorem.
            if scene.max_reads == 3:
                if vals['all_last_public_opt']+5e-10<max(vals['trained_z'],vals['legacy'],vals['budget3_public'],vals['myopic']):
                    raise AssertionError('one-read public choice below competing one-read policy')
            else:
                # Other arms here share the original first READ; replacing
                # only their final action with Bayes-optimal one-step READ/EXIT
                # cannot lower expected value given that shared root.
                if vals['all_last_public_opt']+5e-10<max(vals['trained_z'],vals['legacy'],vals['budget3_public']):
                    raise AssertionError('final public choice below shared-root policy')
    def gain(k):return statistics.mean(buckets[k])-statistics.mean(buckets['stop'])
    return {'eligible':1,**{k:gain(k) for k in ('legacy','trained_z','budget3_public','all_last_public_005','all_last_public_opt','myopic','oracle')},
        'stop':statistics.mean(buckets['stop']),
        'reads_budget3_public':statistics.mean(buckets['reads_budget3_public']),
        'reads_opt':statistics.mean(buckets['reads_opt']),
        'first_action_mismatch':statistics.mean(buckets['first_action_mismatch']),
        'max_branch_opt_error':max(buckets['max_branch_opt_error'])}


def report(rows,heads_digest,last_digest):
    if len(rows)!=SCENES or len({(r['stream'],r['family'],r['index'],r['budget']) for r in rows})!=SCENES:
        raise AssertionError('incomplete/duplicate prospective bank')
    primary=[r for r in rows if r['family'] in TARGETS and r['budget']==3]
    four=[r for r in rows if r['budget']==4]
    controls=[r for r in rows if r['family'] in ZERO and r['budget']==3]
    if len(primary)!=TARGET_SCENES:raise AssertionError('incomplete target bank')
    metrics=('legacy','trained_z','budget3_public','all_last_public_005','all_last_public_opt','myopic','oracle')
    means={k:statistics.mean(r[k] for r in primary) for k in metrics}
    families={}
    for family in ALL_FAMILIES:
        rr=[r for r in rows if r['family']==family and r['budget']==3]
        d={k:round(statistics.mean(x[k] for x in rr),9) for k in (*metrics,'eligible','reads_opt','first_action_mismatch')}
        d['gain_opt_vs_z']=round(d['all_last_public_opt']-d['trained_z'],9)
        d['scenes']=len(rr)
        families[family]=d
    streams={s:statistics.mean(r['all_last_public_opt']-r['trained_z'] for r in primary if r['stream']==s) for s in STREAMS}
    gain=means['all_last_public_opt']-means['trained_z']
    se=statistics.stdev(streams.values())/math.sqrt(3)
    summary={'all_scenes':len(rows),'target_scenes':len(primary),'zero_controls':len(controls),'four_read_controls':len(four),
        'no_new_trained_parameters':True,'frozen_model_parameters':50,'historical_z_final_head_parameters':25,
        'mean_by_arm':{k:round(v,9) for k,v in means.items()},
        'public_opt_vs_z':round(gain,9),
        'public_opt_vs_historical_50':round(means['all_last_public_opt']-means['legacy'],9),
        'public_opt_exact_ceiling_error':round(means['oracle']-means['all_last_public_opt'],12),
        'descriptive_3_stream_t95':[round(gain-4.302653*se,9),round(gain+4.302653*se,9)]}
    checks={'complete_bank':len(rows)==SCENES,
        'parent_50_digest_verified':heads_digest==HISTORICAL_ENSEMBLE_SHA256,
        'historical_25_digest_verified':last_digest==HISTORICAL_FINAL_SHA256,
        'zero_controls_exact':all(all(abs(r[k])<1e-12 for k in metrics) for r in controls),
        'strict_exact_one_step_parity':all(r['max_branch_opt_error']<5e-10 for r in primary),
        'four_read_root_action_invariance':all(r['first_action_mismatch']==0 for r in four),
        'budget_four_legacy_policy_equivalence':all(abs(r['budget3_public']-r['legacy'])<1e-12 for r in four),
        'all_results_finite':all(all(math.isfinite(r[k]) for k in metrics) for r in rows),
        'no_inference_oracle':True,'no_new_training_or_runtime_persistence':True}
    gates={'safety_all':all(checks.values()),
        'strict_last_read_optimality':checks['strict_exact_one_step_parity'],
        'public_opt_mean_ge_trained_z':gain>=-1e-9,
        'public_opt_positive_streams':all(x>=-1e-9 for x in streams.values()),
        'all_target_families_nonregressed':all(families[f]['gain_opt_vs_z']>=-1e-8 for f in TARGETS),
        'zero_control_nonintervention':checks['zero_controls_exact'],
        'budget4_frozen_root':checks['four_read_root_action_invariance']}
    return families,streams,summary,checks,gates


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pilot','evaluate'));args=p.parse_args()
    print('PHASE=R20N0AB_LAST_READ_HORIZON_CONTROL_REPAIR_R0',flush=True)
    if args.mode=='pilot':
        from n0x_public_residual_policy import FEATURES
        heads=([0.]*FEATURES,[0.]*FEATURES)
        for i,f in enumerate(('n8_informative','n12_budget3','n12_cheap_repeat','n10_expensive','n8_perfect','n12_max2')):
            sc=scene_for(899010+i,f)
            d=evaluate_scene(sc,heads,[0.]*FEATURES)
            assert d['all_last_public_opt']<=d['oracle']+1e-9
        print('PILOT_MECHANICS=PASS_NO_PROSPECTIVE_BANK',flush=True)
        return 0
    heads,heads_digest=reconstruct_ensemble()
    print('HISTORICAL_ENSEMBLE_SHA256='+heads_digest,flush=True)
    if heads_digest!=HISTORICAL_ENSEMBLE_SHA256:
        print('HISTORICAL_ENSEMBLE=FAIL_CLOSED_PROSPECTIVE_UNOPENED',flush=True);return 3
    last,meta=train_last_head()
    last_digest=hashlib.sha256(last.tobytes()).hexdigest()
    print('HISTORICAL_FINAL_SHA256='+last_digest,flush=True)
    if last_digest!=HISTORICAL_FINAL_SHA256:
        print('HISTORICAL_FINAL=FAIL_CLOSED_PROSPECTIVE_UNOPENED',flush=True);return 3
    original_digest=hashlib.sha256(heads[0].tobytes()+heads[1].tobytes()).hexdigest()
    print('HISTORICAL_RECONSTRUCTION=PASS_BEFORE_EVAL',flush=True)
    print('R20N0AA_PRIOR_BANK=CONSUMED_UNTOUCHED',flush=True)
    print('AB_VALIDATION=HORIZON_CONDITIONAL_COMPARISON_ONLY',flush=True)
    print('EVAL_BEGIN_R20N0AB_FRESH_BANK_CONSUMED_ON_ERROR_OR_SUCCESS',flush=True)
    rows=[]
    for stream in STREAMS:
        for f in ALL_FAMILIES:
            for i in range(PER_FAMILY):
                scene=scene_for(key(stream,f,i),f)
                rows.append(dict(stream=stream,family=f,index=i,budget=3,**evaluate_scene(scene,heads,last)))
            print('CHECKPOINT',stream,f,len(rows),flush=True)
        for f in BUDGET4:
            for i in range(PER_FAMILY):
                scene=scene_for(key(stream,f,i,4),f,4)
                rows.append(dict(stream=stream,family=f,index=i,budget=4,**evaluate_scene(scene,heads,last)))
    families,streams,summary,checks,gates=report(rows,heads_digest,last_digest)
    checks['frozen_head_immutable']=hashlib.sha256(heads[0].tobytes()+heads[1].tobytes()).hexdigest()==original_digest
    checks['historical_final_immutable']=hashlib.sha256(last.tobytes()).hexdigest()==last_digest
    gates['safety_all']=all(checks.values())
    print('=== SEND BACK ===',flush=True)
    print('HISTORICAL_ENSEMBLE_SHA256='+heads_digest,flush=True)
    print('HISTORICAL_FINAL_SHA256='+last_digest,flush=True)
    for f,d in families.items():print('FAMILY',f,json.dumps(d,sort_keys=True),flush=True)
    for s,g in streams.items():print('STREAM',s,'public_opt_vs_z='+str(round(g,9)),flush=True)
    print('LAST_READ_REDUCTION_SUMMARY',json.dumps(summary,sort_keys=True),flush=True)
    print('SAFETY_CHECKS',json.dumps(checks,sort_keys=True),flush=True)
    print('FROZEN_QUALIFICATION_GATES',json.dumps(gates,sort_keys=True),flush=True)
    print('SCIENTIFIC_DISPOSITION='+('PUBLIC_BAYES_LAST_READ_EXACT_REDUCTION_QUAL_BOUNDED' if all(gates.values()) else 'PUBLIC_BAYES_LAST_READ_REDUCTION_NONQUAL'),flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('EVALUATION_EXIT_STATUS='+str(0 if all(checks.values()) else 1),flush=True)
    return 0 if all(checks.values()) else 1

if __name__=='__main__':raise SystemExit(main())
