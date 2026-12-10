"""R20N0AD: OFFLINE-ONLY bounded-lookahead versus frozen learned-root diagnostic.

All C1 public model metadata are known. The shortlists here are analytic
comparators, NOT native RALPH inference modules. No ExactVOI call is made in
their root-action selection. ExactVOI is an independent offline ceiling check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

from src.voi_reference import (ExactVOI, PublicState, TIE_EPSILON,
    expected_terminal, predictive_sign_probability, feasible_after)
from src.n0v_independent_reference import guard, best_pair
from n0x_public_residual_policy import choose
from n0y_ood_myopic_audit import reconstruct_ensemble, HISTORICAL_ENSEMBLE_SHA256, greedy_choice, one_step_q
from n0aa_public_last_read import choose_last_public
from n0ac_root_regret_audit import (scene_for as ac_scene_for,
    FAMILIES, TARGETS, CONTROLS, _candidates, offline_root_q, _chosen_root_value)

PHASE='R20N0AD_COMPUTE_CONTROLLED_LOOKAHEAD_DIAGNOSTIC_R0'
STREAMS=(94201021,94201039,94201057)
PER_FAMILY=8
KS=(1,2,4,8,16)
MAX_NODES=80000
EPS=5e-10
ALL_SCENES=len(STREAMS)*len(FAMILIES)*PER_FAMILY
TARGET_SCENES=len(STREAMS)*len(TARGETS)*PER_FAMILY
ARMS=('greedy','learned', 'k1','k2','k4','k8','k16')


def fresh_seed(stream, family, index):
    if stream not in STREAMS or family not in FAMILIES or type(index) is not int or not 0<=index<PER_FAMILY:
        raise ValueError('invalid prospective key')
    return stream*1000000007 + FAMILIES.index(family)*1000003 + index*7919 + 209759


def candidate_rank(scene,state):
    """Ranking uses ONLY public immediate one-step Q; stable source-index ties."""
    indices=tuple(_candidates(scene,state))
    scored=[(one_step_q(scene,state,i),i) for i in indices]
    scored.sort(key=lambda pair:(-pair[0],pair[1]))
    return tuple(i for _,i in scored)


def shortlist_root(scene,state,k):
    """Select from first k myopically ranked candidates using public 2-step Q.

    This offline comparator computes only the shortlisted Qs; it never invokes
    ExactVOI. Fully ranked k>=available is the full two-step public planner.
    """
    if type(k) is not int or k<1 or k>16 or len(state.observations)!=2:
        raise ValueError('invalid shortlist root request')
    ranked=candidate_rank(scene,state)
    stop=expected_terminal(scene,state)[0]
    best=None
    bestq=stop
    for i in ranked[:k]:
        val=offline_root_q(scene,state,i)
        if val>bestq+TIE_EPSILON:
            best,bestq=i,val
    return best,bestq,min(k,len(ranked))


def _time_action(fn):
    start=time.perf_counter_ns()
    answer=fn()
    return answer,max(0,time.perf_counter_ns()-start)


def audit_branch(scene,state,heads):
    if len(state.observations)!=2 or scene.max_reads!=4:
        raise ValueError('two-step eligible root required')
    oracle=ExactVOI(scene,MAX_NODES).solve(state)
    stop=expected_terminal(scene,state)[0]
    allowed=set(_candidates(scene,state))
    learned,lt=_time_action(lambda:choose(scene,state,*heads))
    greedy,gt=_time_action(lambda:greedy_choice(scene,state))
    # Value accounting for every arm uses public exact continuation. Timing is
    # ROOT-ACTION decision only, not the common final-read cost.
    roots={'learned':learned,'greedy':greedy}
    elapsed={'learned':lt,'greedy':gt}
    ranks={}
    probes={'learned':0,'greedy':0}
    for k in KS:
        (action,value,count),elapsed_ns=_time_action(lambda k=k:shortlist_root(scene,state,k))
        roots[f'k{k}']=action
        elapsed[f'k{k}']=elapsed_ns
        ranks[f'k{k}']=value
        probes[f'k{k}']=count
    out={'oracle':oracle.value, 'stop':stop, 'oracle_nodes':oracle.visited_states}
    for name,root in roots.items():
        if root is not None and root not in allowed:
            raise AssertionError('infeasible root action')
        val=stop if root is None else offline_root_q(scene,state,root)
        # For k baselines the value computed *within* the timed action must
        # equal the independently re-evaluated value; no hidden score swap.
        if name in ranks and abs(val-ranks[name])>EPS:
            raise AssertionError('bounded baseline returned inconsistent root value')
        if val>oracle.value+EPS:
            raise AssertionError('reference ceiling exceeded')
        out[name+'_value']=val
        out[name+'_regret']=max(0,oracle.value-val)
        out[name+'_root_time_ns']=elapsed[name]
        out[name+'_q_probes']=probes[name]
    if any(out[f'k{b}_value']+EPS<out[f'k{a}_value'] for a,b in zip(KS,KS[1:])):
        raise AssertionError('shortlist value must be nondecreasing with k')
    if abs(out['k16_value']-oracle.value)>EPS:
        raise AssertionError('all-candidate two-step policy not exact')
    if out['k1_value']+EPS<out['greedy_value']:
        raise AssertionError('one best-immediate candidate with exact continuation must dominate greedy root')
    # AA path checks are a separate, offline-only parity guard; the baseline
    # scorer does not receive action values from AA.
    final_actor=lambda s,st:choose_last_public(s,st,0.0)
    for n in ('greedy','learned','k1','k4','k16'):
        actual,_=_chosen_root_value(scene,state,roots[n],final_actor)
        if abs(actual-out[n+'_value'])>EPS:
            raise AssertionError('analytic final-read continuation mismatch')
    return out


def audit_scene(scene,heads):
    pair=best_pair(scene)
    if pair is None or not guard(scene):
        return {'eligible':0,'branches':()}
    if scene.max_reads==2:
        for a in (-1,1):
            for b in (-1,1):
                state=PublicState().append(scene,pair.a,a).append(scene,pair.b,b)
                val=expected_terminal(scene,state)[0]
                if abs(ExactVOI(scene,MAX_NODES).solve(state).value-val)>EPS:
                    raise AssertionError('budget exhaustion control failed')
        return {'eligible':1,'branches':()}
    if scene.max_reads!=4:
        raise AssertionError('unexpected horizon')
    branches=[]
    for a in (-1,1):
        for b in (-1,1):
            state=PublicState().append(scene,pair.a,a).append(scene,pair.b,b)
            branches.append(audit_branch(scene,state,heads))
    return {'eligible':1,'branches':tuple(branches)}


def percentile(values,p):
    if not values:return None
    values=sorted(values)
    idx=(len(values)-1)*p
    lo=int(idx); hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(idx-lo)


def summarize(rows):
    if len(rows)!=ALL_SCENES or len({(r['stream'],r['family'],r['index']) for r in rows})!=ALL_SCENES:
        raise AssertionError('incomplete or duplicate evaluation bank')
    targets=[r for r in rows if r['family'] in TARGETS]
    controls=[r for r in rows if r['family'] in CONTROLS]
    if len(targets)!=TARGET_SCENES or len(controls)!=ALL_SCENES-TARGET_SCENES:
        raise AssertionError('scene sample cardinality')
    def get(rr,arm,key):
        return statistics.mean(b[arm+'_'+key] for r in rr for b in r['branches'])
    valid=[r for r in targets if r['branches']]
    if not valid:raise AssertionError('empty eligible target population')
    ceiling=statistics.mean(b['oracle']-b['stop'] for r in valid for b in r['branches'])
    arm_info={}
    for arm in ARMS:
        vals=[b for r in valid for b in r['branches']]
        arm_info[arm]={
            'mean_gain_over_exit':round(statistics.mean(b[arm+'_value']-b['stop'] for b in vals),9),
            'mean_root_regret':round(statistics.mean(b[arm+'_regret'] for b in vals),9),
            'ceiling_recovery':round(1-statistics.mean(b[arm+'_regret'] for b in vals)/ceiling,9) if ceiling>EPS else None,
            'mean_q_probes':round(statistics.mean(b[arm+'_q_probes'] for b in vals),6),
            'root_time_median_us':round(percentile([b[arm+'_root_time_ns']/1e3 for b in vals],0.50),3),
            'root_time_p95_us':round(percentile([b[arm+'_root_time_ns']/1e3 for b in vals],0.95),3)
        }
    family={}
    for f in TARGETS:
        rr=[r for r in targets if r['family']==f and r['branches']]
        family[f]={
            'scenes':len(rr),
            'eligibility_fraction':round(len(rr)/sum(r['family']==f for r in targets),6),
            'learned_minus_k2':round(get(rr,'learned','value')-get(rr,'k2','value'),9) if rr else None,
            'learned_minus_k4':round(get(rr,'learned','value')-get(rr,'k4','value'),9) if rr else None,
            'k2_regret':round(get(rr,'k2','regret'),9) if rr else None,
            'k4_regret':round(get(rr,'k4','regret'),9) if rr else None}
    stream={}
    for s in STREAMS:
        rr=[r for r in valid if r['stream']==s]
        stream[str(s)]={
            'learned_minus_k2':round(get(rr,'learned','value')-get(rr,'k2','value'),9),
            'learned_minus_k4':round(get(rr,'learned','value')-get(rr,'k4','value'),9)}
    safety={
        'sample_cardinality':len(rows)==ALL_SCENES,
        'nonnegative_regrets':all(b[a+'_regret']>=-EPS for r in rows for b in r['branches'] for a in ARMS),
        'all_k_exact':all(abs(b['k16_regret'])<=EPS for r in rows for b in r['branches']),
        'top1_dominates_greedy':all(b['k1_value']+EPS>=b['greedy_value'] for r in rows for b in r['branches']),
        'controls_exact_exit':all(all(abs(b['oracle']-b['stop'])<=EPS and all(abs(b[a+'_value']-b['stop'])<=EPS for a in ARMS) for b in r['branches']) for r in controls),
        'finite_outputs':all(math.isfinite(b[a+'_value']) and math.isfinite(b[a+'_root_time_ns']) for r in rows for b in r['branches'] for a in ARMS),
        'max_exact_nodes_le_80000':max((b['oracle_nodes'] for r in rows for b in r['branches']),default=0)<=MAX_NODES,
        'no_new_parameters':True,
    }
    interpretation={
        'k2_recovery_ge_0_90':arm_info['k2']['ceiling_recovery'] is not None and arm_info['k2']['ceiling_recovery']>=.90,
        'k4_recovery_ge_0_95':arm_info['k4']['ceiling_recovery'] is not None and arm_info['k4']['ceiling_recovery']>=.95,
        'learned_strictly_beats_k2':arm_info['learned']['mean_root_regret'] < arm_info['k2']['mean_root_regret']-EPS,
        'learned_strictly_beats_k4':arm_info['learned']['mean_root_regret'] < arm_info['k4']['mean_root_regret']-EPS,
        'k2_slower_than_learned_root_median':arm_info['k2']['root_time_median_us']>arm_info['learned']['root_time_median_us'],
        'k4_slower_than_learned_root_median':arm_info['k4']['root_time_median_us']>arm_info['learned']['root_time_median_us']
    }
    return {'eligible_target_scenes':len(valid),'target_scenes':len(targets),
       'control_scenes':len(controls),'all_scenes':len(rows),
       'exact_2step_ceiling':round(ceiling,9),'arms':arm_info,
       'families':family,'streams':stream,'safety_checks':safety,
       'interpretive_questions_not_promotion_gates':interpretation}


def reserve_ticket(target):
    p=Path(target)
    if not p.is_absolute() or p.name!='R20N0AD_BANK_RESERVED.json':
        raise ValueError('invalid reservation ticket')
    p.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(str(p),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o444)
    with os.fdopen(fd,'w') as f:
        json.dump({'phase':PHASE,'status':'CONSUMED_ON_RESERVATION',
            'streams':STREAMS,'per_family':PER_FAMILY,
            'families':FAMILIES,'total_scenes':ALL_SCENES},f,sort_keys=True)
        f.flush();os.fsync(f.fileno())
    print('PROSPECTIVE_BANK_TICKET='+str(p),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('pilot','evaluate'))
    p.add_argument('--bank-ticket')
    a=p.parse_args(argv)
    print('PHASE='+PHASE,flush=True)
    if a.mode=='pilot':
        heads=([.07]+[0.0]*24,[0.0]*25)
        for i,f in enumerate(('n8_informative','n12_A1_B11','n8_perfect')):
            result=audit_scene(ac_scene_for(8527+i,f),heads)
            if any(b['k16_regret']>EPS for b in result['branches']):
                raise AssertionError('pilot nonexact full lookahead')
        print('PILOT_MECHANICS=PASS_NONPROSPECTIVE',flush=True)
        return 0
    if not a.bank_ticket:
        print('MISSING_BANK_TICKET_FAIL_CLOSED',flush=True)
        return 4
    heads,digest=reconstruct_ensemble()
    print('HISTORICAL_ENSEMBLE_SHA256='+digest,flush=True)
    if digest!=HISTORICAL_ENSEMBLE_SHA256:
        print('MODEL_HASH_MISMATCH_EVAL_NOT_OPENED',flush=True)
        return 3
    before=hashlib.sha256(heads[0].tobytes()+heads[1].tobytes()).hexdigest()
    reserve_ticket(a.bank_ticket)
    print('EVAL_BEGIN_R20N0AD_FRESH_BANK_CONSUMED',flush=True)
    rows=[]
    for s in STREAMS:
        for f in FAMILIES:
            for index in range(PER_FAMILY):
                obj=ac_scene_for(fresh_seed(s,f,index),f)
                rows.append({'stream':s,'family':f,'index':index,**audit_scene(obj,heads)})
            print('CHECKPOINT stream='+str(s)+' family='+f+' scenes='+str(len(rows)),flush=True)
    summary=summarize(rows)
    checks=summary['safety_checks']
    checks['historical_model_immutable']=before==hashlib.sha256(heads[0].tobytes()+heads[1].tobytes()).hexdigest()
    checks['historical_model_pinned']=digest==HISTORICAL_ENSEMBLE_SHA256
    disposition='BOUNDED_PUBLIC_LOOKAHEAD_COMPUTE_DIAGNOSTIC_ONLY' if all(checks.values()) else 'NONQUAL_SAFETY_OR_REFERENCE_FAILURE'
    print('=== SEND BACK ===',flush=True)
    print('LOOKAHEAD_SUMMARY '+json.dumps(summary,sort_keys=True),flush=True)
    print('SCIENTIFIC_DISPOSITION='+disposition,flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('EVALUATION_EXIT_STATUS='+str(0 if all(checks.values()) else 1),flush=True)
    return 0 if all(checks.values()) else 1

if __name__=='__main__':
    raise SystemExit(main())
