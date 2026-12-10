"""R20N0AN: distinguish joint probe *information* from joint probe *decision value*.

Mechanics-only, deterministic, no new trained parameters. The limited-policy
reference is an offline diagnostic consuming immutable actual AG/AJ/AK/AL/AM.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from collections import defaultdict
import argparse, json, math, random

import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj
import n0ak_calibration_value_diagnostic as ak
import n0al_probe_frontier as al
import n0am_task_relevance as am

PHASE = 'R20N0AN_C2C_PROBE_PAIR_DECISION_VALUE_MECHANICS_R0'
SEED = 51830921
FAMILIES = ('cross_role','high_flip','mixed_cost','mixed_reliability',
            'same_role_split','three_hypotheses','random_probe_control','zero_flip_control')
CONTROLS = ('random_probe_control','zero_flip_control')
TOL = 3e-9

@dataclass(frozen=True)
class LimitedDecision:
    value: float
    action: str
    root_q: tuple[tuple[int,float],...]
    nodes: int


def is_probe(scene,index):
    return index >= scene.n_base


def paid_cost(scene,index):
    return scene.probes[index-scene.n_base].cost if is_probe(scene,index) else scene.base.sources[index].cost


def limited_plan(scene:aj.AnchoredScene,state:aj.AnchorState,max_probes:int=1,max_nodes:int=aj.MAX_NODES)->LimitedDecision:
    """Exact expected reward with at most max_probes TOTAL calibration reads.

    This is a constrained offline policy, not an inference/runtime adapter.
    No redefinition of the posterior, source types or terminal evaluator.
    """
    state.validate(scene)
    if type(max_probes) is not int or not 0<=max_probes<=2:
        raise ValueError('probe count must be within [0,2]')
    if type(max_nodes) is not int or not 1<=max_nodes<=aj.MAX_NODES:
        raise ValueError('invalid node cap')
    if sum(is_probe(scene,i) for i,_ in state.observations)>max_probes:
        raise ValueError('history violates probe bound')
    nodes=0
    @lru_cache(maxsize=aj.MAX_NODES)
    def value(obs):
        nonlocal nodes
        nodes+=1
        if nodes>max_nodes: raise RuntimeError('restricted exact node cap exceeded')
        s=aj.AnchorState(obs)
        best=aj.terminal(scene,s)[0]
        used=sum(is_probe(scene,i) for i,_ in obs)
        for i in range(scene.n_total):
            if is_probe(scene,i) and used>=max_probes: continue
            if not aj.feasible(scene,s,i): continue
            plus=aj.predictive_positive(scene,s,i)
            q=-paid_cost(scene,i)
            if plus>0: q+=plus*value(s.append(scene,i,1).observations)
            if plus<1: q+=(1-plus)*value(s.append(scene,i,-1).observations)
            if q>best+ag.TIE_EPS:best=q
        return best
    best,action=aj.terminal(scene,state)
    root=[]
    used=sum(is_probe(scene,i) for i,_ in state.observations)
    for i in range(scene.n_total):
        if is_probe(scene,i) and used>=max_probes:continue
        if not aj.feasible(scene,state,i):continue
        plus=aj.predictive_positive(scene,state,i)
        q=-paid_cost(scene,i)
        if plus>0:q+=plus*value(state.append(scene,i,1).observations)
        if plus<1:q+=(1-plus)*value(state.append(scene,i,-1).observations)
        root.append((i,q))
        if q>best+ag.TIE_EPS:best,action=q,'READ('+str(i)+')'
    return LimitedDecision(best,action,tuple(root),nodes)


def direct_world_y_plus(scene,state):
    """Independent P(Y=+1|E) via finite latent A,B,H and group-error states.

    Does not use frozen joint_posterior, posterior_y_probability, predictive_positive,
    or terminal. It is a nonprospective cross-check, not a runtime oracle.
    """
    state.validate(scene)
    mass=yplus=0.
    for hi,h in enumerate(scene.base.hypotheses):
        for a,b in product((-1,1),repeat=2):
            for flips in product((-1,1),repeat=len(h.flip_probabilities)):
                w=scene.base.prior[hi]*.25
                for p,f in zip(h.flip_probabilities,flips):w*=p if f==-1 else 1-p
                for index,sign in state.observations:
                    if index<scene.n_base:
                        s=scene.base.sources[index]
                        if s.role=='N':w*=.5
                        else:
                            truth=a if s.role=='A' else b
                            w*=s.intrinsic_accuracy if sign==truth*flips[h.groups[index]] else 1-s.intrinsic_accuracy
                    else:
                        j=index-scene.n_base
                        p=scene.probes[j]
                        w*=p.accuracy if sign==flips[scene.probe_groups[hi][j]] else 1-p.accuracy
                mass+=w
                if a*b==1:yplus+=w
    if mass<=0:raise ValueError('impossible evidence in direct-world reference')
    return yplus/mass


def direct_world_exit(scene,state):
    p=direct_world_y_plus(scene,state)
    roles={scene.base.sources[i].role for i,_ in state.observations if i<scene.n_base}
    if {'A','B'}.issubset(roles) and abs(2*p-1)>ag.UNKNOWN+ag.TIE_EPS:
        return abs(2*p-1)
    return ag.UNKNOWN


def direct_probability_plus(scene,state,index):
    """Independent conditional P(sign=+1|history) from the direct public law."""
    ids=tuple(i for i,_ in state.observations)
    obs=tuple(z for _,z in state.observations)
    denom=sum(aj.direct_law_for_signs(scene,ids,obs))
    if denom<=0:raise ValueError('impossible history')
    numerator=sum(aj.direct_law_for_signs(scene,ids+(index,),obs+(1,)))
    p=numerator/denom
    if p < -TOL or p>1+TOL:raise ArithmeticError('invalid raw branch probability')
    return min(1.,max(0.,p))


def enumerate_two_step(scene,state,max_probes):
    """Independent explicit depth-2 action/outcome enumeration for postpair states.

    Uses raw-world predictive and terminal reference, not the restricted DP
    function, its internal cache, or production public predictive helper.
    """
    state.validate(scene)
    if scene.base.max_reads-len(state.observations)!=2:raise ValueError('requires two reads remaining')
    if type(max_probes) is not int or not 0<=max_probes<=2:raise ValueError('invalid restriction')
    def action_candidates(st):
        used=sum(is_probe(scene,i) for i,_ in st.observations)
        return [i for i in range(scene.n_total) if aj.feasible(scene,st,i)
                and not (is_probe(scene,i) and used>=max_probes)]
    def last(st):
        best=direct_world_exit(scene,st)
        for i in action_candidates(st):
            plus=direct_probability_plus(scene,st,i)
            q=-paid_cost(scene,i)
            for z,w in ((1,plus),(-1,1-plus)):
                if w>1e-14:q+=w*direct_world_exit(scene,st.append(scene,i,z))
            if q>best+ag.TIE_EPS:best=q
        return best
    best=direct_world_exit(scene,state)
    for i in action_candidates(state):
        plus=direct_probability_plus(scene,state,i)
        q=-paid_cost(scene,i)
        for z,w in ((1,plus),(-1,1-plus)):
            if w>1e-14:q+=w*last(state.append(scene,i,z))
        if q>best+ag.TIE_EPS:best=q
    return best


def two_probe_policy_probability(scene,state):
    """Under full exact optimal policy, probability BOTH remaining reads are probes."""
    d=aj.exact_plan(scene,state)
    if not d.action.startswith('READ('):return 0.
    first=int(d.action[5:-1])
    if not is_probe(scene,first):return 0.
    pp=aj.predictive_positive(scene,state,first)
    total=0.
    for sign,mass in ((1,pp),(-1,1-pp)):
        if mass<=0:continue
        next_state=state.append(scene,first,sign)
        nxt=aj.exact_plan(scene,next_state).action
        if nxt.startswith('READ(') and is_probe(scene,int(nxt[5:-1])):total+=mass
    return total


def paired_metrics(scene, independent=False):
    if scene.n_base!=6 or len(scene.probes)!=2 or scene.base.max_reads!=4:
        raise ValueError('unexpected fixed C2c dimensions')
    result=defaultdict(float)
    for state,mass in ak.paired_branches(scene):
        decisions=[limited_plan(scene,state,k) for k in (0,1,2)]
        v0,v1,v2=(x.value for x in decisions)
        exact=aj.exact_plan(scene,state)
        original=aj.exact_plan(ak.no_anchor_scene(scene),state)
        if not v0-TOL<=v1<=v2+TOL or abs(v2-exact.value)>TOL or abs(v0-original.value)>TOL:
            raise AssertionError('restricted hierarchy or frozen exact planner parity')
        if independent:
            aj.verify_independent_posterior(scene,state)
            for k,v in enumerate((v0,v1,v2)):
                if abs(enumerate_two_step(scene,state,k)-v)>TOL:
                    raise AssertionError('direct-world constrained reference disagrees')
            if abs(direct_world_exit(scene,state)-aj.terminal(scene,state)[0])>TOL:
                raise AssertionError('direct-world terminal check failed')
        result['one_probe_value']+=mass*(v1-v0)
        result['second_probe_incremental_value']+=mass*(v2-v1)
        result['all_probe_option_value']+=mass*(v2-v0)
        result['two_probe_execution_probability']+=mass*two_probe_policy_probability(scene,state)
        result['full_policy_root_probe_probability']+=mass*float(exact.action.startswith('READ(') and is_probe(scene,int(exact.action[5:-1])))
        result['one_probe_root_differs']+=mass*float(decisions[1].action!=exact.action)
        result['best_root_wrong_without_pair_permission']+=mass*max(0.,v2-v1)
    synergy=am.paired_scene(scene,check=independent)
    for key in ('joint_information_h_bits','joint_information_y_bits','best_single_information_h_bits',
                'h_pair_synergy_vs_singles','y_pair_synergy_vs_singles'):
        result[key]=synergy[key]
    if abs(result['one_probe_value']+result['second_probe_incremental_value']-result['all_probe_option_value'])>TOL:
        raise AssertionError('additive option decomposition failed')
    if any(not math.isfinite(v) for v in result.values()) or min(result['one_probe_value'],result['second_probe_incremental_value'])<-TOL:
        raise AssertionError('invalid value accounting')
    return dict(result)


def pilot():
    rng=random.Random(SEED)
    rows={}
    for family in FAMILIES:
        scene=ak.make_scene(family,rng)
        rows[family]={}
        for name,arm in (('free',am.scene_arm(scene)),('nearperfect_free',am.scene_arm(scene,.999))):
            rows[family][name]=paired_metrics(arm,independent=True)
        print('MECHANICS_CHECKPOINT='+family,flush=True)
    for control in CONTROLS:
        if rows[control]['free']['all_probe_option_value']>TOL:
            raise AssertionError('false-green zero probe value control')
    return {'phase':PHASE,'pilot_seed':SEED,'families':rows,'new_parameters':0,
            'evaluation_bank':'NOT_OPENED',
            'scientific_disposition':'C2C_PROBE_PAIR_DECISION_VALUE_MECHANICS_ONLY'}


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pilot',));p.parse_args()
    result=pilot()
    compact={}
    for fam,arms in result['families'].items():
        compact[fam]={arm:{k:row[k] for k in ('one_probe_value','second_probe_incremental_value',
            'all_probe_option_value','two_probe_execution_probability','joint_information_h_bits')}
            for arm,row in arms.items()}
    print('C2C_PROBE_PAIR_VALUE_SUMMARY '+json.dumps({'phase':PHASE,'pilot_seed':SEED,
        'families':compact,'scientific_disposition':result['scientific_disposition']},sort_keys=True,separators=(',',':')),flush=True)
    print('SCIENTIFIC_DISPOSITION='+result['scientific_disposition'],flush=True)
    print('EVALUATION_COMPLETED=False',flush=True)

if __name__=='__main__':main()
