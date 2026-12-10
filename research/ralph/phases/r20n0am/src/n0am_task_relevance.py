"""R20N0AM C2c: bounded, task-relevant calibration information mechanics.

No training, prospective scenes, runtime oracle, or persistent state. The
posterior analysis directly consumes the real frozen R20N0AG/AJ/AK modules.
The exact decision comparator is offline, not a deployable RALPH controller.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import product
import argparse
import json
import math
import random

import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj
import n0ak_calibration_value_diagnostic as ak
import n0al_probe_frontier as al

PHASE = 'R20N0AM_C2C_TASK_RELEVANCE_REFERENCE_MECHANICS_R0'
PILOT_SEED = 41808293
TOL = 3e-10
NEARPERFECT = .999


def scene_arm(scene: aj.AnchoredScene, accuracy: float | None = None):
    """Use genuine frozen AL public cost/quality arm constructor."""
    if accuracy is not None and (not math.isfinite(accuracy) or accuracy < .5 or accuracy >= 1.):
        raise ValueError('accuracy outside validated non-perfect range')
    return al.with_probe_spec(scene, 0., accuracy=accuracy)


def entropy2(pos: float) -> float:
    if not math.isfinite(pos) or pos < -TOL or pos > 1+TOL:
        raise ValueError('invalid probability')
    p = min(1.,max(0.,pos))
    return -sum(x*math.log2(x) for x in (p,1-p) if x>0)


def posterior_y_probability(scene, state):
    return sum(w for _,a,b,_,w in aj.joint_posterior(scene,state) if a*b==1)


def probe_information(scene, state, index):
    """I(Y;Z_i|E) and I(H;Z_i|E), zero cost irrelevant to MI.

    Also measure value of immediately exiting after Z without further reads.
    That quantity is NOT the full sequential value of reading Z.
    """
    state.validate(scene)
    if index < scene.n_base or index >= scene.n_total or not aj.feasible(scene,state,index):
        raise ValueError('expected feasible unread calibration probe')
    prior_y = posterior_y_probability(scene,state)
    prior_h = aj.hypothesis_posterior(scene,state)
    prior_exit = aj.terminal(scene,state)[0]
    predicted = aj.predictive_positive(scene,state,index)
    expected_y_entropy=expected_h_entropy=expected_exit=0.
    for sign,p in ((1,predicted),(-1,1-predicted)):
        if p<=1e-14:continue
        next_state = state.append(scene,index,sign)
        expected_y_entropy += p*entropy2(posterior_y_probability(scene,next_state))
        expected_h_entropy += p*aj.entropy(aj.hypothesis_posterior(scene,next_state))
        expected_exit += p*aj.terminal(scene,next_state)[0]
    iy = entropy2(prior_y)-expected_y_entropy
    ih = aj.entropy(prior_h)-expected_h_entropy
    ve = expected_exit-prior_exit
    if not all(math.isfinite(x) for x in (iy,ih,ve)):
        raise ArithmeticError('nonfinite information/value')
    if min(iy,ih,ve)<-TOL:
        raise AssertionError('conditional information or option value negative')
    return {'information_y_bits':max(0.,iy),
            'information_h_bits':max(0.,ih),
            'immediate_terminal_evsi':max(0.,ve)}



def two_probe_information(scene,state):
    """Conditional information from both calibration probes as a joint vector.

    Captures synergy: either single probe can reveal zero bits about H while
    their agreement reveals a shared-flip partition. Offline counterfactual:
    consumes two READ slots; not a claim that the reward policy selects them.
    """
    if len(scene.probes)!=2 or scene.base.max_reads-len(state.observations)<2:
        raise ValueError('two-probe counterfactual requires two remaining reads')
    i,j=range(scene.n_base,scene.n_total)
    base_y=entropy2(posterior_y_probability(scene,state))
    base_h=aj.entropy(aj.hypothesis_posterior(scene,state))
    p_i=aj.predictive_positive(scene,state,i)
    final_y=final_h=total=0.
    for a,pa in ((1,p_i),(-1,1-p_i)):
        if pa<=1e-14:continue
        mid=state.append(scene,i,a)
        p_j=aj.predictive_positive(scene,mid,j)
        for b,pb in ((1,p_j),(-1,1-p_j)):
            mass=pa*pb
            if mass<=1e-14:continue
            done=mid.append(scene,j,b)
            final_y+=mass*entropy2(posterior_y_probability(scene,done))
            final_h+=mass*aj.entropy(aj.hypothesis_posterior(scene,done))
            total+=mass
    if abs(total-1)>TOL:raise AssertionError('two-probe law not normalized')
    result={'joint_information_y_bits':base_y-final_y,'joint_information_h_bits':base_h-final_h}
    if min(result.values())<-TOL:raise AssertionError('negative two-probe information')
    return {k:max(0.,v) for k,v in result.items()}


def independent_probe_joint(scene,state,index):
    """Independent raw latent-world enumeration P(Y, probe sign | evidence).

    Does not consume production joint_posterior, likelihood or prediction.
    Deliberately reproduces the public *observation law*, not model code.
    """
    state.validate(scene)
    if not scene.n_base <= index < scene.n_total or not aj.feasible(scene,state,index):
        raise ValueError('invalid probe')
    groups=scene.probe_groups
    j=index-scene.n_base
    joint={(y,z):0. for y in (-1,1) for z in (-1,1)}
    denominator=0.
    for hi,h in enumerate(scene.base.hypotheses):
        for a,b in product((-1,1),repeat=2):
            for flips in product((-1,1),repeat=len(h.flip_probabilities)):
                w=.25*scene.base.prior[hi]
                for fp,sgn in zip(h.flip_probabilities,flips):
                    w*=fp if sgn==-1 else 1-fp
                if w<=0:continue
                for read,obs in state.observations:
                    if read < scene.n_base:
                        src=scene.base.sources[read]
                        if src.role=='N':w*=.5
                        else:
                            truth=a if src.role=='A' else b
                            w*=src.intrinsic_accuracy if obs==truth*flips[h.groups[read]] else 1-src.intrinsic_accuracy
                    else:
                        pj=read-scene.n_base
                        acc=scene.probes[pj].accuracy
                        w*=acc if obs==flips[groups[hi][pj]] else 1-acc
                if w<=0:continue
                denominator+=w
                acc=scene.probes[j].accuracy
                for z in (-1,1):
                    joint[(a*b,z)]+=w*(acc if z==flips[groups[hi][j]] else 1-acc)
    if denominator<=0:raise ValueError('impossible evidence')
    return {k:v/denominator for k,v in joint.items()}


def independent_y_information(joint):
    py={y:sum(joint[(y,z)] for z in (-1,1)) for y in (-1,1)}
    pz={z:sum(joint[(y,z)] for y in (-1,1)) for z in (-1,1)}
    result=0.
    for (y,z),v in joint.items():
        if v>0:result+=v*math.log2(v/(py[y]*pz[z]))
    if result<-TOL:raise AssertionError('independent MI negative')
    return max(result,0.)



def independent_two_probe_joint(scene,state):
    """Raw enumeration P(H,Y,Z0,Z1|E), independent of posterior code."""
    state.validate(scene)
    if len(scene.probes)!=2 or len(state.observations)>scene.base.max_reads-2:
        raise ValueError('two-probe law beyond budget')
    out={}
    den=0.
    for hi,h in enumerate(scene.base.hypotheses):
        for a,b in product((-1,1),repeat=2):
            for flips in product((-1,1),repeat=len(h.flip_probabilities)):
                w=.25*scene.base.prior[hi]
                for fp,sgn in zip(h.flip_probabilities,flips):w*=fp if sgn==-1 else 1-fp
                for read,obs in state.observations:
                    if read < scene.n_base:
                        src=scene.base.sources[read]
                        if src.role=='N':w*=.5
                        else:
                            truth=a if src.role=='A' else b
                            w*=src.intrinsic_accuracy if obs==truth*flips[h.groups[read]] else 1-src.intrinsic_accuracy
                    else:
                        j=read-scene.n_base
                        acc=scene.probes[j].accuracy
                        w*=acc if obs==flips[scene.probe_groups[hi][j]] else 1-acc
                if w<=0:continue
                den+=w
                for z0,z1 in product((-1,1),repeat=2):
                    v=w
                    for j,sgn in enumerate((z0,z1)):
                        acc=scene.probes[j].accuracy
                        v*=acc if sgn==flips[scene.probe_groups[hi][j]] else 1-acc
                    key=(hi,a*b,z0,z1)
                    out[key]=out.get(key,0.)+v
    if den<=0:raise ValueError('impossible evidence')
    return {k:v/den for k,v in out.items()}


def independent_two_probe_information(scene,state):
    """Compute I(H;(Z0,Z1)) and I(Y;(Z0,Z1)) from raw law."""
    joint=independent_two_probe_joint(scene,state)
    ph=defaultdict(float);py=defaultdict(float);pz=defaultdict(float)
    phz=defaultdict(float);pyz=defaultdict(float)
    for (h,y,z0,z1),p in joint.items():
        z=(z0,z1)
        ph[h]+=p;py[y]+=p;pz[z]+=p
        phz[(h,z)]+=p;pyz[(y,z)]+=p
    ih=iy=0.
    for (h,z),p in phz.items():
        if p>0:ih+=p*math.log2(p/(ph[h]*pz[z]))
    for (y,z),p in pyz.items():
        if p>0:iy+=p*math.log2(p/(py[y]*pz[z]))
    if min(ih,iy)<-TOL:raise AssertionError('negative independent information')
    return {'joint_information_h_bits':max(0.,ih),'joint_information_y_bits':max(0.,iy)}


def root_probe_competition(scene,state):
    """Quantify root-only opportunity cost; later probe acquisition is distinct."""
    state.validate(scene)
    baseline=ak.no_anchor_scene(scene)
    v_base=aj.exact_plan(baseline,state).value
    policy=aj.exact_plan(scene,state)
    probes=[(i,q) for i,q in policy.root_q if i>=scene.n_base]
    if len(probes)!=len(scene.probes):
        raise AssertionError('expected all probes feasible at post-pair root')
    forced=max(q for _,q in probes)
    if policy.value + TOL < v_base or policy.value+TOL<forced:
        raise AssertionError('optionality or exact root violation')
    return {
        'full_option_value':max(0.,policy.value-v_base),
        'forced_best_probe_minus_baseline':forced-v_base,
        'forced_probe_root_regret':max(0.,policy.value-forced),
        'root_probe_selected':float(policy.action.startswith('READ(') and int(policy.action[5:-1])>=scene.n_base)
            if policy.action.startswith('READ(') else 0.,
    }


def paired_scene(scene, check=False):
    """No prospective samples: integrate all initial pair sign branches exactly."""
    metrics=defaultdict(float)
    for state,mass in ak.paired_branches(scene):
        row=root_probe_competition(scene,state)
        for key,value in row.items():metrics[key]+=mass*value
        probe_stats=[]
        for idx in range(scene.n_base,scene.n_total):
            info=probe_information(scene,state,idx)
            if check:
                law=independent_probe_joint(scene,state,idx)
                if abs(independent_y_information(law)-info['information_y_bits'])>TOL:
                    raise AssertionError('independent direct Y information disagreement')
                py=sum(law[(1,z)] for z in (-1,1))
                pplus=sum(law[(y,1)] for y in (-1,1))
                if abs(py-posterior_y_probability(scene,state))>TOL or abs(pplus-aj.predictive_positive(scene,state,idx))>TOL:
                    raise AssertionError('independent predictive law disagreement')
            probe_stats.append(info)
        joint=two_probe_information(scene,state)
        if check:
            other=independent_two_probe_information(scene,state)
            if any(abs(joint[k]-other[k])>TOL for k in joint):
                raise AssertionError('independent two-probe information disagreement')
        for key,value in joint.items():metrics[key]+=mass*value
        metrics['h_pair_synergy_vs_singles']+=mass*(joint['joint_information_h_bits']-sum(v['information_h_bits'] for v in probe_stats))
        metrics['y_pair_synergy_vs_singles']+=mass*(joint['joint_information_y_bits']-sum(v['information_y_bits'] for v in probe_stats))
        for key in probe_stats[0]:
            metrics['best_single_'+key]+=mass*max(info[key] for info in probe_stats)
            metrics['mean_single_'+key]+=mass*sum(info[key] for info in probe_stats)/len(probe_stats)
    if metrics['full_option_value']<-TOL:raise AssertionError('optionality')
    return dict(metrics)


def pilot():
    records=defaultdict(list)
    rng=random.Random(PILOT_SEED)
    families=('cross_role','high_flip','mixed_cost','mixed_reliability',
              'same_role_split','three_hypotheses','random_probe_control','zero_flip_control')
    for family in families:
        base=ak.make_scene(family,rng)
        out={}
        for key,scene in (('free',scene_arm(base)),('nearperfect_free',scene_arm(base,NEARPERFECT))):
            out[key]=paired_scene(scene,check=True)
        records[family].append(out)
        print('MECHANICS_CHECKPOINT='+family,flush=True)
    # Explicit negative controls: independent random probe and no hidden group flips.
    for control in ('random_probe_control','zero_flip_control'):
        info=records[control][0]['free']
        if info['best_single_information_h_bits']>TOL or info['best_single_information_y_bits']>TOL:
            raise AssertionError('false-green probe control: '+control)
        if info['full_option_value']>TOL:
            raise AssertionError('false-green optionality: '+control)
    return {'phase':PHASE,'pilot_seed':PILOT_SEED,'families':{k:v[0] for k,v in records.items()},
        'scientific_disposition':'C2C_TASK_RELEVANCE_REFERENCE_MECHANICS_ONLY',
        'new_parameters':0,'evaluation_bank':'NOT_OPENED',
        'limits':{'total_sources':8,'max_reads':4,'candidate_hypotheses':4,'probes':2},
        'scope':'nonprospective reference-mechanics pilot; not a scientific value qualification'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('pilot',))
    args=parser.parse_args()
    result=pilot()
    headline={
        'phase':PHASE,'pilot_seed':PILOT_SEED,'evaluation_bank':'NOT_OPENED',
        'nonprospective_families':len(result['families']),
        'cross_role_free':{key:result['families']['cross_role']['free'][key] for key in
            ('best_single_information_h_bits','joint_information_h_bits','joint_information_y_bits','full_option_value','root_probe_selected')},
        'high_flip_free':{key:result['families']['high_flip']['free'][key] for key in
            ('joint_information_h_bits','joint_information_y_bits','full_option_value')},
        'negative_controls':{name:{key:result['families'][name]['free'][key] for key in
            ('joint_information_h_bits','joint_information_y_bits','full_option_value')}
            for name in ('random_probe_control','zero_flip_control')},
        'scientific_disposition':result['scientific_disposition'],
    }
    print('C2C_TASK_RELEVANCE_MECHANICS_SUMMARY '+json.dumps(headline,sort_keys=True,separators=(',',':')),flush=True)
    print('SCIENTIFIC_DISPOSITION=C2C_TASK_RELEVANCE_REFERENCE_MECHANICS_ONLY',flush=True)
    print('EVALUATION_COMPLETED=False',flush=True)

if __name__=='__main__':main()
