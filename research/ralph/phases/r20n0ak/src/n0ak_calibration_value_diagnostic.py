"""R20N0AK: synthetic C2c calibration optionality and identifiability audit.

All decision makers see the same public H hypotheses and the same A/B initial pair.
Only the availability of optional known-sign probes differs. The true H is never
provided to either policy. Known-H reference is offline privileged upper bound.
Inference uses immutable, pinned R20N0AG + R20N0AJ reference mechanics only.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import product
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj

PHASE='R20N0AK_C2C_CALIBRATION_VALUE_IDENTIFIABILITY_DIAGNOSTIC_R0'
SEEDS=(98462111,98462129,98462147)
PILOT_SEED=71939201
FAMILIES=('same_role_split','cross_role','asymmetric','high_flip','mixed_cost',
          'mixed_reliability','moderate_probe_cost','three_hypotheses','weak_probes',
          'zero_flip_control','random_probe_control','prohibitive_cost_control')
CONTROLS=frozenset(('zero_flip_control','random_probe_control','prohibitive_cost_control'))
SCENES_PER_FAMILY=5
PAIR=(0,1)
TOL=2e-9


def make_scene(family,rng):
    if family not in FAMILIES:raise ValueError('unregistered family')
    roles=('A','B','A','B','A','B')
    if family=='asymmetric':roles=('A','B','A','A','A','B')
    accuracies=([.60,.75,.95,.71,.82,.91] if family=='mixed_reliability'
                else [rng.uniform(.79,.97) for _ in roles])
    costs=([.012,.012,.018,.055,.015,.08] if family=='mixed_cost'
           else [rng.uniform(.004,.035) for _ in roles])
    sources=tuple(ag.PublicSource(r,a,c) for r,a,c in zip(roles,accuracies,costs))
    flip=(0.,0.) if family=='zero_flip_control' else ((.44,.44) if family=='high_flip' else (.28,.28))
    g0=(0,0,1,1,0,1)
    g1=(0,1,1,0,1,0)
    if family=='cross_role':g0=(0,1,0,1,0,1)
    if family=='asymmetric':g1=(0,1,0,1,1,0)
    h=(ag.DependencyHypothesis(g0,flip),ag.DependencyHypothesis(g1,flip))
    probe_groups=((0,0),(0,1))
    prior=(.5,.5)
    if family=='three_hypotheses':
        h+=(ag.DependencyHypothesis((0,1,0,1,1,0),(.20,.38)),)
        probe_groups+=((1,1),)
        prior=(.45,.35,.20)
    base=ag.PublicScene(sources,h,prior,4)
    pacc=.72 if family=='weak_probes' else (.98 if family!='random_probe_control' else .5)
    pcost=(.72 if family=='prohibitive_cost_control' else
           .08 if family=='moderate_probe_cost' else .012)
    probes=(aj.CalibrationProbe(pacc,pcost),aj.CalibrationProbe(pacc,pcost))
    return aj.AnchoredScene(base,probes,probe_groups)


def no_anchor_scene(scene):
    return aj.AnchoredScene(scene.base,(),tuple(() for _ in scene.base.hypotheses))


def paired_branches(scene):
    """True mixture law, directly enumerated rather than controller posterior."""
    total=0.
    for signs in product((-1,1),repeat=2):
        by_h=aj.direct_law_for_signs(scene,PAIR,signs)
        mass=sum(by_h)
        if mass < -TOL:raise AssertionError('negative pair probability')
        if mass>0:
            st=aj.AnchorState(tuple(zip(PAIR,signs)))
            yield st,mass
            total+=mass
    if abs(total-1)>TOL:raise AssertionError('pair law not normalized')


def known_h_scene(scene,h):
    base=ag.PublicScene(scene.base.sources,(scene.base.hypotheses[h],),(1.,),scene.base.max_reads)
    return aj.AnchoredScene(base,scene.probes,(scene.probe_groups[h],))


def rollout_policy(scene,state):
    """True Bayesian branch enumeration of a frozen exact planner, no sampling.

    Returns E(reads), E(anchor reads), P(any anchor), E(anchor costs),
    E[terminal H entropy], with the same posterior as the actual scene.
    """
    @lru_cache(maxsize=2048)
    def walk(obs,seen_anchor):
        st=aj.AnchorState(obs)
        d=aj.exact_plan(scene,st)
        if not d.action.startswith('READ('):
            return (0.,0.,float(seen_anchor),0.,aj.entropy(aj.hypothesis_posterior(scene,st)))
        idx=int(d.action[5:-1])
        if not aj.feasible(scene,st,idx):raise AssertionError('infeasible policy action')
        p=aj.predictive_positive(scene,st,idx)
        a=idx>=scene.n_base
        cost=scene.probes[idx-scene.n_base].cost if a else scene.base.sources[idx].cost
        acc=[0.]*5
        for sign,weight in ((1,p),(-1,1-p)):
            if weight<=0:continue
            child=walk(st.append(scene,idx,sign).observations,seen_anchor or a)
            for j,value in enumerate(child):acc[j]+=weight*value
        acc[0]+=1
        acc[1]+=int(a)
        acc[3]+=cost if a else 0.
        return tuple(acc)
    return walk(state.observations,False)


def evaluate_scene(scene,deep_check=False):
    if scene.n_total>8 or scene.base.max_reads!=4 or len(scene.probes)!=2:raise ValueError('unexpected study bounds')
    if scene.base.sources[0].role!='A' or scene.base.sources[1].role!='B':raise ValueError('bad paired roles')
    none=no_anchor_scene(scene)
    sums=defaultdict(float); root_gain=[]
    for pair,p in paired_branches(scene):
        # This is a SAME-EVIDENCE, SAME-BUDGET comparison. Both see H prior
        # and public source specifications. Only calibration availability differs.
        v_base=ag.exact_plan(scene.base,ag.State(pair.observations)).value
        v_none=aj.exact_plan(none,pair).value
        if abs(v_base-v_none)>TOL:raise AssertionError('frozen C2b unanchored value parity')
        v_anchor=aj.exact_plan(scene,pair).value
        if v_anchor+TOL<v_base:raise AssertionError('adding optional probes lowered Bayes value')
        hposterior=aj.hypothesis_posterior(scene,pair)
        vh=sum(w*aj.exact_plan(known_h_scene(scene,h),pair).value
               for h,w in enumerate(hposterior))
        if vh+TOL<v_anchor:raise AssertionError('known-H oracle under Bayes mixture')
        anchor_stats=rollout_policy(scene,pair)
        bare_stats=rollout_policy(none,pair)
        if deep_check:
            aj.verify_independent_posterior(scene,pair)
            aj.verify_independent_posterior(none,pair)
        v_exit=aj.terminal(scene,pair)[0]
        sums['pair_entropy_bits']+=p*aj.entropy(hposterior)
        sums['calibration_value_gain']+=p*(v_anchor-v_base)
        sums['anchor_postpair_gain']+=p*(v_anchor-v_exit)
        sums['no_anchor_postpair_gain']+=p*(v_base-v_exit)
        sums['known_h_value_gap_after_anchor']+=p*(vh-v_anchor)
        sums['anchor_root_disagreement']+=p*(aj.exact_plan(scene,pair).action!=aj.exact_plan(none,pair).action)
        sums['expected_additional_reads']+=p*anchor_stats[0]
        sums['expected_anchor_reads']+=p*anchor_stats[1]
        sums['any_anchor_probability']+=p*anchor_stats[2]
        sums['expected_anchor_cost']+=p*anchor_stats[3]
        sums['anchor_policy_h_information_bits']+=p*(aj.entropy(hposterior)-anchor_stats[4])
        sums['no_anchor_policy_h_information_bits']+=p*(aj.entropy(hposterior)-bare_stats[4])
        root_gain.append(v_anchor-v_base)
    # Full-source ceilings are offline diagnostics; reading everything can exceed budget.
    base_info=aj.direct_information_bits(scene,tuple(range(scene.n_base)))
    full_info=aj.direct_information_bits(scene,tuple(range(scene.n_total)))
    cal_only=aj.direct_information_bits(scene,(scene.n_base,scene.n_base+1))
    sums['all_base_information_bits']=base_info
    sums['all_with_anchors_information_bits']=full_info
    sums['full_observation_calibration_information_gain_bits']=full_info-base_info
    sums['calibration_only_information_bits']=cal_only
    sums['unresolved_after_all_observations_bits']=aj.entropy(scene.base.prior)-full_info
    sums['expected_anchor_policy_h_entropy_bits']=sums['pair_entropy_bits']-sums['anchor_policy_h_information_bits']
    if any(not math.isfinite(v) for v in sums.values()):raise AssertionError('nonfinite result')
    for key in ('calibration_value_gain','known_h_value_gap_after_anchor','full_observation_calibration_information_gain_bits',
                'anchor_policy_h_information_bits','no_anchor_policy_h_information_bits'):
        if sums[key]<-TOL:raise AssertionError('negative information/value gap '+key)
    if sums['expected_additional_reads']>2+TOL or sums['expected_anchor_reads']>2+TOL:
        raise AssertionError('budget exceeded')
    if sums['any_anchor_probability']>1+TOL:raise AssertionError('probability exceeded')
    return dict(sums)


def average(rows):
    if not rows:raise ValueError('empty collection')
    return {k:sum(r[k] for r in rows)/len(rows) for k in rows[0]}


def run(pilot=False):
    seeds=(PILOT_SEED,) if pilot else SEEDS
    count=1 if pilot else SCENES_PER_FAMILY
    records=[]; fams=defaultdict(list); streams=defaultdict(list)
    started=time.perf_counter()
    for seed in seeds:
        rng=random.Random(seed)
        for family in FAMILIES:
            for index in range(count):
                scene=make_scene(family,rng)
                record=evaluate_scene(scene,deep_check=(pilot and index==0))
                records.append(record);fams[family].append(record);streams[seed].append(record)
            if not pilot:print(f'EVAL_CHECKPOINT seed={seed} family={family}',flush=True)
    if len(records)!=len(seeds)*len(FAMILIES)*count:raise AssertionError('cardinality mismatch')
    families={k:average(v) for k,v in fams.items()}
    for control in CONTROLS:
        if abs(families[control]['calibration_value_gain'])>TOL:
            raise AssertionError('calibration value in negative control '+control)
        if families[control]['expected_anchor_reads']>TOL:
            raise AssertionError('calibration selected in negative control '+control)
    summary=average(records)
    return {'phase':PHASE,'seeds':list(seeds),'scenes':len(records),
        'target_scenes':len(records)-len(seeds)*len(CONTROLS)*count,
        'control_scenes':len(seeds)*len(CONTROLS)*count,
        'summary':summary,'families':families,
        'streams':{str(seed):average(rows) for seed,rows in streams.items()},
        'safety':{'controls_zero_calibration_value':True,'c2b_unanchored_parity':True,
            'all_source_information_enumeration':True,'nonnegative_option_value':True,
            'known_h_upper_bound':True,'same_public_initial_pair':True,'read_cap':True,
            'no_hidden_h_in_policy':True},'trained_parameters':0,
        'interpretive':{'known_h_is_privileged_offline_reference':True,
          'complete_source_information_exceeds_read_budget':True,
          'comparison_conditions':'same public H candidates and initial A/B pair; only probe availability differs'},
        'runtime_s':round(time.perf_counter()-started,4),
        'scientific_disposition':('PILOT_NONPROSPECTIVE' if pilot else 'C2C_CALIBRATION_VALUE_IDENTIFIABILITY_DIAGNOSTIC_ONLY')}


def reserve_bank(ticket):
    path=Path(ticket)
    if not path.parent.is_dir() or path.parent.is_symlink() or path.exists() or path.is_symlink():
        raise RuntimeError('bank registry unavailable or already consumed')
    metadata={'phase':PHASE,'status':'CONSUMED_AT_EVAL_BEGIN','seeds':SEEDS,
              'families':FAMILIES,'count_per_family':SCENES_PER_FAMILY,
              'protocol_sha256':hashlib.sha256((Path(__file__).resolve().parent/'protocol.json').read_bytes()).hexdigest()}
    fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)
    with os.fdopen(fd,'w') as f:
        json.dump(metadata,f,sort_keys=True,separators=(',',':'))
        f.write('\n');f.flush();os.fsync(f.fileno())
    print('EVAL_BEGIN bank_reserved='+str(path),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('pilot','evaluate'))
    p.add_argument('--bank-ticket')
    args=p.parse_args()
    if args.mode=='evaluate':
        if not args.bank_ticket:raise SystemExit('bank registry ticket required')
        reserve_bank(args.bank_ticket)
    elif args.bank_ticket:raise SystemExit('pilot cannot reserve bank')
    result=run(pilot=args.mode=='pilot')
    print('C2C_CALIBRATION_VALUE_SUMMARY '+json.dumps(result,sort_keys=True,separators=(',',':')),flush=True)
    print('SCIENTIFIC_DISPOSITION='+result['scientific_disposition'],flush=True)
    print('EVALUATION_EXIT_STATUS=0',flush=True)

if __name__=='__main__':main()
