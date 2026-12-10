"""R20N0AI: bounded, offline-only C2b hypothesis-identifiability ceiling audit.

Separates the information available about a latent source partition from the
information actually acquired by reward-optimal evidence selection. All policy
branches use public C2b Bayes posteriors; no hidden-H oracle enters inference.
The full-observation ceiling is diagnostic only (it ignores the legal budget).
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import n0ag_latent_partition_reference as ref
import n0ah_latent_dependency_value_audit as parent

PHASE = 'R20N0AI_C2B_IDENTIFIABILITY_CEILING_DIAGNOSTIC_R0'
FAMILIES = parent.FAMILIES
CONTROL_FAMILIES = parent.CONTROL_FAMILIES
SEEDS = (97550111, 97550129, 97550147)
PILOT_SEED = 97550999
SCENES_PER_FAMILY = 5
TOL = 3e-9
MAX_FULL_ASSIGNMENTS = 256
MAX_POLICY_STATES = 20000


def entropy(dist):
    return -sum(p * math.log2(p) for p in dist if p > 0.)


def _read_probs(scene, state, index):
    p = ref.predictive_positive(scene, state, index)
    return ((1,p),(-1,1.-p))


class InformationPlanner:
    """Maximize expected reduction in H entropy with <= legal remaining READs.

    This is a diagnostic arm, not a reward-optimal or cost-aware inference policy.
    Reads may cost reward; they cost nothing in the entropy-only objective.
    Tie-break to EXIT when no strict information improvement exists.
    """
    def __init__(self,scene):
        self.scene = scene
        self.calls = 0

    @lru_cache(maxsize=MAX_POLICY_STATES)
    def choose(self,obs):
        self.calls += 1
        if self.calls > MAX_POLICY_STATES:
            raise RuntimeError('information planner node bound exceeded')
        state = ref.State(obs)
        state.validate(self.scene)
        best = -entropy(ref.hypothesis_posterior(self.scene,state))
        action = 'EXIT'
        if len(obs) >= self.scene.max_reads:
            return best,action
        for index in range(len(self.scene.sources)):
            if not ref.feasible(self.scene,state,index):
                continue
            q = 0.
            for sign,p in _read_probs(self.scene,state,index):
                if p > 0.:
                    child = state.append(self.scene,index,sign)
                    q += p*self.choose(child.observations)[0]
            if q > best+ref.TIE_EPS:
                best,action=q,f'READ({index})'
        return best,action


class ValuePlanner:
    """Use the frozen exact reward planner, including true read costs."""
    def __init__(self,scene):
        self.scene=scene

    @lru_cache(maxsize=MAX_POLICY_STATES)
    def choose(self,obs):
        decision=ref.exact_plan(self.scene,ref.State(obs),max_nodes=ref.MAX_NODES)
        return decision.value,decision.action


def evaluate_policy(scene,start,planner):
    """Expected true reward, number of future reads and terminal H entropy."""
    @lru_cache(maxsize=MAX_POLICY_STATES)
    def walk(obs):
        state=ref.State(obs)
        _,action=planner.choose(obs)
        if action=='EXIT' or action.startswith('EXIT('):
            return ref.terminal(scene,state)[0],0.,entropy(ref.hypothesis_posterior(scene,state))
        if not (action.startswith('READ(') and action.endswith(')')):
            raise AssertionError('invalid policy action')
        index=int(action[5:-1])
        if not ref.feasible(scene,state,index):
            raise AssertionError('infeasible policy read')
        value=-scene.sources[index].cost
        reads=1.
        h_ent=0.
        for sign,p in _read_probs(scene,state,index):
            if p<=0.:continue
            child=state.append(scene,index,sign)
            v,r,e=walk(child.observations)
            value+=p*v
            reads+=p*r
            h_ent+=p*e
        return value,reads,h_ent
    return walk(start.observations)


def independent_predictive_positive(scene,state,index):
    """Direct finite latent-world predictive independent of frozen posterior code."""
    if index in {i for i,_ in state.observations}:
        raise ValueError('source already observed')
    numerator=0.
    denominator=0.
    for h_idx,(hyp,ph) in enumerate(zip(scene.hypotheses,scene.prior)):
        for a,b in product((-1,1),repeat=2):
            for flips in product((-1,1),repeat=len(hyp.flip_probabilities)):
                mass=ph*.25
                for p,sgn in zip(hyp.flip_probabilities,flips):
                    mass*=p if sgn==-1 else 1.-p
                for i,sgn in state.observations:
                    mass*=ref.sensor_likelihood(scene.sources[i],sgn,a,b,flips[hyp.groups[i]])
                if mass<=0.:continue
                denominator+=mass
                numerator+=mass*ref.sensor_likelihood(scene.sources[index],1,a,b,flips[hyp.groups[index]])
    if denominator<=0.:
        raise ValueError('zero-probability observation history')
    return numerator/denominator


def full_observation_h_entropy(scene):
    """Independent exhaustive latent-world likelihood for ALL source signs.

    Does not call ref.joint_posterior or ref.hypothesis_posterior at completed
    histories. This is a budget-exceeding information upper bound, not a policy.
    """
    n=len(scene.sources)
    if 2**n>MAX_FULL_ASSIGNMENTS:
        raise RuntimeError('all-source enumeration bound exceeded')
    latent=[]
    for h_idx,(h,prior) in enumerate(zip(scene.hypotheses,scene.prior)):
        for a,b in product((-1,1),repeat=2):
            for flips in product((-1,1),repeat=len(h.flip_probabilities)):
                prob=prior*.25
                for p,sgn in zip(h.flip_probabilities,flips):
                    prob*=p if sgn == -1 else 1.-p
                if prob>0.:
                    latent.append((h_idx,a,b,flips,prob))
    output_ent=0.
    full_mass=0.
    for signs in product((-1,1),repeat=n):
        h_mass=[0.]*len(scene.hypotheses)
        for h_idx,a,b,flips,prior in latent:
            hypothesis=scene.hypotheses[h_idx]
            mass=prior
            for index,sign in enumerate(signs):
                mass*=ref.sensor_likelihood(scene.sources[index],sign,a,b,flips[hypothesis.groups[index]])
                if mass==0:break
            h_mass[h_idx]+=mass
        evidence_p=sum(h_mass)
        if evidence_p<=0.:continue
        full_mass+=evidence_p
        output_ent+=evidence_p*entropy(tuple(p/evidence_p for p in h_mass))
    if abs(full_mass-1.)>2e-10:
        raise AssertionError('independent full-observation law not normalized')
    return output_ent


def one_scene(scene):
    if scene.max_reads!=4 or len(scene.sources)>8:
        raise ValueError('unexpected C2b experimental bounds')
    info=InformationPlanner(scene)
    value=ValuePlanner(scene)
    aggregate=defaultdict(float)
    for state,pair_prob in parent.pair_outcomes(scene):
        # Fail-closed against a common-mode posterior predictive defect.
        verified=0
        for index in range(len(scene.sources)):
            if not ref.feasible(scene,state,index):continue
            if abs(ref.predictive_positive(scene,state,index)-independent_predictive_positive(scene,state,index))>TOL:
                raise AssertionError('independent public predictive parity failure')
            verified+=1
            if verified==2:break
        h0=entropy(ref.hypothesis_posterior(scene,state))
        baseline=ref.terminal(scene,state)[0]
        val, val_reads, val_h=evaluate_policy(scene,state,value)
        inf, inf_reads, inf_h=evaluate_policy(scene,state,info)
        exact=ref.exact_plan(scene,state)
        if abs(val-exact.value)>TOL:
            raise AssertionError('reward policy differs from frozen exact DP')
        if inf>val+TOL:
            raise AssertionError('information planner exceeds Bayes reward optimum')
        if val_h+TOL<inf_h:
            raise AssertionError('information planner acquired less information than value planner')
        aggregate['initial_h_entropy_bits']+=pair_prob*h0
        aggregate['value_policy_information_bits']+=pair_prob*(h0-val_h)
        aggregate['information_policy_information_bits']+=pair_prob*(h0-inf_h)
        aggregate['value_policy_postpair_gain']+=pair_prob*(val-baseline)
        aggregate['information_policy_postpair_gain']+=pair_prob*(inf-baseline)
        aggregate['value_policy_reads']+=pair_prob*val_reads
        aggregate['information_policy_reads']+=pair_prob*inf_reads
        aggregate['root_action_disagreement']+=pair_prob*(value.choose(state.observations)[1]!=info.choose(state.observations)[1])
        for h,w in enumerate(ref.hypothesis_posterior(scene,state)):
            sh=parent.singleton(scene,h)
            aggregate['known_h_oracle_gain']+=pair_prob*w*(ref.exact_plan(sh,state).value-baseline)
    aggregate['all_sources_information_bits']=aggregate['initial_h_entropy_bits']-full_observation_h_entropy(scene)
    aggregate['unacquired_budget_information_bits']=aggregate['information_policy_information_bits']-aggregate['value_policy_information_bits']
    aggregate['unobservable_within_budget_bits']=aggregate['all_sources_information_bits']-aggregate['information_policy_information_bits']
    aggregate['unobservable_even_with_all_sources_bits']=aggregate['initial_h_entropy_bits']-aggregate['all_sources_information_bits']
    aggregate['reward_cost_of_information_policy']=aggregate['value_policy_postpair_gain']-aggregate['information_policy_postpair_gain']
    aggregate['known_h_value_gap']=aggregate['known_h_oracle_gain']-aggregate['value_policy_postpair_gain']
    aggregate['initial_pair_information_bits']=entropy(scene.prior)-aggregate['initial_h_entropy_bits']
    numeric=tuple(aggregate.values())
    if any(not math.isfinite(x) for x in numeric):
        raise AssertionError('nonfinite output')
    if any(aggregate[key]<-TOL for key in ('initial_pair_information_bits','value_policy_information_bits',
       'unacquired_budget_information_bits','unobservable_within_budget_bits',
       'unobservable_even_with_all_sources_bits','reward_cost_of_information_policy','known_h_value_gap')):
        raise AssertionError('negative information/value dominance gap')
    if aggregate['information_policy_reads']>2.+TOL or aggregate['value_policy_reads']>2.+TOL:
        raise AssertionError('read-budget violation')
    if abs(sum(aggregate[k] for k in ('value_policy_information_bits','unacquired_budget_information_bits',
       'unobservable_within_budget_bits','unobservable_even_with_all_sources_bits'))-aggregate['initial_h_entropy_bits'])>TOL:
        raise AssertionError('information-ceiling decomposition failure')
    return dict(aggregate)


def average(records):
    if not records:raise ValueError('empty records')
    return {k:sum(item[k] for item in records)/len(records) for k in records[0]}


def run(pilot=False):
    seeds=(PILOT_SEED,) if pilot else SEEDS
    per_family=1 if pilot else SCENES_PER_FAMILY
    records=[];families=defaultdict(list);streams=defaultdict(list)
    start=time.perf_counter()
    for seed in seeds:
        rng=random.Random(seed)
        for family in FAMILIES:
            for _ in range(per_family):
                record=one_scene(parent.make_scene(family,rng))
                records.append(record);families[family].append(record);streams[seed].append(record)
            if not pilot:
                print('EVAL_CHECKPOINT seed='+str(seed)+' family='+family,flush=True)
    total_expected=len(seeds)*len(FAMILIES)*per_family
    if len(records)!=total_expected:raise AssertionError('scene cardinality mismatch')
    family_stats={f:average(items) for f,items in families.items()}
    for fam in CONTROL_FAMILIES:
        if abs(family_stats[fam]['all_sources_information_bits'])>TOL or abs(family_stats[fam]['known_h_value_gap'])>TOL:
            raise AssertionError('zero-information control violated: '+fam)
    result={
        'phase':PHASE,'scenes':len(records),'target_scenes':len(records)-len(seeds)*len(CONTROL_FAMILIES)*per_family,
        'control_scenes':len(seeds)*len(CONTROL_FAMILIES)*per_family,
        'seeds':list(seeds),'summary':average(records),'families':family_stats,
        'streams':{str(seed):average(rows) for seed,rows in streams.items()},
        'safety':{'all_source_enumeration_normalized':True,'independent_full_law':True,
          'information_monotonicity':True,'no_hidden_H_in_policy':True,'reward_bayes_optimum':True,
          'node_and_source_bounds':True,'controls_zero_information':True},
        'scientific_disposition':'C2B_IDENTIFIABILITY_CEILING_DIAGNOSTIC_ONLY' if not pilot else 'PILOT_NONPROSPECTIVE',
        'new_parameters':0,'trained_ensembles':0,'runtime_s':round(time.perf_counter()-start,6),
        'interpretive_only':{'full_information_is_budget_exceeding':True,
          'information_optimized_policy_ignores_read_costs_in_action_choice':True}
    }
    return result


def reserve(ticket):
    path=Path(ticket)
    if not path.parent.is_dir() or path.parent.is_symlink() or path.exists() or path.is_symlink():
        raise RuntimeError('registry unavailable or prospective bank consumed')
    metadata={'phase':PHASE,'status':'CONSUMED_AT_EVAL_BEGIN','seeds':SEEDS,
      'families':FAMILIES,'scenes_per_family':SCENES_PER_FAMILY,
      'protocol_sha256':hashlib.sha256((Path(__file__).resolve().parent/'protocol.json').read_bytes()).hexdigest()}
    fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)
    with os.fdopen(fd,'w') as out:
        json.dump(metadata,out,sort_keys=True,separators=(',',':'))
        out.write('\n');out.flush();os.fsync(out.fileno())
    print('EVAL_BEGIN bank_reserved='+str(path),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('pilot','evaluate'))
    parser.add_argument('--bank-ticket')
    args=parser.parse_args()
    if args.mode=='evaluate':
        if not args.bank_ticket:raise SystemExit('bank ticket required')
        reserve(args.bank_ticket)
    elif args.bank_ticket:raise SystemExit('pilot cannot reserve a bank')
    out=run(pilot=args.mode=='pilot')
    print('C2B_IDENTIFIABILITY_SUMMARY '+json.dumps(out,sort_keys=True,separators=(',',':')),flush=True)
    print('SCIENTIFIC_DISPOSITION='+out['scientific_disposition'],flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('EVALUATION_EXIT_STATUS=0',flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
