"""R20N0AH: offline diagnostic of value of Bayesian latent-partition updating.

All policies share the same public scene and candidate hypothesis list except the
explicit known-H oracle. True-policy value uses the full latent mixture law,
never a comparator's self-believed observation probabilities. Bounded to the
frozen R20N0AG 8-source, 4-hypothesis, 4-read world and two post-pair reads.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import n0ag_latent_partition_reference as ref

PHASE='R20N0AH_C2B_LATENT_DEPENDENCY_VALUE_DIAGNOSTIC_R0'
SEEDS=(96112011,96112029,96112047)
FAMILIES=('same_role_split','cross_role','asymmetric','high_flip','mixed_cost',
          'mixed_reliability','skew_prior','three_hypotheses','zero_flip_control',
          'singleton_control')
SCENES_PER_FAMILY=5
CONTROL_FAMILIES=frozenset(('zero_flip_control','singleton_control'))
MAX_SCENES=len(SEEDS)*len(FAMILIES)*SCENES_PER_FAMILY
PAIR_INDICES=(0,1)
TOL=2e-9


def singleton(scene,h):
    return ref.PublicScene(scene.sources,(scene.hypotheses[h],),(1.,),scene.max_reads)


def entropy(dist):
    return -sum(p*math.log2(p) for p in dist if p>0)


def make_scene(family, rng):
    if family not in FAMILIES:raise ValueError('unregistered scene family')
    n=8 if family not in ('asymmetric','singleton_control') else 6
    roles=['A','B']+[('A' if i%2==0 else 'B') for i in range(2,n)]
    if family=='asymmetric':roles=['A','B','A','A','A','B']
    if family=='mixed_reliability':acc=[.64,.70,.96,.58,.83,.92,.69,.88][:n]
    elif family=='high_flip':acc=[.89,.94,.91,.87,.96,.93,.90,.88][:n]
    else:acc=[rng.uniform(.77,.97) for _ in range(n)]
    costs=[rng.uniform(.005,.045) for _ in range(n)]
    if family=='mixed_cost':costs=[.007,.011,.005,.13,.08,.002,.095,.025][:n]
    if family=='asymmetric':costs=[.012,.012,.02,.04,.012,.055]
    sources=tuple(ref.PublicSource(r,a,c) for r,a,c in zip(roles,acc,costs))
    # All candidate hypotheses enumerate complete partitions without unused IDs.
    def hyp(groups,probs):return ref.DependencyHypothesis(tuple(groups),tuple(probs))
    if family=='singleton_control':
        hypotheses=(hyp((0,0,1,1,0,1),(.2,.3)),)
        prior=(1.,)
    else:
        g0=(0,0,0,0,0,0,0,0)[:n]
        g1=tuple(i%2 for i in range(n))
        g2=tuple(0 if i< n//2 else 1 for i in range(n))
        if family=='cross_role':
            g0=tuple(0 if roles[i]=='A' else 1 for i in range(n))
            g1=tuple(i%2 for i in range(n))
            g2=(0,0,1,1,0,0,1,1)[:n]
            # g0 and g1 are equal for default alternating roles, use nontrivial split.
            g1=(0,0,1,1,0,0,1,1)[:n]
            g2=(0,1,0,1,1,0,1,0)[:n]
        if family=='same_role_split':
            g1=(0,1,1,0,0,1,1,0)[:n]
        if family=='asymmetric':
            g1=(0,0,1,1,0,1)
            g2=(0,1,0,1,0,1)
        if family=='zero_flip_control':
            hypotheses=(hyp(g0,(0.,)),hyp(g1,(0.,0.)))
        else:
            p=.43 if family=='high_flip' else (.30 if family in ('same_role_split','cross_role') else .24)
            hypotheses=(hyp(g0,(p,)* (max(g0)+1)),hyp(g1,(p,p)))
            if family=='three_hypotheses':
                hypotheses+=(hyp(g2,(.17,.39)),)
        prior=(.45,.35,.20) if family=='three_hypotheses' else ((.8,.2) if family=='skew_prior' else (.5,.5))
    return ref.PublicScene(sources,hypotheses,prior,4)


@lru_cache(maxsize=512)
def frozen_h(scene,h):
    return singleton(scene,h)


class Planner:
    """Synthetic policy: exact posterior, static-H weights, MAP-H or myopic."""
    def __init__(self,scene,mode):
        if mode not in ('mixture','frozen_prior','fixed_map','myopic'):
            raise ValueError('unknown policy')
        self.scene=scene
        self.mode=mode
        self.map_idx=max(range(len(scene.prior)),key=lambda i:scene.prior[i])
        self.map_scene=singleton(scene,self.map_idx) if mode=='fixed_map' else None
        self.calls=0

    @lru_cache(maxsize=20000)
    def terminal(self,obs):
        state=ref.State(obs)
        if self.mode=='fixed_map':return ref.terminal(self.map_scene,state)
        if self.mode!='frozen_prior':return ref.terminal(self.scene,state)
        m=sum(weight*ref.mean_y(frozen_h(self.scene,h),state) for h,weight in enumerate(self.scene.prior))
        roles={self.scene.sources[i].role for i,_ in obs}
        if {'A','B'}.issubset(roles) and abs(m)>ref.UNKNOWN+ref.TIE_EPS:
            return abs(m), 'EXIT(+1)' if m>0 else 'EXIT(-1)'
        return ref.UNKNOWN,'EXIT(UNKNOWN)'

    @lru_cache(maxsize=20000)
    def predictive(self,obs,i):
        state=ref.State(obs)
        if self.mode=='fixed_map':return ref.predictive_positive(self.map_scene,state,i)
        if self.mode!='frozen_prior':return ref.predictive_positive(self.scene,state,i)
        return sum(w*ref.predictive_positive(frozen_h(self.scene,h),state,i)
                   for h,w in enumerate(self.scene.prior))

    @lru_cache(maxsize=20000)
    def choose(self,obs):
        self.calls+=1
        if self.calls>ref.MAX_NODES:raise RuntimeError('controller planning node cap')
        st=ref.State(obs)
        best,action=self.terminal(obs)
        if len(obs)>=self.scene.max_reads:return best,action
        for i in range(len(self.scene.sources)):
            if not ref.feasible(self.scene,st,i):continue
            p=self.predictive(obs,i)
            q=-self.scene.sources[i].cost
            for sign,weight in ((1,p),(-1,1-p)):
                if weight<=0:continue
                child=st.append(self.scene,i,sign).observations
                if self.mode=='myopic':q+=weight*self.terminal(child)[0]
                else:q+=weight*self.choose(child)[0]
            if q>best+ref.TIE_EPS:best,action=q,f'READ({i})'
        return best,action


def exit_value_true(scene,obs,action):
    if action=='EXIT(UNKNOWN)':return ref.UNKNOWN
    if action in ('EXIT(+1)','EXIT(-1)'):
        observed={scene.sources[i].role for i,_ in obs}
        if not {'A','B'}.issubset(observed):raise AssertionError('invalid signed exit before both roles')
        return (1 if action=='EXIT(+1)' else -1)*ref.mean_y(scene,ref.State(obs))
    raise ValueError('invalid terminal action: '+action)


def evaluate_policy(scene,initial,planner,correct_exit=False):
    """True conditional expected payoff, cost and final H entropy of this fixed policy."""
    @lru_cache(maxsize=20000)
    def walk(obs):
        _,action=planner.choose(obs)
        if action.startswith('EXIT('):
            terminal_action=ref.terminal(scene,ref.State(obs))[1] if correct_exit else action
            return exit_value_true(scene,obs,terminal_action),0.,entropy(ref.hypothesis_posterior(scene,ref.State(obs)))
        if not action.startswith('READ(') or not action.endswith(')'):
            raise RuntimeError('unknown action')
        i=int(action[5:-1]);st=ref.State(obs)
        if not ref.feasible(scene,st,i):raise RuntimeError('infeasible policy read')
        p=ref.predictive_positive(scene,st,i)
        result=[-scene.sources[i].cost,1.,0.]
        for sign,prob in ((1,p),(-1,1-p)):
            if prob<=0:continue
            child=st.append(scene,i,sign).observations
            v,reads,ent=walk(child)
            result[0]+=prob*v;result[1]+=prob*reads;result[2]+=prob*ent
        return tuple(result)
    return walk(initial.observations)


def pair_outcomes(scene):
    """Prospective evaluation integrates all four possible initial A/B sign pairs."""
    base=ref.State()
    for a in (-1,1):
        p_a=ref.predictive_positive(scene,base,0)
        pa=p_a if a==1 else 1-p_a
        if pa<=0:continue
        state_a=base.append(scene,0,a)
        p_b=ref.predictive_positive(scene,state_a,1)
        for b in (-1,1):
            pb=p_b if b==1 else 1-p_b
            if pb>0:yield ref.State(((0,a),(1,b))),pa*pb


def one_scene(scene):
    """Exact post-pair policy values, conditional on true generative mixture."""
    controllers={name:Planner(scene,name) for name in ('mixture','frozen_prior','fixed_map','myopic')}
    aggregate=defaultdict(float)
    root_disagree=defaultdict(float)
    for state,prob in pair_outcomes(scene):
        mixture=controllers['mixture']
        base=ref.terminal(scene,state)[0]
        exact_v=ref.exact_plan(scene,state,max_nodes=ref.MAX_NODES).value
        values={}
        for name,p in controllers.items():
            v,nreads,final_h= evaluate_policy(scene,state,p)
            values[name]=v
            aggregate[name+'_gain']+=prob*(v-base)
            aggregate[name+'_reads']+=prob*nreads
            aggregate[name+'_final_h_entropy']+=prob*final_h
            if name!='mixture':
                cv,_,_=evaluate_policy(scene,state,p,correct_exit=True)
                aggregate[name+'_terminal_regret']+=prob*(cv-v)
                aggregate[name+'_acquisition_regret']+=prob*(exact_v-cv)
                if p.choose(state.observations)[1]!=mixture.choose(state.observations)[1]:
                    root_disagree[name]+=prob
        for h in range(len(scene.hypotheses)):
            sh=singleton(scene,h)
            # Correct true posterior mass P(H|initial observations), not just prior.
            w=ref.hypothesis_posterior(scene,state)[h]
            aggregate['known_h_gain']+=prob*w*(ref.exact_plan(sh,state).value-base)
        aggregate['exact_reference_value']+=prob*exact_v
        aggregate['exact_gain']+=prob*(exact_v-base)
        aggregate['start_h_entropy']+=prob*entropy(ref.hypothesis_posterior(scene,state))
        if abs(values['mixture']-exact_v)>TOL:
            raise AssertionError('mixture policy value differs from independent frozen exact DP')
        if any(values[name]>exact_v+TOL for name in ('frozen_prior','fixed_map','myopic')):
            raise AssertionError('misspecified policy exceeds true Bayes optimum')
        if sum(prob for _,prob in pair_outcomes(scene))<1-1e-10:
            raise AssertionError('initial pair observations not normalized')
    if aggregate['known_h_gain']+TOL<aggregate['exact_gain']:
        raise AssertionError('known-H oracle must dominate Bayes mixture')
    for name in ('frozen_prior','fixed_map','myopic'):
        aggregate[name+'_root_disagreement']=root_disagree[name]
        total=aggregate['exact_gain']-aggregate[name+'_gain']
        parts=aggregate[name+'_acquisition_regret']+aggregate[name+'_terminal_regret']
        if abs(total-parts)>TOL:raise AssertionError('regret decomposition failure')
    aggregate['value_known_h']=aggregate['known_h_gain']-aggregate['exact_gain']
    aggregate['hypothesis_information_gain_bits']=aggregate['start_h_entropy']-aggregate['mixture_final_h_entropy']
    return dict(aggregate)


def summarize(items):
    if not items:raise ValueError('empty evaluation')
    keys=items[0]
    return {k:sum(x[k] for x in items)/len(items) for k in keys}


def run(pilot=False):
    seeds=(98177111,) if pilot else SEEDS
    per_family=1 if pilot else SCENES_PER_FAMILY
    stats=[];family_stats=defaultdict(list);stream_stats=defaultdict(list)
    for seed in seeds:
        rng=random.Random(seed)
        for fam in FAMILIES:
            for _ in range(per_family):
                scene=make_scene(fam,rng)
                values=one_scene(scene)
                stats.append(values);family_stats[fam].append(values);stream_stats[seed].append(values)
            if not pilot:print('EVAL_CHECKPOINT seed='+str(seed)+' family='+fam,flush=True)
    result=summarize(stats)
    controls={fam:summarize(family_stats[fam]) for fam in CONTROL_FAMILIES}
    for fam,m in controls.items():
        for key in ('frozen_prior_gain','fixed_map_gain','known_h_gain'):
            if abs(m[key]-m['mixture_gain'])>TOL:
                raise AssertionError('expected dependency-free control parity: '+fam+' '+key)
    if len(stats)!=len(seeds)*len(FAMILIES)*per_family:raise AssertionError('incomplete bank')
    out={'scenes':len(stats),'target_scenes':len(stats)-len(controls)*len(seeds)*per_family,
         'control_scenes':len(controls)*len(seeds)*per_family,
         'seeds':list(seeds),'summary':result,
         'families':{f:summarize(v) for f,v in family_stats.items()},
         'streams':{str(s):summarize(v) for s,v in stream_stats.items()},
         'controls_pass':True,'new_parameters':0,'trained_ensembles':0,
         'independent_reference':'R20N0AG.exact_plan + nonprospective direct-world rollout fixture',
         'interpretive_only':{'mixture_gt_frozen':result['mixture_gain']>result['frozen_prior_gain'],
             'mixture_gt_map':result['mixture_gain']>result['fixed_map_gain'],
             'mixture_gt_myopic':result['mixture_gain']>result['myopic_gain']}}
    return out


def reserve(ticket):
    ticket=Path(ticket)
    if not ticket.parent.is_dir() or ticket.exists():
        raise RuntimeError('registry missing or prior prospective bank consumed')
    if ticket.is_symlink():raise RuntimeError('symlinked bank ticket')
    metadata={'phase':PHASE,'status':'CONSUMED_AT_EVAL_BEGIN','seeds':SEEDS,
        'per_family':SCENES_PER_FAMILY,'families':FAMILIES,'date':'2026-11-07',
        'protocol_sha256':hashlib.sha256((Path(__file__).resolve().parent/'protocol.json').read_bytes()).hexdigest()}
    fd=os.open(str(ticket),os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)
    try:
        with os.fdopen(fd,'w') as out:
            json.dump(metadata,out,sort_keys=True, separators=(',',':'))
            out.write('\n');out.flush();os.fsync(out.fileno())
    except BaseException:
        # EVAL_BEGIN consumes the bank; never unlink the reservation.
        raise
    print('EVAL_BEGIN bank_reserved='+str(ticket),flush=True)


def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('pilot','evaluate'))
    a.add_argument('--bank-ticket');args=a.parse_args()
    if args.mode=='evaluate':
        if not args.bank_ticket:raise SystemExit('--bank-ticket required')
        reserve(args.bank_ticket)
    else:
        if args.bank_ticket:raise SystemExit('pilot must not reserve bank')
    t=time.perf_counter();out=run(args.mode=='pilot')
    out['runtime_s']=round(time.perf_counter()-t,6)
    out['scientific_disposition']='C2B_LATENT_DEPENDENCY_VALUE_DIAGNOSTIC_ONLY' if args.mode=='evaluate' else 'PILOT_NONPROSPECTIVE'
    print('C2B_EVALUATION_SUMMARY '+json.dumps(out,sort_keys=True,separators=(',',':')),flush=True)
    print('SCIENTIFIC_DISPOSITION='+out['scientific_disposition'],flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('EVALUATION_EXIT_STATUS=0',flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
