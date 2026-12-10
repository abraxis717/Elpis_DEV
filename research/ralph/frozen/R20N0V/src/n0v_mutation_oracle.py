"""R20N0V fail-closed source-clone semantic mutation oracle.

The immutable production-source bytes are compiled as isolated in-memory
modules. Identical compile filename, package/import environment, public test
fixtures and invocation are used for each baseline and its mutant. All baseline
cases MUST pass before ANY mutant is evaluated. Exceptions do not count as
semantic kills. Zero data or code is written during inference.

Like AO-MUT-001, KILLED means test sensitivity, not runtime refinement.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, sys, types, math
from .n0v_independent_reference import fixtures, best_pair, guard, terminal, scene_digest, scene_receipt, EPS
from .rollout_audit import Scores, choose
from .trace_bridge import EvidenceTrace
from .voi_reference import expected_terminal

SRC_ROOT=Path(__file__).resolve().parents[1]
SOURCES={
 'pair':'src/n0m_two_read_option.py',
 'admission':'src/n0o_selective_admission.py',
 'execution':'src/n0u_policy_reduction_audit.py',
}

@dataclass(frozen=True)
class Mutation:
    name:str
    module:str
    old:str
    new:str
    contract:str

# Exact one-occurrence edits to the actual frozen parent code, never to the
# independent reference. An incorrect replacement count is HARNESS_FAILURE.
MUTANTS=(
 Mutation('budget-one-read-leak','pair','if scene.max_reads<2:return None','if scene.max_reads<0:return None','read_horizon'),
 Mutation('drop-A-identity','pair',"if scene.sources[a].role=='A'","if scene.sources[a].role=='N'",'role_identity'),
 Mutation('drop-B-identity','pair',"if scene.sources[b].role=='B'","if scene.sources[b].role=='A'",'role_identity'),
 Mutation('A-reliability-bias','pair','(2*scene.sources[a].reliability-1)','(2*scene.sources[a].reliability-0)','source_reliability'),
 Mutation('B-reliability-bias','pair','(2*scene.sources[b].reliability-1)','(2*scene.sources[b].reliability-0)','source_reliability'),
 Mutation('A-cost-sign-reversal','pair','-scene.sources[a].cost-scene.sources[b].cost','+scene.sources[a].cost-scene.sources[b].cost','pair_cost'),
 Mutation('B-cost-omission','pair','-scene.sources[a].cost-scene.sources[b].cost','-scene.sources[a].cost','pair_cost'),
 Mutation('argmin-instead-of-argmax','pair','val,a,b=max(candidates,key=lambda x:(x[0],-x[1],-x[2]))','val,a,b=min(candidates,key=lambda x:(x[0],-x[1],-x[2]))','ranking'),
 Mutation('reverse-deterministic-tie','pair','x[0],-x[1],-x[2]','x[0],x[1],x[2]','tie_break'),
 Mutation('seven-source-admission','admission','if n<COUNT_THRESHOLD:return False','if n<COUNT_THRESHOLD-1:return False','count_guard'),
 Mutation('count-neutral-as-informative','admission',"n=sum(s.role in ('A','B') for s in scene.sources) if mode=='info' else len(scene.sources)","n=len(scene.sources)",'count_guard'),
 Mutation('admit-unprofitable-pairs','admission','pair[2]>.30+1e-11','pair[2]>-.30+1e-11','viability_guard'),
 Mutation('wrong-total-count-support','execution',"if not eligible(scene,'info'):\n            return self.base.score(scene,trace)","if not eligible(scene,'total'):\n            return self.base.score(scene,trace)",'ineligible_noop'),
 Mutation('swap-first-and-second-address','execution','a,b,_=plan\n        state=trace.bayesian_state(scene)','b,a,_=plan\n        state=trace.bayesian_state(scene)','first_address'),
 Mutation('skip-complementary-read','execution',"return Scores(((b,1.),),.30,'EXIT(UNKNOWN)')","return Scores((),.30,'EXIT(UNKNOWN)')",'complement'),
 Mutation('force-unknown-terminal','execution','val,action=expected_terminal(scene,state)',"val,action=(.30,'EXIT(UNKNOWN)')",'terminal'),
)

class AbstainOnly:
    def score(self,scene,trace):
        return Scores((),.30,'EXIT(UNKNOWN)')


def load_virtual_module(kind:str,source_text:str):
    """Exactly the same compilation path and invocation for baseline/mutant."""
    if kind not in SOURCES:raise ValueError('unknown source kind')
    name='src._n0v_virtual_source'
    mod=types.ModuleType(name)
    mod.__file__=str(SRC_ROOT/SOURCES[kind]);mod.__package__='src'
    old=sys.modules.get(name)
    sys.modules[name]=mod
    try:
        exec(compile(source_text,mod.__file__,'exec'),mod.__dict__)
    finally:
        if old is None:sys.modules.pop(name,None)
        else:sys.modules[name]=old
    return mod


def match_pair(planner,scene):
    expected=best_pair(scene)
    actual=planner(scene)
    if expected is None:
        return (actual is None or actual[2]<=.30+EPS,
                {'expected':'ABSTAIN','actual':repr(actual),'requirement':'no viable pair'})
    good=(actual is not None and actual[0:2]==(expected.a,expected.b) and
          math.isfinite(actual[2]) and abs(actual[2]-expected.expected_return)<1e-9)
    return good,{'expected':[expected.a,expected.b,round(expected.expected_return,12)],
                 'actual':repr(actual),'requirement':'independently maximal public expected return'}


def match_admission(fn,scene):
    correct=guard(scene)
    actual=fn(scene,'info')
    if not isinstance(actual,bool):return False,{'expected':correct,'actual':repr(actual),'mode':'info'}
    if actual!=correct:return False,{'expected':correct,'actual':actual,'mode':'info'}
    # Test total mode independently with a separate public-cardinality count.
    plan=best_pair(scene)
    expected_total=scene.max_reads>=2 and len(scene.sources)>=8 and plan is not None
    other=fn(scene,'total')
    return other==expected_total,{'expected':expected_total,'actual':other,'mode':'total'}


def match_execution(cls,scene):
    policy=cls(AbstainOnly())
    empty=EvidenceTrace()
    def act(trace):
        s=policy.score(scene,trace)
        return choose(scene,trace.bayesian_state(scene),s,mode='joint_mask')
    plan=best_pair(scene)
    allowed=guard(scene)
    root=act(empty)
    expect=f'READ({plan.a})' if allowed else 'EXIT(UNKNOWN)'
    if root!=expect:return False,{'path':'root','expected':expect,'actual':root}
    if not allowed:return True,{'path':'nonadmitted','actual':root}
    for sign_a in (-1,1):
        one=empty.append(scene,plan.a,sign_a)
        actual=act(one)
        desired=f'READ({plan.b})'
        if actual!=desired:
            return False,{'path':'after-A','observed':[[plan.a,sign_a]],'expected':desired,'actual':actual}
        for sign_b in (-1,1):
            both=one.append(scene,plan.b,sign_b)
            actual=act(both)
            desired=terminal(scene,plan.a,plan.b,sign_a,sign_b)
            if actual!=desired:
                return False,{'path':'terminal','observed':[[plan.a,sign_a],[plan.b,sign_b]],'expected':desired,'actual':actual}
    return True,{'path':'all_4_observation_branches','pair':[plan.a,plan.b]}


def check_module(kind,source_text,scenes):
    m=load_virtual_module(kind,source_text)
    fn=(m.public_pair_indices if kind=='pair' else m.eligible if kind=='admission' else m.IndependentGatedPublicPair)
    for index,sc in enumerate(scenes):
        if kind=='pair':good,detail=match_pair(fn,sc)
        elif kind=='admission':good,detail=match_admission(fn,sc)
        else:good,detail=match_execution(fn,sc)
        if not good:
            return {'index':index,'scene_sha256':scene_digest(sc),
                    'scene':scene_receipt(sc),'detail':detail}
    return None


def witness_valid(kind,witness,scenes):
    """Fail closed on absent relation identity and public-source provenance."""
    if not isinstance(witness,dict) or type(witness.get('index')) is not int:return False
    i=witness['index']
    if not 0<=i<len(scenes):return False
    if witness.get('scene_sha256')!=scene_digest(scenes[i]):return False
    if witness.get('scene')!=scene_receipt(scenes[i]):return False
    detail=witness.get('detail')
    if not isinstance(detail,dict):return False
    if kind=='pair':
        return detail.get('requirement') in ('no viable pair','independently maximal public expected return') and 'expected' in detail and 'actual' in detail
    if kind=='admission':
        return detail.get('mode') in ('info','total') and 'expected' in detail and 'actual' in detail
    if kind=='execution':
        return detail.get('path') in ('root','after-A','terminal') and 'expected' in detail and 'actual' in detail
    return False


def run_campaign(*,source_loader=None,invoker=None):
    """Return a bounded witness ledger; no mutant qualifies if any baseline red."""
    if source_loader is None:source_loader=lambda k:(SRC_ROOT/SOURCES[k]).read_text(encoding='utf-8')
    if invoker is None:invoker=check_module
    cases=fixtures()
    ledger={'schema':'r20n0v_semantic_mutation_v1','status':'INCOMPLETE',
            'scope':'synthetic source-level semantic sensitivity, not native runtime refinement',
            'fixture_count':len(cases),'fixture_sha256':hashlib.sha256(''.join(scene_digest(x) for x in cases).encode()).hexdigest(),
            'mutants_expected':len(MUTANTS),'cases':[]}
    originals={}
    try:
        for k in SOURCES:
            data=source_loader(k)
            if not isinstance(data,str):raise ValueError('nontext source')
            originals[k]=data
        # Positive control: *every* mutation target compiles and passes the
        # independent semantic reference BEFORE the first mutant is run.
        for case in MUTANTS:
            old=originals[case.module]
            if old.count(case.old)!=1:
                raise ValueError(case.name+': mutation anchor not exactly once')
            if case.new==case.old:raise ValueError('inert mutation')
            result=invoker(case.module,old,cases)
            receipt={'id':case.name,'contract':case.contract,'source':SOURCES[case.module],
                     'baseline_sha256':hashlib.sha256(old.encode()).hexdigest(),
                     'mutant_sha256':hashlib.sha256(old.replace(case.old,case.new,1).encode()).hexdigest(),
                     'baseline_path':SOURCES[case.module],
                     'mutant_path':SOURCES[case.module],
                     'baseline':'PASS' if result is None else 'RED',
                     'status':'BASELINE_PASS' if result is None else 'HARNESS_FAILURE'}
            ledger['cases'].append(receipt)
            if result is not None:raise RuntimeError(case.name+': baseline failed independent semantic contract')
        ledger['baseline_controls']='PASS_ALL_'+str(len(MUTANTS))
        for case,receipt in zip(MUTANTS,ledger['cases']):
            original=originals[case.module]
            mutant=original.replace(case.old,case.new,1)
            try:
                result=invoker(case.module,mutant,cases)
            except Exception as exc:
                receipt['status']='INCONCLUSIVE'
                receipt['error']=type(exc).__name__+': '+str(exc)[:300]
            else:
                if result is None:receipt['status']='SURVIVED'
                elif witness_valid(case.module,result,cases):
                    receipt['status']='KILLED'
                    receipt['witness']=result
                else:
                    receipt['status']='INCONCLUSIVE'
                    receipt['error']='missing or invalid semantic relation/provenance witness'
        ledger['killed']=sum(x['status']=='KILLED' for x in ledger['cases'])
        ledger['survived']=sum(x['status']=='SURVIVED' for x in ledger['cases'])
        ledger['inconclusive']=sum(x['status']=='INCONCLUSIVE' for x in ledger['cases'])
        ledger['status']='PASS' if ledger['killed']==len(MUTANTS) else 'NONQUAL'
    except Exception as exc:
        ledger['status']='HARNESS_FAILURE'
        ledger['error']=type(exc).__name__+': '+str(exc)[:400]
    return ledger


def verify_meta_controls():
    """Intentionally broken harness controls must never be counted as kills."""
    cases=fixtures()
    clean={k:(SRC_ROOT/SOURCES[k]).read_text() for k in SOURCES}
    bad=run_campaign(source_loader=lambda k: clean[k], invoker=lambda k,source,scenes:{'failure':'always red'})
    if bad['status']!='HARNESS_FAILURE' or any(r.get('status')=='KILLED' for r in bad['cases']):
        raise AssertionError('red baseline false-green')
    green=run_campaign(source_loader=lambda k:clean[k],invoker=lambda k,source,scenes:None)
    if green['status']!='NONQUAL' or green['survived']!=len(MUTANTS) or green['killed']!=0:
        raise AssertionError('always-green detector false-green')
    broken=run_campaign(source_loader=lambda k:clean[k].replace(MUTANTS[0].old,'NOT_AN_ANCHOR') if k==MUTANTS[0].module else clean[k])
    if broken['status']!='HARNESS_FAILURE':raise AssertionError('missing-target failure not caught')
    fake=run_campaign(source_loader=lambda k:clean[k],invoker=lambda k,source,scenes: {'failure':'unrelated output'} if source not in clean.values() else None)
    if fake['status']!='NONQUAL' or fake['killed']!=0 or fake['inconclusive']!=len(MUTANTS):
        raise AssertionError('unprovenance witness false-green')
    return {'red_baseline_rejected':True,'always_green_rejected':True,'missing_target_rejected':True,'unprovenanced_witness_rejected':True}
