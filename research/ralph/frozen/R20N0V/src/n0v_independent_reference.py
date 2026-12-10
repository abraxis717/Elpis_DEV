"""R20N0V independent reference for the finite A×B public-pair contract.

Uses independent four-latent-state and four-observation-outcome enumeration.
Deliberately does not import the production pair planner, posterior, stopping
rule, admission rule, or any learned model. This is a SOURCE-LEVEL audit only.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json, random, math
from .voi_reference import PublicScene, PublicSource

EPS=1e-11
UNKNOWN=0.30

@dataclass(frozen=True)
class PairReference:
    a:int
    b:int
    expected_return:float


def pair_return(scene:PublicScene,a:int,b:int)->float:
    """Enumerate p(latent A,B, observed sign A,B) independently."""
    if scene.max_reads<2 or a==b:raise ValueError('infeasible two-read plan')
    sa,sb=scene.sources[a],scene.sources[b]
    if sa.role!='A' or sb.role!='B':raise ValueError('wrong role')
    masses={(x,y):[0.,0.] for x in (-1,1) for y in (-1,1)}
    for latent_a in (-1,1):
        for latent_b in (-1,1):
            truth_idx=0 if latent_a*latent_b==1 else 1
            for observed_a in (-1,1):
                for observed_b in (-1,1):
                    la=sa.reliability if observed_a==latent_a else 1-sa.reliability
                    lb=sb.reliability if observed_b==latent_b else 1-sb.reliability
                    masses[observed_a,observed_b][truth_idx]+=.25*la*lb
    payoff=0.
    for yes,no in masses.values():
        payoff+=max(yes-no,no-yes,UNKNOWN*(yes+no))
    return payoff-sa.cost-sb.cost


def best_pair(scene:PublicScene)->PairReference|None:
    if scene.max_reads<2:return None
    best=None
    for a in range(len(scene.sources)):
        if scene.sources[a].role!='A':continue
        for b in range(len(scene.sources)):
            if scene.sources[b].role!='B':continue
            value=pair_return(scene,a,b)
            if best is None or value>best.expected_return+EPS or (
                abs(value-best.expected_return)<=EPS and (a,b)<(best.a,best.b)):
                best=PairReference(a,b,value)
    return best if best is not None and best.expected_return>UNKNOWN+EPS else None


def guard(scene:PublicScene)->bool:
    return scene.max_reads>=2 and sum(src.role in ('A','B') for src in scene.sources)>=8 and best_pair(scene) is not None


def terminal(scene:PublicScene,a:int,b:int,obs_a:int,obs_b:int)->str:
    if obs_a not in (-1,1) or obs_b not in (-1,1):raise ValueError('invalid sign')
    src_a,src_b=scene.sources[a],scene.sources[b]
    positive=negative=0.
    for la in (-1,1):
        for lb in (-1,1):
            mass=.25*(src_a.reliability if obs_a==la else 1-src_a.reliability)*(
                src_b.reliability if obs_b==lb else 1-src_b.reliability)
            if la*lb==1:positive+=mass
            else:negative+=mass
    normal=positive+negative
    if normal<=0:raise ValueError('impossible observations')
    margin=(positive-negative)/normal
    if abs(margin)<=UNKNOWN+EPS:return 'EXIT(UNKNOWN)'
    return 'EXIT(+1)' if margin>0 else 'EXIT(-1)'


def scene_receipt(scene:PublicScene)->dict:
    return {'max_reads':scene.max_reads,
       'sources':[{'index':i,'role':s.role,'reliability':s.reliability,'cost':s.cost}
                  for i,s in enumerate(scene.sources)]}

def scene_digest(scene:PublicScene)->str:
    raw=json.dumps(scene_receipt(scene),sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest()


def _s(roles,vals,costs,max_reads=4):
    return PublicScene(tuple(PublicSource(r,p,c) for r,p,c in zip(roles,vals,costs)),max_reads)


def fixtures()->tuple[PublicScene,...]:
    """Deterministic independent MECHANICAL fixtures; never prospective seeds."""
    cases=[]
    # Carefully chosen boundary, tie, high-cost, parity and exclusion controls.
    cases.append(_s('AAAABBBB',[.95]*8,[.045]*8))
    cases.append(_s('AAAABBBB',[.95]*8,[.045]*8,1))
    cases.append(_s('AAAABBBB',[.95]*8,[.045]*8,0))
    cases.append(_s('AAAABBBB',[.56]*8,[.045]*8))
    cases.append(_s('AAAABBBB',[.95]*8,[.60]*8))
    cases.append(_s('AAAAAAA',[.95]*7,[.045]*7))
    cases.append(_s('AAAABBB',[.95]*7,[.045]*7))
    cases.append(_s('AAAABBBB',[.99,.88,.88,.88,.99,.88,.88,.88],[.40,.01,.16,.16,.01,.01,.16,.16]))
    cases.append(_s('AAAABBBB',[.99,.88,.88,.88,.99,.88,.88,.88],[.01,.01,.16,.16,.40,.01,.16,.16]))
    cases.append(_s('ABNNNNNN',[.95,.95]+[.5]*6,[.045]*8))
    cases.append(_s('AAABBBBBNNNNNNNN',[.95]*8+[.5]*8,[.045]*16))
    cases.append(_s('AAAAABBB',[.5,.88,.9,.95,.99,.5,.92,.97],[0,.045,.08,.12,.16,0,.045,.16]))
    cases.append(_s('AAAABBBB',[1.0,.95,.94,.93,1.0,.95,.94,.93],[.045]*8))
    rng=random.Random(19945117)
    for k in range(320):
        n=(4,6,7,8,9,10,12,16)[k%8]
        roles=['A','B']+[rng.choice('ABN') for _ in range(n-2)]
        rng.shuffle(roles)
        ps=[rng.choice((.5,.56,.65,.77,.88,.95,.99,1.0)) for _ in roles]
        costs=[rng.choice((0.,.015,.045,.16,.35)) for _ in roles]
        cases.append(_s(roles,ps,costs,4 if k%15 else 1))
    for k in range(64):
        n=(8,9,10,12,13,16)[k%6]
        rng2=random.Random(717173+k)
        roles=['A']*(n//2)+['B']*(n-n//2)
        rng2.shuffle(roles)
        cases.append(_s(roles,[rng2.uniform(.80,.99) for _ in roles],
                        [rng2.choice((.0,.015,.045,.16)) for _ in roles]))
    if len(cases)>512:raise AssertionError('unbounded fixtures')
    return tuple(cases)
