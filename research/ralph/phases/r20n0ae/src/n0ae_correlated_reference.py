"""R20N0AE offline-only C2 correlated-evidence reference mechanics.

This is a NEW synthetic world, not an inference adapter or a claim that C1
learned heads transfer. The hidden group-error states are integrated out using
only public metadata and observed signs. No exact teacher is imported in any
production policy. No IO, RNG, weight mutation, or unbounded state.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import isfinite

MAX_SOURCES=16
MAX_GROUPS=4
MAX_READS=4
MAX_NODES=20000
UNKNOWN=0.30
TIE_EPS=1e-11

@dataclass(frozen=True)
class Source:
    role: str
    intrinsic_accuracy: float
    cost: float
    group: int
    def __post_init__(self):
        if self.role not in ('A','B','N'):
            raise ValueError('role must be A/B/N')
        if type(self.group) is not int or not 0<=self.group<MAX_GROUPS:
            raise ValueError('invalid group id')
        if not isfinite(self.intrinsic_accuracy) or not 0.5<=self.intrinsic_accuracy<=1:
            raise ValueError('invalid conditional accuracy')
        if not isfinite(self.cost) or self.cost<0:
            raise ValueError('invalid cost')

@dataclass(frozen=True)
class Scene:
    sources: tuple[Source,...]
    flip_probabilities: tuple[float,...]
    max_reads: int=4
    def __post_init__(self):
        if type(self.sources) is not tuple or not 1<=len(self.sources)<=MAX_SOURCES:
            raise ValueError('invalid source count')
        if type(self.flip_probabilities) is not tuple or not 1<=len(self.flip_probabilities)<=MAX_GROUPS:
            raise ValueError('invalid group count')
        if type(self.max_reads) is not int or not 0<=self.max_reads<=MAX_READS:
            raise ValueError('invalid read budget')
        if any(not isfinite(p) or not 0<=p<=0.5 for p in self.flip_probabilities):
            raise ValueError('group flip probability outside [0,0.5]')
        if any(s.group>=len(self.flip_probabilities) for s in self.sources):
            raise ValueError('source references missing group')

@dataclass(frozen=True)
class State:
    observations: tuple[tuple[int,int],...]=()
    def validate(self,scene:Scene):
        indices=[i for i,_ in self.observations]
        if indices!=sorted(set(indices)) or len(indices)>scene.max_reads:
            raise ValueError('duplicate, unsorted, or excessive reads')
        if any(type(i) is not int or type(o) is not int or i<0 or i>=len(scene.sources) or o not in (-1,1) for i,o in self.observations):
            raise ValueError('invalid observation')
    def append(self,scene:Scene,index:int,sign:int):
        if type(index) is not int or type(sign) is not int or index<0 or index>=len(scene.sources) or sign not in (-1,1):
            raise ValueError('invalid append')
        if index in {i for i,_ in self.observations}:
            raise ValueError('repeated source read')
        s=State(tuple(sorted((*self.observations,(index,sign)))))
        s.validate(scene)
        return s


def _sensor_likelihood(src:Source,sign:int,a:int,b:int,group_flip:int):
    if src.role=='N':return 0.5
    latent=a if src.role=='A' else b
    return src.intrinsic_accuracy if sign==latent*group_flip else 1.-src.intrinsic_accuracy


def world_posterior(scene:Scene,state:State):
    """Enumerate 4*2**G joint worlds, including zero-prior states; fail closed on impossible evidence."""
    state.validate(scene)
    if len(scene.flip_probabilities)>MAX_GROUPS:raise ValueError('unbounded groups')
    records=[]
    total=0.
    for a,b in product((-1,1),repeat=2):
        for flips in product((-1,1),repeat=len(scene.flip_probabilities)):
            prior=0.25
            for p,flip in zip(scene.flip_probabilities,flips):
                prior*=p if flip==-1 else 1.-p
            if prior==0:continue
            weight=prior
            for index,sign in state.observations:
                src=scene.sources[index]
                weight*=_sensor_likelihood(src,sign,a,b,flips[src.group])
            if weight>0:
                records.append((a,b,flips,weight))
                total+=weight
    if total<=0 or not isfinite(total):
        raise ValueError('zero-probability observation history')
    posterior=tuple((a,b,flips,w/total) for a,b,flips,w in records)
    if abs(sum(row[3] for row in posterior)-1.)>1e-11:
        raise ArithmeticError('posterior not normalized')
    return posterior


def factorized_y_posterior(scene:Scene,state:State):
    """Independent likelihood calculation, analytically integrating each group's error bit."""
    state.validate(scene)
    terms=[]
    for a,b in product((-1,1),repeat=2):
        evidence=0.25
        for group,p in enumerate(scene.flip_probabilities):
            normal=1.
            flipped=1.
            for idx,sign in state.observations:
                src=scene.sources[idx]
                if src.group==group:
                    normal*=_sensor_likelihood(src,sign,a,b,1)
                    flipped*=_sensor_likelihood(src,sign,a,b,-1)
            evidence*=((1-p)*normal+p*flipped)
        terms.append((a*b,evidence))
    z=sum(v for _,v in terms)
    if z<=0:raise ValueError('zero-probability observation history')
    return sum(y*v for y,v in terms)/z


def mean_y(scene:Scene,state:State):
    return sum(a*b*w for a,b,_,w in world_posterior(scene,state))


def terminal(scene:Scene,state:State):
    m=mean_y(scene,state)
    roles={scene.sources[i].role for i,_ in state.observations}
    if {'A','B'}.issubset(roles) and abs(m)>UNKNOWN+TIE_EPS:
        return abs(m),'EXIT(+1)' if m>0 else 'EXIT(-1)'
    return UNKNOWN,'EXIT(UNKNOWN)'


def predictive_positive(scene:Scene,state:State,index:int):
    state.validate(scene)
    if type(index) is not int or index<0 or index>=len(scene.sources) or index in {i for i,_ in state.observations}:
        raise ValueError('candidate must be unread source')
    s=scene.sources[index]
    out=sum(w*_sensor_likelihood(s,1,a,b,flips[s.group]) for a,b,flips,w in world_posterior(scene,state))
    if out<0 or out>1:
        raise ArithmeticError('invalid predictive probability')
    return out


def feasible(scene:Scene,state:State,index:int):
    state.validate(scene)
    if type(index) is not int or index<0 or index>=len(scene.sources) or index in {i for i,_ in state.observations} or len(state.observations)>=scene.max_reads:
        return False
    considered={i for i,_ in state.observations}|{index}
    seen={scene.sources[i].role for i in considered}
    missing={'A','B'}-seen
    remaining=scene.max_reads-len(considered)
    available={s.role for i,s in enumerate(scene.sources) if i not in considered}
    return missing.issubset(available) and len(missing)<=remaining


@dataclass(frozen=True)
class Decision:
    value: float
    action: str
    root_q: tuple[tuple[int,float],...]
    nodes: int


def exact_plan(scene:Scene,state:State=State(),max_nodes:int=MAX_NODES):
    """Offline bounded exact DP. No model, teacher import, or hidden observations."""
    state.validate(scene)
    if type(max_nodes) is not int or not 1<=max_nodes<=MAX_NODES:
        raise ValueError('invalid node budget')
    nodes=0
    @lru_cache(maxsize=MAX_NODES)
    def value(obs):
        nonlocal nodes
        nodes+=1
        if nodes>max_nodes:raise RuntimeError('node budget exhausted')
        st=State(obs)
        best=terminal(scene,st)[0]
        if len(obs)>=scene.max_reads:return best
        for i in range(len(scene.sources)):
            if not feasible(scene,st,i):continue
            p=predictive_positive(scene,st,i)
            q=-scene.sources[i].cost
            if p>0:q+=p*value(st.append(scene,i,1).observations)
            if p<1:q+=(1-p)*value(st.append(scene,i,-1).observations)
            if q>best+TIE_EPS:best=q
        return best
    val,action=terminal(scene,state)
    choices=[]
    for i in range(len(scene.sources)):
        if not feasible(scene,state,i):continue
        p=predictive_positive(scene,state,i)
        q=-scene.sources[i].cost
        if p>0:q+=p*value(state.append(scene,i,1).observations)
        if p<1:q+=(1-p)*value(state.append(scene,i,-1).observations)
        choices.append((i,q))
        if q>val+TIE_EPS:
            val=q;action=f'READ({i})'
    return Decision(val,action,tuple(choices),nodes)


def marginal_accuracy(scene:Scene,index:int):
    """Accuracy seen by a misspecified independent-source C1 model."""
    src=scene.sources[index]
    if src.role=='N':return 0.5
    p=scene.flip_probabilities[src.group]
    r=src.intrinsic_accuracy
    return (1-p)*r+p*(1-r)
