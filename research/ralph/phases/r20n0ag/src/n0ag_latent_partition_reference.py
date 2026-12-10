"""R20N0AG: offline-only C2b finite latent-dependency hypothesis reference.

The public inference state contains candidate partition models and a fixed prior,
not a ground-truth partition index. Shared group flips are episode-fixed; the
hypothesis index, A/B signs and group flips are all hidden and integrated out.
No training, oracle, filesystem access, persistent memory or unbounded recursion.

Scientific scope: mechanics reference for finite *known candidate models*, not
learned discovery of unknown dependencies or native Elpis/RALPH integration.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import isfinite

MAX_SOURCES = 8
MAX_HYPOTHESES = 4
MAX_GROUPS = 2
MAX_READS = 4
MAX_NODES = 20000
UNKNOWN = .30
TIE_EPS = 1e-11


@dataclass(frozen=True)
class PublicSource:
    role: str
    intrinsic_accuracy: float
    cost: float

    def __post_init__(self):
        if self.role not in ('A','B','N'):
            raise ValueError('invalid role')
        if not isfinite(self.intrinsic_accuracy) or not .5 <= self.intrinsic_accuracy <= 1.:
            raise ValueError('invalid intrinsic accuracy')
        if not isfinite(self.cost) or self.cost < 0.:
            raise ValueError('invalid cost')


@dataclass(frozen=True)
class DependencyHypothesis:
    groups: tuple[int, ...]
    flip_probabilities: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.groups,tuple) or not isinstance(self.flip_probabilities,tuple):
            raise ValueError('hypothesis components must be tuples')
        if not 1 <= len(self.flip_probabilities) <= MAX_GROUPS:
            raise ValueError('invalid group count')
        if not self.groups or any(type(g) is not int or not 0 <= g < len(self.flip_probabilities) for g in self.groups):
            raise ValueError('invalid partition')
        if any(not isfinite(p) or not 0 <= p <= .5 for p in self.flip_probabilities):
            raise ValueError('invalid flip probability')
        if set(self.groups) != set(range(len(self.flip_probabilities))):
            raise ValueError('unused or missing group id')


@dataclass(frozen=True)
class PublicScene:
    sources: tuple[PublicSource, ...]
    hypotheses: tuple[DependencyHypothesis, ...]
    prior: tuple[float, ...]
    max_reads: int = 4

    def __post_init__(self):
        if not isinstance(self.sources,tuple) or not 1 <= len(self.sources) <= MAX_SOURCES:
            raise ValueError('invalid number of public sources')
        if not isinstance(self.hypotheses,tuple) or not 1 <= len(self.hypotheses) <= MAX_HYPOTHESES:
            raise ValueError('invalid number of hypotheses')
        if not isinstance(self.prior,tuple) or len(self.prior) != len(self.hypotheses):
            raise ValueError('invalid prior shape')
        if any(len(h.groups)!=len(self.sources) for h in self.hypotheses):
            raise ValueError('partition/source mismatch')
        if len(set(self.hypotheses))!=len(self.hypotheses):
            raise ValueError('duplicate hypothesis')
        if any(not isfinite(p) or p<=0 or p>1 for p in self.prior) or abs(sum(self.prior)-1)>1e-12:
            raise ValueError('prior must be positive and normalized')
        if type(self.max_reads) is not int or not 0 <= self.max_reads <= MAX_READS:
            raise ValueError('invalid read budget')


@dataclass(frozen=True)
class State:
    observations: tuple[tuple[int,int], ...] = ()

    def validate(self, scene:PublicScene):
        if not isinstance(self.observations,tuple) or len(self.observations)>scene.max_reads:
            raise ValueError('excessive or invalid observation history')
        idx=[]
        for pair in self.observations:
            if not isinstance(pair,tuple) or len(pair)!=2:
                raise ValueError('invalid observation record')
            i,sgn=pair
            if type(i) is not int or type(sgn) is not int or not 0<=i<len(scene.sources) or sgn not in (-1,1):
                raise ValueError('invalid observed index or sign')
            idx.append(i)
        if idx!=sorted(set(idx)):
            raise ValueError('observations must be unique and sorted')

    def append(self,scene:PublicScene,index:int,sign:int):
        self.validate(scene)
        if type(index) is not int or type(sign) is not int or not 0<=index<len(scene.sources) or sign not in (-1,1):
            raise ValueError('invalid read append')
        if len(self.observations)>=scene.max_reads or index in {i for i,_ in self.observations}:
            raise ValueError('read budget exceeded or duplicated')
        result=State(tuple(sorted((*self.observations,(index,sign)))))
        result.validate(scene)
        return result


def sensor_likelihood(source:PublicSource,sign:int,a:int,b:int,flip:int):
    if source.role=='N':
        return .5
    truth=a if source.role=='A' else b
    return source.intrinsic_accuracy if sign==truth*flip else 1-source.intrinsic_accuracy


@lru_cache(maxsize=2048)
def joint_posterior(scene:PublicScene,state:State):
    """Finite exact posterior over (hypothesis,A,B,shared group flips)."""
    state.validate(scene)
    records=[]
    mass=0.
    for hidx,(h,ph) in enumerate(zip(scene.hypotheses,scene.prior)):
        for a,b in product((-1,1),repeat=2):
            for flips in product((-1,1),repeat=len(h.flip_probabilities)):
                w=ph*.25
                for p,flip in zip(h.flip_probabilities,flips):
                    w*=p if flip==-1 else 1-p
                if w==0:continue
                for i,sgn in state.observations:
                    w*=sensor_likelihood(scene.sources[i],sgn,a,b,flips[h.groups[i]])
                if w>0:
                    records.append((hidx,a,b,flips,w))
                    mass+=w
    if mass<=0 or not isfinite(mass):
        raise ValueError('impossible observation history')
    out=tuple((h,a,b,flips,w/mass) for h,a,b,flips,w in records)
    if abs(sum(row[-1] for row in out)-1)>1e-11:
        raise ArithmeticError('posterior normalization')
    return out


def hypothesis_posterior(scene:PublicScene,state:State):
    mass=[0.]*len(scene.hypotheses)
    for h,_,_,_,w in joint_posterior(scene,state):
        mass[h]+=w
    return tuple(mass)


def mean_y(scene:PublicScene,state:State):
    return sum(a*b*w for _,a,b,_,w in joint_posterior(scene,state))


def terminal(scene:PublicScene,state:State):
    m=mean_y(scene,state)
    roles={scene.sources[i].role for i,_ in state.observations}
    if {'A','B'}.issubset(roles) and abs(m)>UNKNOWN+TIE_EPS:
        return abs(m),'EXIT(+1)' if m>0 else 'EXIT(-1)'
    return UNKNOWN,'EXIT(UNKNOWN)'


def predictive_positive(scene:PublicScene,state:State,index:int):
    state.validate(scene)
    if type(index) is not int or not 0<=index<len(scene.sources) or index in {i for i,_ in state.observations}:
        raise ValueError('expected unread source')
    total=0.
    for h,a,b,flips,w in joint_posterior(scene,state):
        src=scene.sources[index]
        total+=w*sensor_likelihood(src,1,a,b,flips[scene.hypotheses[h].groups[index]])
    if not 0 <= total <= 1+1e-12:
        raise ArithmeticError('invalid prediction')
    return max(0.,min(1.,total))


def feasible(scene:PublicScene,state:State,index:int):
    state.validate(scene)
    if type(index) is not int or not 0<=index<len(scene.sources) or len(state.observations)>=scene.max_reads:
        return False
    seen={i for i,_ in state.observations}
    if index in seen:return False
    selected=seen|{index}
    roles={scene.sources[i].role for i in selected}
    missing={'A','B'}-roles
    free={src.role for i,src in enumerate(scene.sources) if i not in selected}
    return missing.issubset(free) and len(missing)<=scene.max_reads-len(selected)


@dataclass(frozen=True)
class Decision:
    value:float
    action:str
    root_q:tuple[tuple[int,float],...]
    nodes:int


def exact_plan(scene:PublicScene,state:State=State(),max_nodes:int=MAX_NODES):
    """Offline Bayes-optimal limited-horizon DP, not a native controller."""
    state.validate(scene)
    if type(max_nodes) is not int or not 1<=max_nodes<=MAX_NODES:
        raise ValueError('invalid node cap')
    nodes=0
    @lru_cache(maxsize=MAX_NODES)
    def v(obs):
        nonlocal nodes
        nodes+=1
        if nodes>max_nodes:raise RuntimeError('DP node cap exceeded')
        st=State(obs)
        best=terminal(scene,st)[0]
        if len(obs)>=scene.max_reads:return best
        for i in range(len(scene.sources)):
            if not feasible(scene,st,i):continue
            p=predictive_positive(scene,st,i)
            q=-scene.sources[i].cost
            if p>0:q+=p*v(st.append(scene,i,1).observations)
            if p<1:q+=(1-p)*v(st.append(scene,i,-1).observations)
            if q>best+TIE_EPS:best=q
        return best
    best,action=terminal(scene,state)
    root=[]
    for i in range(len(scene.sources)):
        if not feasible(scene,state,i):continue
        p=predictive_positive(scene,state,i)
        q=-scene.sources[i].cost
        if p>0:q+=p*v(state.append(scene,i,1).observations)
        if p<1:q+=(1-p)*v(state.append(scene,i,-1).observations)
        root.append((i,q))
        if q>best+TIE_EPS:
            best,action=q,f'READ({i})'
    return Decision(best,action,tuple(root),nodes)
