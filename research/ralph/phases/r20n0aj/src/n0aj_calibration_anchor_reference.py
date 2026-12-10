"""R20N0AJ — bounded, public known-sign calibration probes for frozen C2b.

Mechanics-only C2c candidate.  A calibration probe's *truth* is publicly +1;
its reported sign follows the same episode-fixed flip as a designated group
under each candidate (public) hypothesis. The latent hypothesis and group
flips remain unknown. Reading a probe consumes the original read budget.

Uses the REAL R20N0AG PublicScene and posterior as the C2b predecessor seam.
No learned parameters, runtime oracle, filesystem state, or adaptive writes.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import isfinite, log2
import n0ag_latent_partition_reference as ref

MAX_CALIBRATORS=2
MAX_TOTAL_SOURCES=8
MAX_NODES=20000

@dataclass(frozen=True)
class CalibrationProbe:
    accuracy: float
    cost: float
    def __post_init__(self):
        if not isfinite(self.accuracy) or not .5 <= self.accuracy <= 1.:
            raise ValueError('invalid calibration accuracy')
        if not isfinite(self.cost) or self.cost < 0:
            raise ValueError('invalid calibration cost')

@dataclass(frozen=True)
class AnchoredScene:
    base: ref.PublicScene
    probes: tuple[CalibrationProbe,...]
    # For every public candidate H, the group index for each calibration probe.
    probe_groups: tuple[tuple[int,...],...]
    def __post_init__(self):
        if not isinstance(self.base,ref.PublicScene):
            raise TypeError('must consume real frozen C2b PublicScene')
        if not isinstance(self.probes,tuple) or not isinstance(self.probe_groups,tuple):
            raise ValueError('calibration structures must be immutable tuples')
        if len(self.probes)>MAX_CALIBRATORS or len(self.base.sources)+len(self.probes)>MAX_TOTAL_SOURCES:
            raise ValueError('calibration source capacity exceeded')
        if any(not isinstance(p,CalibrationProbe) for p in self.probes):
            raise ValueError('invalid calibration probe')
        if len(self.probe_groups)!=len(self.base.hypotheses):
            raise ValueError('hypothesis alignment mismatch')
        for groups,hyp in zip(self.probe_groups,self.base.hypotheses):
            if not isinstance(groups,tuple) or len(groups)!=len(self.probes):
                raise ValueError('calibration membership mismatch')
            if any(type(g) is not int or not 0<=g<len(hyp.flip_probabilities) for g in groups):
                raise ValueError('invalid calibration group reference')
    @property
    def n_base(self):return len(self.base.sources)
    @property
    def n_total(self):return self.n_base+len(self.probes)

@dataclass(frozen=True)
class AnchorState:
    observations: tuple[tuple[int,int],...]=()
    def validate(self,scene:AnchoredScene):
        if not isinstance(self.observations,tuple) or len(self.observations)>scene.base.max_reads:
            raise ValueError('invalid observation count')
        seen=[]
        for item in self.observations:
            if not isinstance(item,tuple) or len(item)!=2:
                raise ValueError('invalid observation entry')
            i,sgn=item
            if type(i) is not int or type(sgn) is not int or not 0<=i<scene.n_total or sgn not in (-1,1):
                raise ValueError('invalid observation')
            seen.append(i)
        if seen!=sorted(set(seen)):
            raise ValueError('noncanonical or duplicated observation')
    def append(self,scene:AnchoredScene,index:int,sign:int):
        self.validate(scene)
        if type(index) is not int or type(sign) is not int or not 0<=index<scene.n_total or sign not in (-1,1):
            raise ValueError('invalid read')
        if index in {i for i,_ in self.observations} or len(self.observations)>=scene.base.max_reads:
            raise ValueError('duplicate or exhausted read')
        s=AnchorState(tuple(sorted((*self.observations,(index,sign)))))
        s.validate(scene)
        return s


def anchor_likelihood(probe:CalibrationProbe,sign:int,flip:int):
    # Truth is PUBLIC +1, so report correlates directly with group flip.
    return probe.accuracy if sign==flip else 1.-probe.accuracy

@lru_cache(maxsize=4096)
def joint_posterior(scene:AnchoredScene,state:AnchorState):
    state.validate(scene)
    base_obs=tuple((i,sgn) for i,sgn in state.observations if i<scene.n_base)
    # Integration seam: frozen, genuine C2b posterior (not an emulated copy).
    rows=ref.joint_posterior(scene.base,ref.State(base_obs))
    anchors=[(i-scene.n_base,sgn) for i,sgn in state.observations if i>=scene.n_base]
    if not anchors:return rows
    weighted=[];mass=0.
    for h,a,b,flips,w in rows:
        for j,sgn in anchors:
            w*=anchor_likelihood(scene.probes[j],sgn,flips[scene.probe_groups[h][j]])
        if w>0:
            weighted.append((h,a,b,flips,w));mass+=w
    if mass<=0 or not isfinite(mass):raise ValueError('impossible calibration observations')
    out=tuple((h,a,b,flips,w/mass) for h,a,b,flips,w in weighted)
    if abs(sum(x[-1] for x in out)-1)>1e-11:
        raise ArithmeticError('posterior mass not normalized')
    return out


def hypothesis_posterior(scene,state=AnchorState()):
    weights=[0.]*len(scene.base.hypotheses)
    for h,_,_,_,w in joint_posterior(scene,state):weights[h]+=w
    return tuple(weights)


def entropy(probabilities):
    return -sum(p*log2(p) for p in probabilities if p>0)


def mean_y(scene,state):
    return sum(a*b*w for _,a,b,_,w in joint_posterior(scene,state))


def terminal(scene,state):
    state.validate(scene)
    m=mean_y(scene,state)
    roles={scene.base.sources[i].role for i,_ in state.observations if i<scene.n_base}
    if {'A','B'}.issubset(roles) and abs(m)>ref.UNKNOWN+ref.TIE_EPS:
        return abs(m),'EXIT(+1)' if m>0 else 'EXIT(-1)'
    return ref.UNKNOWN,'EXIT(UNKNOWN)'


def likelihood(scene,index,sign,h,a,b,flips):
    if index<scene.n_base:
        src=scene.base.sources[index]
        return ref.sensor_likelihood(src,sign,a,b,flips[scene.base.hypotheses[h].groups[index]])
    j=index-scene.n_base
    return anchor_likelihood(scene.probes[j],sign,flips[scene.probe_groups[h][j]])


def predictive_positive(scene,state,index):
    state.validate(scene)
    if type(index) is not int or not 0<=index<scene.n_total or index in {i for i,_ in state.observations}:
        raise ValueError('invalid unread index')
    total=sum(w*likelihood(scene,index,1,h,a,b,flips) for h,a,b,flips,w in joint_posterior(scene,state))
    if not -1e-12 <= total <= 1+1e-12:raise ArithmeticError('predictive probability invalid')
    return min(1.,max(0.,total))


def feasible(scene,state,index):
    state.validate(scene)
    if type(index) is not int or not 0<=index<scene.n_total:return False
    selected={i for i,_ in state.observations}
    if index in selected or len(selected)>=scene.base.max_reads:return False
    selected.add(index)
    roles={scene.base.sources[i].role for i in selected if i<scene.n_base}
    missing={'A','B'}-roles
    free_roles={src.role for j,src in enumerate(scene.base.sources) if j not in selected}
    return missing.issubset(free_roles) and len(missing)<=scene.base.max_reads-len(selected)


def exact_plan(scene,state=AnchorState(),max_nodes=MAX_NODES):
    state.validate(scene)
    if type(max_nodes) is not int or not 1<=max_nodes<=MAX_NODES:
        raise ValueError('invalid node cap')
    count=0
    @lru_cache(maxsize=MAX_NODES)
    def value(obs):
        nonlocal count
        count+=1
        if count>max_nodes:raise RuntimeError('DP node cap exceeded')
        st=AnchorState(obs)
        best=terminal(scene,st)[0]
        for i in range(scene.n_total):
            if not feasible(scene,st,i):continue
            p=predictive_positive(scene,st,i)
            cost=scene.base.sources[i].cost if i<scene.n_base else scene.probes[i-scene.n_base].cost
            q=-cost
            if p>0:q+=p*value(st.append(scene,i,1).observations)
            if p<1:q+=(1-p)*value(st.append(scene,i,-1).observations)
            if q>best+ref.TIE_EPS:best=q
        return best
    best,action=terminal(scene,state)
    root=[]
    for i in range(scene.n_total):
        if not feasible(scene,state,i):continue
        p=predictive_positive(scene,state,i)
        cost=scene.base.sources[i].cost if i<scene.n_base else scene.probes[i-scene.n_base].cost
        q=-cost
        if p>0:q+=p*value(state.append(scene,i,1).observations)
        if p<1:q+=(1-p)*value(state.append(scene,i,-1).observations)
        root.append((i,q))
        if q>best+ref.TIE_EPS:best,action=q,f'READ({i})'
    return ref.Decision(best,action,tuple(root),count)


def direct_law_for_signs(scene:AnchoredScene,indices:tuple[int,...],signs:tuple[int,...]):
    """Independent direct-world enumeration P(signs,H), no posterior helper.

    Deliberately reimplements the PUBLIC sensor likelihood from raw finite
    truths/flips so errors in the production posterior cannot self-validate.
    """
    if len(indices)!=len(signs) or len(set(indices))!=len(indices):raise ValueError('invalid signs')
    if any(type(i) is not int or not 0<=i<scene.n_total for i in indices):raise ValueError('invalid indices')
    if any(type(s) is not int or s not in (-1,1) for s in signs):raise ValueError('invalid signs')
    result=[]
    for hidx,hyp in enumerate(scene.base.hypotheses):
        total=0.
        for a,b in product((-1,1),repeat=2):
            for flips in product((-1,1),repeat=len(hyp.flip_probabilities)):
                prob=scene.base.prior[hidx]*.25
                for p,f in zip(hyp.flip_probabilities,flips):prob*=p if f==-1 else 1-p
                for idx,sgn in zip(indices,signs):
                    if idx<scene.n_base:
                        s=scene.base.sources[idx]
                        if s.role=='N':term=.5
                        else:
                            truth=a if s.role=='A' else b
                            term=s.intrinsic_accuracy if sgn==truth*flips[hyp.groups[idx]] else 1-s.intrinsic_accuracy
                    else:
                        j=idx-scene.n_base
                        probe=scene.probes[j]
                        term=probe.accuracy if sgn==flips[scene.probe_groups[hidx][j]] else 1-probe.accuracy
                    prob*=term
                total+=prob
        result.append(total)
    return tuple(result)


def direct_information_bits(scene,indices):
    """Exact I(H; observed signs for selected indices), no reading policy.

    Full-source result can exceed the budget and is NEVER an inference policy.
    """
    indices=tuple(indices)
    if len(indices)>MAX_TOTAL_SOURCES:raise ValueError('source capacity exceeded')
    if len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<scene.n_total for i in indices):
        raise ValueError('invalid information indices')
    h_start=entropy(scene.base.prior)
    residual=0.;mass=0.
    for signs in product((-1,1),repeat=len(indices)):
        by_h=direct_law_for_signs(scene,indices,signs)
        p=sum(by_h)
        if p<=0:continue
        residual+=p*entropy(tuple(x/p for x in by_h))
        mass+=p
    if abs(mass-1)>1e-10:raise ArithmeticError('direct observation law not normalized')
    gained=h_start-residual
    if gained < -1e-10 or gained>h_start+1e-10:raise ArithmeticError('invalid information gain')
    return max(0.,gained)



def verify_independent_posterior(scene,state,atol=1e-10):
    """Cross-check production posterior and all unread predictive probabilities.

    Direct branch enumerates latent worlds from raw observations, independent of
    the production posterior normalization path. Raises on false-green drift.
    """
    state.validate(scene)
    ids=tuple(i for i,_ in state.observations)
    signs=tuple(s for _,s in state.observations)
    masses=direct_law_for_signs(scene,ids,signs)
    mass=sum(masses)
    if mass<=0:raise ValueError('impossible history in independent reference')
    expected=tuple(v/mass for v in masses)
    actual=hypothesis_posterior(scene,state)
    if any(abs(a-b)>atol for a,b in zip(expected,actual)):
        raise AssertionError('hypothesis posterior mismatch versus independent latent worlds')
    for i in range(scene.n_total):
        if i in ids:continue
        plus=direct_law_for_signs(scene,ids+(i,),signs+(1,))
        p=sum(plus)/mass
        if abs(p-predictive_positive(scene,state,i))>atol:
            raise AssertionError('predictive mismatch versus independent latent worlds')
    return True


def fixture():
    """Fixed NONPROSPECTIVE mechanics scene, not a holdout/evaluation bank."""
    src=(ref.PublicSource('A',.94,.02),ref.PublicSource('B',.94,.02),
         ref.PublicSource('A',.88,.02),ref.PublicSource('B',.88,.02))
    hypotheses=(ref.DependencyHypothesis((0,0,1,1),(.28,.28)),
                ref.DependencyHypothesis((0,1,1,0),(.28,.28)))
    base=ref.PublicScene(src,hypotheses,(.5,.5),4)
    augmented=AnchoredScene(base,(CalibrationProbe(.98,.015),CalibrationProbe(.98,.015)),
                            ((0,0),(0,1)))
    return augmented


def mechanics_report():
    scene=fixture()
    baseline=AnchoredScene(scene.base,(),((),()))
    info0=direct_information_bits(scene,())
    cals=direct_information_bits(scene,(scene.n_base,scene.n_base+1))
    both=direct_information_bits(scene,tuple(range(scene.n_total)))
    without=direct_information_bits(baseline,tuple(range(scene.n_base)))
    root=exact_plan(scene)
    # Relative to the genuine frozen C2b unanchored exact planner.
    original=ref.exact_plan(scene.base)
    assert cals>0 and both>without and root.value+1e-10>=original.value
    return {
        'initial_h_entropy_bits':entropy(scene.base.prior),
        'no_observation_information_bits':info0,
        'calibration_only_information_bits':cals,
        'all_original_sources_information_bits':without,
        'all_original_plus_calibration_information_bits':both,
        'base_exact_root_value':original.value,
        'augmented_exact_root_value':root.value,
        'root_action':root.action,
        'max_exact_nodes':root.nodes,
        'no_new_parameters':True,
        'interpretation':'fixed nonprospective illustrative fixture; not a learned or prospective result'
    }

if __name__=='__main__':
    import json
    print('C2C_CALIBRATION_MECHANICS '+json.dumps(mechanics_report(),sort_keys=True),flush=True)
    print('SCIENTIFIC_DISPOSITION=C2C_CALIBRATION_ANCHOR_REFERENCE_MECHANICS_ONLY',flush=True)
