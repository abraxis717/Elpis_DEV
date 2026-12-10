"""R20N0K: non-dominance public A/B address-choice probes.

Each arm uses the same qualified N-only filter and frozen learned policy.
When the underlying policy would READ, we exchange the original winning Q
score with a public proposed A/B candidate; maximum Q and EXIT stay fixed.
Heuristics are *not* optimal or Blackwell-dominance guarantees.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,random,statistics
from .rollout_audit import Scores, choose
from .voi_reference import PublicScene, PublicSource, feasible_after
from .trace_bridge import EvidenceTrace, execute_ordered
from .rollout_audit import sample_world
from .matched_action_gain import LearnedPolicy, public_pair_policy
from .n0g_neutral_dominance import NoNeutralReads, neutral_stats
from .n0j_cardinality_transfer import FAMILIES_J, scene_for as j_scene_for

MODES=('root_maxp','all_maxp','role_completion')
NEW_FAMILIES=('n6_informative','n8_informative','n12_informative','n16_informative')
FAMILIES_K=(*FAMILIES_J,*NEW_FAMILIES)
TARGETS=tuple(x for x in FAMILIES_K if x not in ('n6_no_neutral_control',))


def scene_for(seed:int,family:str)->PublicScene:
    if family in FAMILIES_J:return j_scene_for(seed,family)
    if family not in NEW_FAMILIES:raise ValueError('unsupported family')
    rng=random.Random(seed)
    n=int(family.split('_')[0][1:])
    na=n//2; nb=n-na
    sources=[PublicSource('A',rng.uniform(.55,.99),.045) for _ in range(na)]
    sources += [PublicSource('B',rng.uniform(.55,.99),.045) for _ in range(nb)]
    rng.shuffle(sources)
    return PublicScene(tuple(sources),max_reads=4)


def propose_index(scene:PublicScene,trace:EvidenceTrace,feasible:tuple[int,...],mode:str)->int|None:
    """Only public role/reliability/cost; no unobserved signs or exact VOI."""
    if mode not in MODES:raise ValueError('unrecognized intervention')
    state=trace.bayesian_state(scene)
    if mode=='root_maxp' and state.observations:return None
    ab=[i for i in feasible if scene.sources[i].role in ('A','B')]
    if not ab:return None
    if mode=='role_completion':
        observed={scene.sources[i].role for i,_ in state.observations}
        if observed=={'A','B'}:return None
        if observed=={'A'}:ab=[i for i in ab if scene.sources[i].role=='B']
        elif observed=={'B'}:ab=[i for i in ab if scene.sources[i].role=='A']
        if not ab:return None
    return max(ab,key=lambda i:(scene.sources[i].reliability,
                                -scene.sources[i].cost,-i))


@dataclass(frozen=True)
class RerankInformative:
    base:object
    mode:str
    def __post_init__(self):
        if self.mode not in MODES:raise ValueError('invalid mode')
    def score(self,scene:PublicScene,trace:EvidenceTrace)->Scores:
        trace.validate(scene)
        st=trace.bayesian_state(scene)
        orig=self.base.score(scene,trace)
        orig.validate(scene,st)
        chosen=choose(scene,st,orig,mode='joint_mask')
        if not chosen.startswith('READ('):return orig
        winner=int(chosen[5:-1])
        feasible=tuple(i for i,_ in orig.read_values if feasible_after(scene,st,i))
        target=propose_index(scene,trace,feasible,self.mode)
        if target is None or target==winner:return orig
        scores=dict(orig.read_values)
        if target not in scores or winner not in scores:raise AssertionError('target not in public score set')
        scores[winner],scores[target]=scores[target],scores[winner]
        remapped=Scores(tuple((i,scores[i]) for i,_ in orig.read_values),orig.exit_value,orig.exit_action)
        remapped.validate(scene,st)
        new_action=choose(scene,st,remapped,mode='joint_mask')
        if not new_action.startswith('READ('):
            raise AssertionError('address-only intervention changed READ into EXIT')
        if abs(max(v for _,v in remapped.read_values)-max(v for _,v in orig.read_values))>1e-8:
            raise AssertionError('address-only intervention changed maximum read score')
        return remapped


def fresh_worlds(seed:int,*,count=96,families=FAMILIES_K):
    if not 2<=count<=128 or not families or len(set(families))!=len(families):
        raise ValueError('episode/family limit')
    for fam in families:
        if fam not in FAMILIES_K:raise ValueError('unknown family')
        fi=FAMILIES_K.index(fam)
        for episode in range(count):
            scene=scene_for(seed*17041+episode*10247+fi*7027,fam)
            world=sample_world(scene,random.Random(seed*2503+episode*1801+fi*5197))
            yield fam,episode,scene,world


def paired_eval(model,seed:int,*,count=96,families=FAMILIES_K):
    base=NoNeutralReads(LearnedPolicy(model))
    pol={'learned_guard':base}
    for mode in MODES:pol[mode]=RerankInformative(base,mode)
    rows=[]
    for family,episode,scene,world in fresh_worlds(seed,count=count,families=families):
        pair,_=public_pair_policy(scene,world)
        row={'seed':seed,'family':family,'episode':episode,'pair':pair}
        for arm,p in pol.items():
            value,actions=execute_ordered(scene,world,EvidenceTrace(),p,selection_mode='joint_mask')
            row[arm]=value
            row[arm+'_reads']=neutral_stats(scene,actions)['total_reads']
            row[arm+'_neutral_reads']=neutral_stats(scene,actions)['neutral_reads']
            row[arm+'_root']=actions[0]
            if row[arm+'_neutral_reads']!=0:raise AssertionError('admission invariant violated')
            if not math.isfinite(value):raise AssertionError('nonfinite realized reward')
        root=row['learned_guard_root']
        row['root_read']=int(root.startswith('READ('))
        row['root_changed']=int(any(row[m+'_root']!=root for m in MODES))
        rows.append(row)
    return rows


def aggregate(rows):
    if not rows:raise ValueError('empty evaluation')
    result={}
    for fam in FAMILIES_K:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        s={'n':len(sub)}
        for arm in ('learned_guard',*MODES,'pair'):
            s[arm]=statistics.mean(r[arm] for r in sub)
            if arm!='pair':
                s[arm+'_reads']=statistics.mean(r[arm+'_reads'] for r in sub)
                s[arm+'_neutral_reads']=statistics.mean(r[arm+'_neutral_reads'] for r in sub)
        for mode in MODES:
            s['delta_'+mode]=s[mode]-s['learned_guard']
            s['pair_gap_'+mode]=s[mode]-s['pair']
            s['root_different_'+mode]=statistics.mean(r[mode+'_root']!=r['learned_guard_root'] for r in sub)
        s['root_read_rate']=statistics.mean(r['root_read'] for r in sub)
        result[fam]=s
    return result


def gates(agg,seeds,parity:bool):
    target=[agg[f] for f in TARGETS]
    def avg(k):return statistics.mean(x[k] for x in target)
    return {'historical_n0i_model_hashes_3of3':bool(parity),
        'neutral_invariant_all_arms':all(agg[f][arm+'_neutral_reads']==0
            for f in FAMILIES_K for arm in ('learned_guard',*MODES)),
        'role_completion_acts_in_target_bank':avg('root_different_role_completion')>.01,
        'role_completion_mean_gain_ge_0_012':avg('delta_role_completion')>=.012,
        'role_completion_gain_positive_2of3':sum(x['role_completion']>0 for x in seeds.values())>=2,
        'role_completion_family_wins_ge_8of13':sum(s['delta_role_completion']>0 for s in target)>=8,
        'role_completion_worst_family_regression_ge_minus_0_02':min(s['delta_role_completion'] for s in target)>=-.02,
        'role_completion_mean_pair_gap_ge_minus_0_025':avg('pair_gap_role_completion')>=-.025,
        'n16_neutral_return_nonregression':agg['n16_neutral_twelve']['delta_role_completion']>=-.005,
        'n16_informative_return_nonregression':agg['n16_informative']['delta_role_completion']>=-.005}
