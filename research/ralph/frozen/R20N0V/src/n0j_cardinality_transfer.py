"""R20N0J: public-source-order/cardinality OOD transfer, no oracle in inference.

All scenes are generated from public A/B/N source contracts. Every family has
at least two informational A and B witnesses. The N role has no Y information.
The original N0I trained weights are imported unchanged, no new optimizer run.
"""
from __future__ import annotations
import math
import random
import statistics
from collections import Counter
from .matched_action_gain import LearnedPolicy, public_pair_policy
from .n0g_neutral_dominance import NoNeutralReads, neutral_stats
from .rollout_audit import sample_world
from .trace_bridge import EvidenceTrace, execute_ordered
from .voi_reference import PublicScene, PublicSource

FAMILIES_J=(
    'n6_neutral_front','n6_neutral_back',
    'n8_neutral_four','n8_neutral_four_lowcost','n8_neutral_four_highcost',
    'n12_neutral_eight','n16_neutral_twelve',
    'n6_neutral_microcost','n8_one_neutral',
    'n6_no_neutral_control',
)
TARGETS=tuple(f for f in FAMILIES_J if f!='n6_no_neutral_control')
MAX_N=16

def scene_for(seed:int,family:str)->PublicScene:
    if family not in FAMILIES_J:raise ValueError('unsupported OOD family')
    rng=random.Random(seed)
    desc={
      'n6_neutral_front':(2,2,2,.045),
      'n6_neutral_back':(2,2,2,.045),
      'n8_neutral_four':(2,2,4,.045),
      'n8_neutral_four_lowcost':(2,2,4,.015),
      'n8_neutral_four_highcost':(2,2,4,.16),
      'n12_neutral_eight':(2,2,8,.045),
      'n16_neutral_twelve':(2,2,12,.045),
      'n6_neutral_microcost':(2,2,2,.001),
      'n8_one_neutral':(3,4,1,.045),
      'n6_no_neutral_control':(3,3,0,.045),
    }
    na,nb,nn,ncost=desc[family]
    # Cardinality and costs are public; truth and signs are never accessed here.
    sources=[PublicSource('A',rng.uniform(.55,.99),.045) for _ in range(na)]
    sources += [PublicSource('B',rng.uniform(.55,.99),.045) for _ in range(nb)]
    sources += [PublicSource('N',.5,ncost) for _ in range(nn)]
    if family=='n6_neutral_front':
        sources.sort(key=lambda s:0 if s.role=='N' else (1 if s.role=='A' else 2))
    elif family=='n6_neutral_back':
        sources.sort(key=lambda s:0 if s.role=='A' else (1 if s.role=='B' else 2))
    else:rng.shuffle(sources)
    result=PublicScene(tuple(sources),max_reads=4)
    if len(result.sources)>MAX_N or sum(s.role=='A' for s in sources)<2 or sum(s.role=='B' for s in sources)<2:
        raise AssertionError('invalid source population')
    if nn!=sum(s.role=='N' for s in sources):raise AssertionError('N count drift')
    return result


def fresh_worlds(seed:int,*,count=96,families=FAMILIES_J):
    if not 2<=count<=128 or not families or len(families)!=len(set(families)):
        raise ValueError('invalid episode limit or duplicate families')
    for family in families:
        if family not in FAMILIES_J:raise ValueError('invalid family')
        idx=FAMILIES_J.index(family)
        for episode in range(count):
            scene=scene_for(seed*104729+episode*65537+idx*7717,family)
            world=sample_world(scene,random.Random(seed*12889+episode*1327+idx*3259))
            yield family,episode,scene,world


def paired_eval(models,seed:int,*,count=96,families=FAMILIES_J):
    if set(models)!=set(('donor','n_blind','n_rank_aux')):
        raise ValueError('unexpected trained arm set')
    raw={name:LearnedPolicy(net) for name,net in models.items()}
    policies={**raw,
              'rank_guard':NoNeutralReads(raw['n_rank_aux']),
              'blind_guard':NoNeutralReads(raw['n_blind'])}
    rows=[]
    for fam,episode,scene,world in fresh_worlds(seed,count=count,families=families):
        pair,_=public_pair_policy(scene,world)
        row={'family':fam,'seed':seed,'episode':episode,'pair':pair}
        for name,pol in policies.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),pol,selection_mode='joint_mask')
            row[name]=reward
            row.update({name+'_'+k:v for k,v in neutral_stats(scene,actions).items()})
        if fam=='n6_no_neutral_control':
            for base,guard in (('n_blind','blind_guard'),('n_rank_aux','rank_guard')):
                for attr in ('','_neutral_reads','_total_reads','_any_neutral'):
                    if row[base+attr]!=row[guard+attr]:
                        raise AssertionError('guard changed informative-only control')
        if any(row[arm+'_neutral_reads'] for arm in ('rank_guard','blind_guard')):
            raise AssertionError('guard admitted neutral read')
        if not all(math.isfinite(row[arm]) for arm in ('donor','n_blind','n_rank_aux','rank_guard','blind_guard','pair')):
            raise AssertionError('nonfinite return')
        rows.append(row)
    return rows


def aggregate(rows):
    if not rows:raise ValueError('no paired rows')
    output={}
    for fam in FAMILIES_J:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        s={'n':len(sub)}
        for arm in ('donor','n_blind','n_rank_aux','rank_guard','blind_guard','pair'):
            s[arm]=statistics.mean(r[arm] for r in sub)
            if arm!='pair':
                for key in ('_neutral_reads','_total_reads','_any_neutral'):
                    s[arm+key]=statistics.mean(r[arm+key] for r in sub)
        s['learned_gain_vs_blind']=s['n_rank_aux']-s['n_blind']
        s['guard_gain_vs_learned']=s['rank_guard']-s['n_rank_aux']
        s['guard_gap_vs_pair']=s['rank_guard']-s['pair']
        s['learned_gap_vs_pair']=s['n_rank_aux']-s['pair']
        s['guard_gain_vs_blind_guard']=s['rank_guard']-s['blind_guard']
        output[fam]=s
    return output


def gates(summary,per_seed,parity):
    target=[summary[f] for f in TARGETS]
    mean_guard_gain=statistics.mean(s['guard_gain_vs_learned'] for s in target)
    mean_learned_gain=statistics.mean(s['learned_gain_vs_blind'] for s in target)
    avg_pair_gap=statistics.mean(s['guard_gap_vs_pair'] for s in target)
    return {
        'historical_r20n0i_hashes_3of3':bool(parity),
        'guard_zero_neutral_reads_all_families':all(summary[f]['rank_guard_neutral_reads']==0 for f in FAMILIES_J),
        'no_neutral_control_exact_guard_parity':summary['n6_no_neutral_control']['rank_guard']==summary['n6_no_neutral_control']['n_rank_aux'],
        'mean_guard_gain_nonnegative_minus_0_005':mean_guard_gain>=-.005,
        'mean_learned_gain_vs_blind_ge_0_01':mean_learned_gain>=.01,
        'guard_pair_gap_ge_minus_0_04':avg_pair_gap>=-.04,
        'at_least_6of9_target_guard_nonregressions':sum(s['guard_gain_vs_learned']>=-1e-9 for s in target)>=6,
        'at_least_2of3_seeds_guard_nonnegative':sum(x>=-1e-9 for x in per_seed.values())>=2,
        'min_guard_return_ge_0_25':all(s['rank_guard']>=.25 for s in target),
    }
