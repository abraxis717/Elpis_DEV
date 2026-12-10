"""R20N0T: bounded, offline-only expected return of frozen option-execution variants.

The two causes under test are (1) *initial informative address* when a previously
qualified two-read option is invoked and (2) *terminal commitment* immediately
after an A/B pair has been observed. Neither intervention is an optimal policy,
a theorem, nor an inference-time exact-value oracle. All alternatives use public
metadata, observed trace, immutable learned weights and the original N guard.

The exact branch evaluator and hindsight best-of-four are diagnostics ONLY.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,statistics
from .voi_reference import PublicScene
from .trace_bridge import EvidenceTrace
from .rollout_audit import choose
from .n0m_two_read_option import PublicOption,public_pair_indices,_force_read
from .n0o_selective_admission import eligible,policies,SceneConditionalOption
from .n0q_learned_option_admission import scene_q,TARGETS,CONTROLS,FAMILIES_Q
from .n0r_exact_option_teacher import exact_policy_root_return

SEEDS_T={11:16119111,23:16219223,37:16319337}
COUNT_T=40
ARMS_T=('legacy','public_first','pair_terminal','public_first_terminal')
DIAGNOSTIC_MARGIN=.010
MAX_SCENES=len(SEEDS_T)*len(FAMILIES_Q)*COUNT_T

@dataclass(frozen=True)
class OptionExecution:
    """Intercept the legacy option's first informative read only, never admission.

    public_first chooses the fixed *public* best A/B plan's initial A read on an
    eligible scene, even if learned root would otherwise read another source.
    pair_terminal prevents later reads after the first complete A/B pair, but
    does not force an earlier EXIT. Other decisions come from frozen PublicOption.
    """
    base:object
    public_first:bool=False
    pair_terminal:bool=False
    def __post_init__(self):
        if type(self.public_first) is not bool or type(self.pair_terminal) is not bool:
            raise ValueError('execution factorial flags must be boolean')
    def score(self,scene:PublicScene,trace:EvidenceTrace):
        trace.validate(scene)
        original=PublicOption(self.base,root=True,pair_start=True,
                              completion=True,exit_after_pair=self.pair_terminal)
        scores=original.score(scene,trace)
        if not self.public_first or trace.events or not eligible(scene,'info'):
            return scores
        plan=public_pair_indices(scene)
        if plan is None or plan[2]<=.30+1e-11:raise AssertionError('invalid admitted pair')
        target=plan[0]
        st=trace.bayesian_state(scene)
        if choose(scene,st,scores,mode='joint_mask')==f'READ({target})':return scores
        return _force_read(scene,trace,scores,target)


def execution_policies(model):
    parent=policies(model)
    base=parent['learned_guard']
    # The original qualified R20N0O option is byte-identical; no replacement.
    return {
        'base':base,
        'legacy':parent['info_gate'],
        'public_first':SceneConditionalOption(base,OptionExecution(base,public_first=True),'info'),
        'pair_terminal':SceneConditionalOption(base,OptionExecution(base,pair_terminal=True),'info'),
        'public_first_terminal':SceneConditionalOption(base,OptionExecution(base,public_first=True,pair_terminal=True),'info'),
    }


def fresh_scenes_t(seed:int,family:str,*,count:int=COUNT_T):
    """Wholly new public-scene stream, no sampled hidden worlds or observations."""
    if seed not in SEEDS_T or family not in FAMILIES_Q:raise ValueError('unauthorized seed or family')
    if type(count) is not int or not 2<=count<=COUNT_T:raise ValueError('bounded scene count violated')
    fi=FAMILIES_Q.index(family)
    for index in range(count):
        s=SEEDS_T[seed]*15485867+fi*32452843+index*49979687+77113
        yield index,scene_q(s,family)


def exact_panel_scene(scene,ps):
    """Exact EXPECTED frozen-policy rewards, ex ante; never a runtime controller."""
    if set(ps)!={'base',*ARMS_T}:raise ValueError('incomplete policy arms')
    supported=bool(eligible(scene,'info'))
    vals={};nodes={}
    for name,pol in ps.items():
        result=exact_policy_root_return(scene,pol)
        vals[name]=result.value;nodes[name]=result.visited_nodes
    if not supported and any(abs(vals[name]-vals['base'])>1e-12 for name in ARMS_T):
        raise AssertionError('a non-admitted option changed baseline expected value')
    # Distinct first-address and terminal arms must be factored within exactly
    # the SAME admission contract. No post-hoc per-family thresholding.
    first_effect=vals['public_first']-vals['legacy']
    terminal_effect=vals['pair_terminal']-vals['legacy']
    interaction=vals['public_first_terminal']-vals['public_first']-vals['pair_terminal']+vals['legacy']
    best=max(vals[name] for name in ARMS_T)
    hindsight=best-vals['legacy']
    if hindsight< -1e-9:raise AssertionError('offline best-of-four below included legacy')
    # Compare new execution mechanisms to publicly known pair reference.
    # For a viable pair, the ex-ante expected two-read return is exactly
    # |(2pA-1)(2pB-1)| - costA - costB in this symmetric latent model.
    plan=public_pair_indices(scene)
    public_pair_value=max(.30,plan[2]) if plan is not None else .30
    return {
      **vals,'eligible':int(supported),'nodes':sum(nodes.values()),
      'first_effect':first_effect,'terminal_effect':terminal_effect,
      'interaction':interaction,'hindsight_execution_ceiling':hindsight,
      'pair_value':public_pair_value,
    }


def evaluated_rows(model,seed:int,family:str,*,count:int=COUNT_T):
    ps=execution_policies(model)
    rows=[]
    for index,scene in fresh_scenes_t(seed,family,count=count):
        row=exact_panel_scene(scene,ps)
        row.update(trained_seed=seed,family=family,index=index)
        # Independent root-first action contrast, not dependent on hidden truth.
        if row['eligible']:
            root=EvidenceTrace();st=root.bayesian_state(scene)
            a=choose(scene,st,ps['legacy'].score(scene,root),mode='joint_mask')
            b=choose(scene,st,ps['public_first'].score(scene,root),mode='joint_mask')
            row['root_address_changed']=int(a!=b)
            if not b.startswith('READ('):raise AssertionError('eligible public-first failed to read')
        else:
            row['root_address_changed']=0
        rows.append(row)
    return rows


def summarize_t(rows,*,strict:bool=True):
    if not rows:raise ValueError('empty execution panel')
    if strict and set(r['family'] for r in rows)!=set(FAMILIES_Q):raise ValueError('incomplete families')
    out={}
    for fam in FAMILIES_Q:
        x=[r for r in rows if r['family']==fam]
        if not x:continue
        z={'n':len(x),'eligible_rate':statistics.mean(r['eligible'] for r in x),
           'root_address_change':statistics.mean(r['root_address_changed'] for r in x),
           'pair':statistics.mean(r['pair_value'] for r in x),
           'exact_nodes':sum(r['nodes'] for r in x)}
        for name in ('base',*ARMS_T):z[name]=statistics.mean(r[name] for r in x)
        for name in ARMS_T:z[name+'_vs_legacy']=z[name]-z['legacy']
        for name in ('first_effect','terminal_effect','interaction','hindsight_execution_ceiling'):
            z[name]=statistics.mean(r[name] for r in x)
        z['best_fixed_factorial_vs_pair']=max(z[n] for n in ARMS_T)-z['pair']
        out[fam]=z
    return out


def seed_summary_t(rows):
    if set(r['trained_seed'] for r in rows)!=set(SEEDS_T):raise ValueError('incomplete trained seeds')
    out={}
    for seed in SEEDS_T:
        t=[r for r in rows if r['trained_seed']==seed and r['family'] in TARGETS]
        if len(t)!=len(TARGETS)*COUNT_T:raise ValueError('incomplete target seed')
        z={name:statistics.mean(r[name]-r['legacy'] for r in t) for name in ARMS_T}
        z['hindsight_execution_ceiling']=statistics.mean(r['hindsight_execution_ceiling'] for r in t)
        z['baseline']=statistics.mean(r['base'] for r in t)
        z['qualified_legacy']=statistics.mean(r['legacy'] for r in t)
        out[seed]=z
    return out


def frozen_diagnostics_t(rows,per,*,historical:bool,immutable:bool):
    if len(rows)!=MAX_SCENES or set(per)!=set(SEEDS_T):raise ValueError('incomplete frozen bank')
    s=summarize_t(rows)
    target=[r for r in rows if r['family'] in TARGETS]
    control=[r for r in rows if r['family'] in CONTROLS]
    mean=lambda k:statistics.mean(r[k] for r in target)
    fixed_gains={name:mean(name)-mean('legacy') for name in ARMS_T}
    return {
      'historical_r20n0i_weights_3of3':bool(historical),
      'inference_weights_immutable_3of3':bool(immutable),
      'complete_bank_and_families':len(control)==len(SEEDS_T)*len(CONTROLS)*COUNT_T,
      'public_nonintervention_every_ineligible_scene':all(all(abs(r[k]-r['base'])<=1e-11 for k in ARMS_T) for r in rows if not r['eligible']),
      'expected_return_finite_and_bounded':all(all(math.isfinite(r[k]) and -1.64<=r[k]<=1. for k in ('base',*ARMS_T)) for r in rows),
      'hindsight_ceiling_nonnegative_every_scene':all(r['hindsight_execution_ceiling']>=-1e-9 for r in rows),
      'factorial_accounting_identity':all(abs(r['public_first_terminal']-r['legacy']-r['first_effect']-r['terminal_effect']-r['interaction'])<1e-9 for r in rows),
      'negative_controls_stay_abstinent':all(abs(r[k]-.30)<=1e-9 for r in rows if r['family'] in ('weak_negative','redundant_negative') for k in ('base',*ARMS_T)),
      'descriptive_first_effect_ge_0_010':fixed_gains['public_first']>=DIAGNOSTIC_MARGIN,
      'descriptive_terminal_effect_ge_0_010':fixed_gains['pair_terminal']>=DIAGNOSTIC_MARGIN,
      'descriptive_joint_effect_ge_0_010':fixed_gains['public_first_terminal']>=DIAGNOSTIC_MARGIN,
      'descriptive_execution_ceiling_ge_0_020':mean('hindsight_execution_ceiling')>=.020,
      'descriptive_positive_2of3_trained_seeds_for_joint':sum(per[x]['public_first_terminal']>0 for x in per)>=2,
    }
