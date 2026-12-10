"""R20N0AC: OFFLINE-ONLY post-pair two-step root-regret audit.

Historical R20N0X weights and R20N0AA public final-read policy are immutable.
ExactVOI, posterior outcome integration, and scene generation remain research
scaffolding, NEVER imports of the R20N0X or R20N0AA inference policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import os
from pathlib import Path

from src.voi_reference import (PublicScene, PublicState, ExactVOI,
    TIE_EPSILON, expected_terminal, feasible_after,
    predictive_sign_probability)
from src.n0v_independent_reference import best_pair, guard
from n0x_public_residual_policy import choose, FEATURES
from n0aa_public_last_read import choose_last_public
from n0y_ood_myopic_audit import (reconstruct_ensemble,
    HISTORICAL_ENSEMBLE_SHA256, greedy_choice)
from n0ab_last_read_study import scene_for as ab_scene_for
from n0w_residual_ceiling import scene_for as w_scene_for

PHASE = 'R20N0AC_POST_PAIR_TWO_STEP_ROOT_REGRET_AUDIT_R0'
STREAMS = (86204111, 86204129, 86204147)   # Fresh, preregistered prospective seeds
PER_FAMILY = 12
TARGETS = ('n8_informative', 'n12_informative', 'n16_informative',
    'n12_cheap_repeat', 'n10_expensive', 'n12_cost_mixed',
    'n16_cost_anticorr', 'n12_A1_B11', 'n12_A11_B1',
    'n8_free_repeat', 'n12_bimodal', 'n8_weak_strong_mixed',
    'n12_varied_costs', 'n16_higher_cost', 'n16_neutral_mix')
CONTROLS = ('n7_nonintervention', 'n8_neutral_guard', 'n8_perfect', 'n12_max2')
FAMILIES = TARGETS + CONTROLS
MAX_NODES = 80000
EPS = 5e-10
ALL_SCENES = len(STREAMS) * len(FAMILIES) * PER_FAMILY
TARGET_SCENES = len(STREAMS) * len(TARGETS) * PER_FAMILY


def scene_for(seed: int, family: str) -> PublicScene:
    if type(seed) is not int or seed < 0 or family not in FAMILIES:
        raise ValueError('invalid R20N0AC scene request')
    if family == 'n16_informative':
        return w_scene_for(seed, family)
    return ab_scene_for(seed, family, budget=4)


def fresh_seed(stream: int, family: str, i: int) -> int:
    if stream not in STREAMS or family not in FAMILIES or type(i) is not int or not 0 <= i < PER_FAMILY:
        raise ValueError('invalid prospective bank key')
    return stream * 524287 + FAMILIES.index(family) * 1299709 + i * 49979687 + 170141


def _candidates(scene, state):
    read = {i for i, _ in state.observations}
    return (i for i, src in enumerate(scene.sources)
        if i not in read and src.role in ('A', 'B') and feasible_after(scene, state, i))


def offline_last_value(scene: PublicScene, state: PublicState) -> float:
    """Independent of AA inference, with explicit outcome enumeration."""
    stop, _ = expected_terminal(scene, state)
    best = stop
    if len(state.observations) >= scene.max_reads:
        return stop
    for i in _candidates(scene, state):
        p = predictive_sign_probability(scene, state, i)
        q = -scene.sources[i].cost
        if p > 0.0:
            q += p * expected_terminal(scene, state.append(scene, i, +1))[0]
        if p < 1.0:
            q += (1.0-p) * expected_terminal(scene, state.append(scene, i, -1))[0]
        if q > best + TIE_EPSILON:
            best = q
    return best


def offline_root_q(scene: PublicScene, state: PublicState, i: int) -> float:
    if i not in set(_candidates(scene, state)):
        raise ValueError('invalid offline third-read candidate')
    p = predictive_sign_probability(scene, state, i)
    value = -scene.sources[i].cost
    if p > 0.0:
        value += p * offline_last_value(scene, state.append(scene, i, +1))
    if p < 1.0:
        value += (1.0-p) * offline_last_value(scene, state.append(scene, i, -1))
    return value


def _policy_value(scene, state, actor):
    """Offline conditional expected return for public actor; no sunk pair cost."""
    if len(state.observations) > scene.max_reads:
        raise AssertionError('invalid horizon')
    action = actor(scene, state)
    if action is None:
        return expected_terminal(scene, state)[0], 0.0
    if action not in set(_candidates(scene, state)):
        raise AssertionError('actor selected infeasible/neutral/already-read source')
    p = predictive_sign_probability(scene, state, action)
    yes = _policy_value(scene, state.append(scene, action, +1), actor) if p > 0 else (0.0, 0.0)
    no = _policy_value(scene, state.append(scene, action, -1), actor) if p < 1 else (0.0, 0.0)
    return (-scene.sources[action].cost+p*yes[0]+(1.0-p)*no[0],
        1.0+p*yes[1]+(1.0-p)*no[1])


def _chosen_root_value(scene, state, root, final_actor):
    if root is None:
        return expected_terminal(scene, state)[0], 0.0
    if root not in set(_candidates(scene,state)):
        raise AssertionError('infeasible root')
    p = predictive_sign_probability(scene, state, root)
    yes = _policy_value(scene, state.append(scene, root, +1), final_actor) if p>0 else (0.0,0.0)
    no = _policy_value(scene, state.append(scene, root, -1), final_actor) if p<1 else (0.0,0.0)
    return (-scene.sources[root].cost + p*yes[0] +(1.0-p)*no[0],
        1.0+p*yes[1]+(1.0-p)*no[1])


def audit_branch(scene: PublicScene, state: PublicState, heads):
    if len(state.observations) != 2 or scene.max_reads != 4:
        raise ValueError('root-regret audit requires post-pair budget-four state')
    stop = expected_terminal(scene,state)[0]
    exact = ExactVOI(scene, MAX_NODES).solve(state)
    q = {i: offline_root_q(scene,state,i) for i in _candidates(scene,state)}
    root_ceiling = max([stop, *q.values()])
    if abs(root_ceiling-exact.value)>EPS:
        raise AssertionError('two-step root Q does not match independent ExactVOI recursion')
    learned_root = choose(scene,state,*heads)
    greedy_root = greedy_choice(scene,state)
    last_public = lambda sc,st: choose_last_public(sc,st,0.0)
    legacy_last = lambda sc,st: choose(sc,st,*heads)
    learned_hybrid, learned_reads = _chosen_root_value(scene,state,learned_root,last_public)
    greedy_hybrid, greedy_reads = _chosen_root_value(scene,state,greedy_root,last_public)
    legacy, legacy_reads = _chosen_root_value(scene,state,learned_root,legacy_last)
    greedy_legacy, _ = _chosen_root_value(scene,state,greedy_root,greedy_choice)
    learned_fixed_root = stop if learned_root is None else q[learned_root]
    greedy_fixed_root = stop if greedy_root is None else q[greedy_root]
    root_regret = exact.value-learned_fixed_root
    final_regret = learned_fixed_root-legacy
    greedy_root_regret = exact.value-greedy_fixed_root
    if any(x < -EPS for x in (root_regret, final_regret, greedy_root_regret,
            learned_fixed_root-learned_hybrid, greedy_fixed_root-greedy_hybrid)):
        raise AssertionError('failed policy/regret decomposition')
    if max(learned_hybrid, greedy_hybrid, legacy, greedy_legacy)>exact.value+EPS:
        raise AssertionError('offline ceiling exceeded')
    if abs((exact.value-legacy)-(root_regret+final_regret))>EPS:
        raise AssertionError('legacy two-component regret is not additive')
    if max(learned_reads,greedy_reads,legacy_reads)>2+EPS:
        raise AssertionError('two-read bound exceeded')
    optimal_advantage = exact.value-stop
    false_exit = learned_root is None and optimal_advantage>EPS
    excess_read = learned_root is not None and all(v<=stop+TIE_EPSILON for v in q.values())
    wrong_address = learned_root is not None and not excess_read and root_regret>EPS
    return {
        'stop':stop, 'oracle':exact.value, 'legacy':legacy,
        'learned_hybrid':learned_hybrid, 'greedy_hybrid':greedy_hybrid,
        'greedy_legacy':greedy_legacy, 'root_regret':max(0.,root_regret),
        'final_regret_legacy':max(0.,final_regret),
        'greedy_root_regret':max(0.,greedy_root_regret),
        'false_exit_regret':max(0.,root_regret) if false_exit else 0.,
        'wrong_address_regret':max(0.,root_regret) if wrong_address else 0.,
        'excess_read_regret':max(0.,root_regret) if excess_read else 0.,
        'false_exit':int(false_exit), 'wrong_address':int(wrong_address),
        'excess_read':int(excess_read),
        'learned_root_read':int(learned_root is not None),
        'greedy_root_read':int(greedy_root is not None),
        'root_agreement':int(learned_root==greedy_root),
        'learned_reads':learned_reads, 'greedy_reads':greedy_reads,
        'exact_nodes':exact.visited_states,
        'max_final_error':max(abs(learned_fixed_root-learned_hybrid),
                              abs(greedy_fixed_root-greedy_hybrid))}


def audit_scene(scene: PublicScene, heads):
    pair = best_pair(scene)
    if pair is None or not guard(scene):
        return {'eligible':0, **{k:0.0 for k in METRICS}}
    if scene.max_reads != 4:
        # The max2 control has an actual public-pair EXIT value but no
        # remaining budget: audit its true terminal value, not a placeholder.
        if scene.max_reads != 2:
            raise AssertionError('unexpected scene horizon')
        values=[]
        for a in (-1,+1):
            for b in (-1,+1):
                state=PublicState().append(scene,pair.a,a).append(scene,pair.b,b)
                value=expected_terminal(scene,state)[0]
                if abs(ExactVOI(scene,MAX_NODES).solve(state).value-value)>EPS:
                    raise AssertionError('exhausted horizon must EXIT')
                values.append(value)
        stop=statistics.mean(values)
        if abs(stop-scene.sources[pair.a].cost-scene.sources[pair.b].cost-pair.expected_return)>1e-9:
            raise AssertionError('max2 pair parity')
        return {'eligible':1, **{k:(stop if k in ('stop','oracle','legacy',
             'learned_hybrid','greedy_hybrid','greedy_legacy') else 0.0) for k in METRICS}}
    results=[]
    for a in (-1,+1):
        for b in (-1,+1):
            state=PublicState().append(scene,pair.a,a).append(scene,pair.b,b)
            results.append(audit_branch(scene,state,heads))
    stop = statistics.mean(r['stop'] for r in results)
    if abs(stop-scene.sources[pair.a].cost-scene.sources[pair.b].cost-pair.expected_return)>1e-9:
        raise AssertionError('public pair independently anchored value mismatch')
    out={k:statistics.mean(r[k] for r in results) for k in METRICS}
    if out['max_final_error']>EPS:
        raise AssertionError('public analytic final-read is not exact')
    return {'eligible':1, **out}


METRICS = ('stop','oracle','legacy','learned_hybrid','greedy_hybrid',
    'greedy_legacy','root_regret','final_regret_legacy','greedy_root_regret',
    'false_exit_regret','wrong_address_regret','excess_read_regret',
    'false_exit','wrong_address','excess_read','learned_root_read',
    'greedy_root_read','root_agreement','learned_reads','greedy_reads',
    'exact_nodes','max_final_error')


def summarize(rows):
    if len(rows)!=ALL_SCENES or len({(r['stream'],r['family'],r['index']) for r in rows})!=ALL_SCENES:
        raise AssertionError('incomplete or duplicated prospective bank')
    targets=[r for r in rows if r['family'] in TARGETS]
    controls=[r for r in rows if r['family'] in CONTROLS]
    if len(targets)!=TARGET_SCENES:
        raise AssertionError('target cardinality mismatch')
    def mean(rr,key):return statistics.mean(r[key] for r in rr)
    def delta(rr):return mean(rr,'learned_hybrid')-mean(rr,'greedy_hybrid')
    families={f:{'scenes':sum(r['family']==f for r in rows),
        'eligibility':round(mean([r for r in rows if r['family']==f],'eligible'),6),
        'gain_learned_vs_greedy_hybrid':round(delta([r for r in rows if r['family']==f]),9),
        'learned_root_regret':round(mean([r for r in rows if r['family']==f],'root_regret'),9),
        'oracle_residual_gain':round(mean([r for r in rows if r['family']==f],'oracle')-mean([r for r in rows if r['family']==f],'stop'),9)}
        for f in FAMILIES}
    streams={str(s):round(delta([r for r in targets if r['stream']==s]),9) for s in STREAMS}
    effect=delta(targets)
    se=statistics.stdev(streams.values())/math.sqrt(len(streams))
    q=lambda k:round(mean(targets,k),9)
    ceiling=mean(targets,'oracle')-mean(targets,'stop')
    summary={'all_scenes':len(rows),'target_scenes':len(targets),
        'control_scenes':len(controls),'learned_root_vs_greedy_hybrid':round(effect,9),
        'scene_stream_t95_descriptive':[round(effect-4.302653*se,9),round(effect+4.302653*se,9)],
        'post_pair_gains':{name:round(mean(targets,name)-mean(targets,'stop'),9)
            for name in ('legacy','learned_hybrid','greedy_hybrid','greedy_legacy','oracle')},
        'exact_residual_ceiling':round(ceiling,9),
        'learned_hybrid_ceiling_fraction':round((mean(targets,'learned_hybrid')-mean(targets,'stop'))/ceiling,9)
            if ceiling>0 else None,
        'learned_root_regret':q('root_regret'),
        'greedy_root_regret':q('greedy_root_regret'),
        'legacy_final_regret':q('final_regret_legacy'),
        'false_exit_regret':q('false_exit_regret'),
        'wrong_address_regret':q('wrong_address_regret'),
        'excess_read_regret':q('excess_read_regret'),
        'false_exit_fraction':q('false_exit'),
        'wrong_address_fraction':q('wrong_address'),
        'excess_read_fraction':q('excess_read'),
        'root_action_agreement':q('root_agreement'),
        'mean_expected_extra_reads_learned_hybrid':q('learned_reads'),
        'mean_expected_extra_reads_greedy_hybrid':q('greedy_reads'),
        'max_final_read_error':max(r['max_final_error'] for r in rows),
        'max_exact_nodes':max(r['exact_nodes'] for r in rows),
        'independent_training_ensembles':1, 'trained_parameters':50, 'new_parameters':0}
    checks={
        'unique_complete_bank':True,
        'control_optimal_value_is_exit':all(abs(r['oracle']-r['stop'])<=EPS for r in controls),
        'controls_greedy_exact_exit':all(abs(r['greedy_hybrid']-r['stop'])<=EPS for r in controls),
        'root_regret_nonnegative':all(r['root_regret']>=-EPS and r['greedy_root_regret']>=-EPS for r in rows),
        'exact_ceiling_respected':all(max(r[k] for k in ('legacy','learned_hybrid','greedy_hybrid','greedy_legacy'))<=r['oracle']+EPS for r in rows),
        'last_read_exact':all(r['max_final_error']<=EPS for r in rows),
        'regret_accounting_bounded':all(abs(r['false_exit_regret']+r['wrong_address_regret']+
             r['excess_read_regret']-r['root_regret'])<=EPS for r in rows),
        'finite_results':all(all(math.isfinite(r[k]) for k in METRICS) for r in rows),
        'node_and_read_bounds':all(0<=r['exact_nodes']<=MAX_NODES and 0<=r['learned_reads']<=2+EPS for r in rows),
    }
    interpretation={
        'directional_learned_vs_greedy': 'positive' if effect>0 else 'negative' if effect<0 else 'tie',
        'learned_positive_all_three_streams':all(v>0 for v in streams.values()),
        'learned_mean_gain_ge_0_002':effect>=0.002,
        'learned_recovers_ge_0_90_of_ceiling':summary['learned_hybrid_ceiling_fraction'] is not None and summary['learned_hybrid_ceiling_fraction']>=0.90,
        'stronger_than_greedy_on_ge_10_of_15_families':sum(families[f]['gain_learned_vs_greedy_hybrid']>0 for f in TARGETS)>=10,
        'control_learned_intervention_fraction':round(statistics.mean(r['learned_root_read'] for r in controls),9),
    }
    return families,streams,summary,checks,interpretation


def _reserve_prospective_bank(ticket: str):
    """Offline experiment registry, written ONCE before any scene evaluation.

    This is not inference memory: no policy module imports this code. Any
    pre-EVAL crash after ticket reservation conservatively consumes the bank.
    """
    if not ticket or not os.path.isabs(ticket):
        raise ValueError('absolute prospective bank ticket required')
    target=Path(ticket)
    if target.name!='R20N0AC_BANK_RESERVED.json':
        raise ValueError('incorrect bank registry ticket filename')
    target.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps({'phase':PHASE,'status':'CONSUMED_ON_RESERVATION',
        'streams':STREAMS,'per_family':PER_FAMILY,
        'families':FAMILIES,'total_scenes':ALL_SCENES,
        'note':'Reservation is pre-evaluation; never reuse after failure.'},
        sort_keys=True,indent=2).encode()+b'\n'
    flags=os.O_WRONLY|os.O_CREAT|os.O_EXCL
    fd=os.open(str(target),flags,0o444)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        # Fail closed: reservation is never silently removed or retried.
        raise
    print('PROSPECTIVE_BANK_TICKET='+str(target),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pilot','evaluate'))
    p.add_argument('--bank-ticket',default=None)
    args=p.parse_args(argv)

    print('PHASE='+PHASE,flush=True)
    if args.mode=='pilot':
        heads=([0.07]+[0.0]*(FEATURES-1),[0.0]*FEATURES)
        for i,f in enumerate(('n8_informative','n10_expensive','n8_perfect','n12_A1_B11','n8_free_repeat')):
            d=audit_scene(scene_for(901230+i,f),heads)
            if d['root_regret']<-EPS or d['max_final_error']>EPS:
                raise AssertionError('pilot regret invariant')
        print('PILOT_MECHANICS=PASS_NONPROSPECTIVE',flush=True)
        return 0
    if args.bank_ticket is None:
        print('BANK_TICKET_REQUIRED_FAIL_CLOSED_BEFORE_TRAINING',flush=True)
        return 4
    heads,digest=reconstruct_ensemble()
    print('HISTORICAL_ENSEMBLE_SHA256='+digest,flush=True)
    if digest!=HISTORICAL_ENSEMBLE_SHA256:
        print('HISTORICAL_ENSEMBLE=FAIL_CLOSED_NO_EVAL',flush=True)
        return 3
    before=hashlib.sha256(heads[0].tobytes()+heads[1].tobytes()).hexdigest()
    print('FROZEN_POLICY_PARITY=PASS',flush=True)
    print('R20N0AA_AND_R20N0AB_BANKS=CONSUMED_UNTOUCHED',flush=True)
    _reserve_prospective_bank(args.bank_ticket)
    print('EVAL_BEGIN_R20N0AC_FRESH_BANK_CONSUMED_ON_ERROR_OR_SUCCESS',flush=True)
    rows=[]
    for stream in STREAMS:
        for family in FAMILIES:
            for i in range(PER_FAMILY):
                scene=scene_for(fresh_seed(stream,family,i),family)
                rows.append({'stream':stream,'family':family,'index':i,**audit_scene(scene,heads)})
            print('CHECKPOINT stream='+str(stream)+' family='+family+' scenes='+str(len(rows)),flush=True)
    families,streams,summary,checks,interpretation=summarize(rows)
    checks['historical_model_immutable']=before==hashlib.sha256(heads[0].tobytes()+heads[1].tobytes()).hexdigest()
    checks['historical_model_pinned']=digest==HISTORICAL_ENSEMBLE_SHA256
    print('=== SEND BACK ===',flush=True)
    print('SOURCE_GATE=INSTALLER_VERIFIED_PARENTS',flush=True)
    print('HISTORICAL_ENSEMBLE_SHA256='+digest,flush=True)
    for f,d in families.items():print('FAMILY',f,json.dumps(d,sort_keys=True),flush=True)
    for s,v in streams.items():print('STREAM',s,'learned_minus_greedy_hybrid='+str(v),flush=True)
    print('ROOT_REGRET_SUMMARY',json.dumps(summary,sort_keys=True),flush=True)
    print('SAFETY_CHECKS',json.dumps(checks,sort_keys=True),flush=True)
    print('PREREGISTERED_INTERPRETIVE_THRESHOLDS',json.dumps(interpretation,sort_keys=True),flush=True)
    result='TWO_STEP_ROOT_REGRET_DIAGNOSTIC_ONLY' if all(checks.values()) else 'NONQUAL_SAFETY_OR_SEMANTIC_FAILURE'
    print('SCIENTIFIC_DISPOSITION='+result,flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('EVALUATION_EXIT_STATUS='+str(0 if all(checks.values()) else 1),flush=True)
    return 0 if all(checks.values()) else 1

if __name__=='__main__':
    raise SystemExit(main())
