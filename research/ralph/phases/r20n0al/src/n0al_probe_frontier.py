"""R20N0AL: C2c public calibration cost and quality frontier, diagnostic only.

Uses real, pinned R20N0AG/AJ/AK source. No new inference component, training,
private partition at inference, new storage, or permanent read-state mutation.
The alternative costs/qualities are distinct offline counterfactual public scenes;
we never switch their specifications mid-episode.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj
import n0ak_calibration_value_diagnostic as ak

PHASE='R20N0AL_C2C_CALIBRATION_COST_FRONTIER_DIAGNOSTIC_R0'
SEEDS=(99372011,99372029,99372047)
PILOT_SEED=72093511
FAMILIES=tuple(f for f in ak.FAMILIES if f!='prohibitive_cost_control')
CONTROLS=frozenset(('zero_flip_control','random_probe_control'))
SCENES_PER_FAMILY=4
COST_GRID=(0.,.006,.012,.024,.048,.096)
NEARPERFECT_FREE='nearperfect_free'
NEARPERFECT_ACCURACY=.999
TOL=2e-9


def with_probe_spec(scene, cost, accuracy=None):
    if not math.isfinite(cost) or cost < 0:raise ValueError('invalid probe cost')
    if accuracy is not None and (not math.isfinite(accuracy) or not .5 <= accuracy <= 1):
        raise ValueError('invalid probe accuracy')
    return replace(scene,probes=tuple(aj.CalibrationProbe(p.accuracy if accuracy is None else accuracy,cost)
                                      for p in scene.probes))


def arm_key(cost):
    return 'c'+format(round(cost*1000),'03d')


def evaluate_scene(scene, check_independent=False):
    """Integrate exact root values under the same true initial-pair mixture.

    Public probe prices do not alter the observation law. The 99.9%-accurate/free
    arm changes post-pair probe reliability and is a separate diagnostic.
    Exact 1.0 accuracy is excluded due to an upstream floating-boundary bug.
    """
    if scene.n_total!=8 or scene.base.max_reads!=4 or len(scene.probes)!=2:
        raise ValueError('unexpected study dimensions')
    if (scene.base.sources[0].role,scene.base.sources[1].role)!=('A','B'):
        raise ValueError('pair roles')
    baseline=ak.no_anchor_scene(scene)
    arms={arm_key(cost):with_probe_spec(scene,cost) for cost in COST_GRID}
    arms[NEARPERFECT_FREE]=with_probe_spec(scene,0.,NEARPERFECT_ACCURACY)
    out={key:defaultdict(float) for key in arms}
    for state,mass in ak.paired_branches(scene):
        ref=ag.exact_plan(scene.base,ag.State(state.observations))
        if abs(ref.value-aj.exact_plan(baseline,state).value)>TOL:
            raise AssertionError('C2b reduction drift')
        if check_independent:
            aj.verify_independent_posterior(scene,state)
            for test in arms.values():aj.verify_independent_posterior(test,state)
        prior_h=aj.entropy(aj.hypothesis_posterior(scene,state))
        # This known-H value is intentionally not inferred by any deployed arm.
        prev=None
        for cost in COST_GRID:
            key=arm_key(cost)
            alt=arms[key]
            plan=aj.exact_plan(alt,state)
            if plan.value+TOL<ref.value:raise AssertionError('optionality violated')
            if prev is not None and plan.value>prev+TOL:
                raise AssertionError('higher probe price raised optimal value')
            prev=plan.value
            r=ak.rollout_policy(alt,state)
            d=out[key]
            d['postpair_gain_over_no_probes']+=mass*(plan.value-ref.value)
            d['root_probe_probability']+=mass*float(plan.action.startswith('READ(') and int(plan.action[5:-1])>=scene.n_base)
            d['expected_anchor_reads']+=mass*r[1]
            d['any_anchor_probability']+=mass*r[2]
            d['expected_anchor_cost']+=mass*r[3]
            d['hypothesis_information_bits']+=mass*(prior_h-r[4])
            d['expected_additional_reads']+=mass*r[0]
        pf=arms[NEARPERFECT_FREE]
        pfp=aj.exact_plan(pf,state)
        if pfp.value+TOL<aj.exact_plan(arms[arm_key(0.)],state).value:
            raise AssertionError('higher-accuracy probes cannot lower Bayes optimal value')
        r=ak.rollout_policy(pf,state)
        d=out[NEARPERFECT_FREE]
        d['postpair_gain_over_no_probes']+=mass*(pfp.value-ref.value)
        d['root_probe_probability']+=mass*float(pfp.action.startswith('READ(') and int(pfp.action[5:-1])>=scene.n_base)
        d['expected_anchor_reads']+=mass*r[1]
        d['any_anchor_probability']+=mass*r[2]
        d['expected_anchor_cost']+=mass*r[3]
        d['hypothesis_information_bits']+=mass*(prior_h-r[4])
        d['expected_additional_reads']+=mass*r[0]
    result={key:dict(record) for key,record in out.items()}
    for key,rec in result.items():
        if any(not math.isfinite(v) for v in rec.values()):raise AssertionError('nonfinite result')
        if rec['postpair_gain_over_no_probes']< -TOL:raise AssertionError('negative optionality')
        if rec['expected_additional_reads']>2+TOL or rec['expected_anchor_reads']>2+TOL:
            raise AssertionError('read cap exceeded')
        if rec['any_anchor_probability']>1+TOL or rec['hypothesis_information_bits']<-TOL:
            raise AssertionError('probability or information invalid')
        if key != NEARPERFECT_FREE:
            if abs(rec['expected_anchor_cost']-float(key[1:])/1000*rec['expected_anchor_reads'])>TOL:
                raise AssertionError('anchor cost accounting invalid')
    return result


def avg(records):
    if not records:raise ValueError('empty aggregation')
    return {k:sum(r[k] for r in records)/len(records) for k in records[0]}


def summarize_scene_rows(rows):
    return {key:avg([rec[key] for rec in rows]) for key in rows[0]}


def run(pilot=False):
    seeds=(PILOT_SEED,) if pilot else SEEDS
    n=1 if pilot else SCENES_PER_FAMILY
    family_rows=defaultdict(list)
    stream_rows=defaultdict(list)
    all_rows=[]
    for seed in seeds:
        rng=random.Random(seed)
        for family in FAMILIES:
            for i in range(n):
                scene=ak.make_scene(family,rng)
                row=evaluate_scene(scene,check_independent=pilot)
                family_rows[family].append(row)
                stream_rows[seed].append(row)
                all_rows.append(row)
            if not pilot:print('EVAL_CHECKPOINT seed='+str(seed)+' family='+family,flush=True)
    summary=summarize_scene_rows(all_rows)
    families={f:summarize_scene_rows(v) for f,v in family_rows.items()}
    for control in CONTROLS:
        for key in (arm_key(c) for c in COST_GRID):
            if abs(families[control][key]['postpair_gain_over_no_probes'])>TOL or families[control][key]['expected_anchor_reads']>TOL:
                raise AssertionError('false-green negative control '+control+' '+key)
    # Near-perfect/free is a redesigned probe, not the random-probe control.
    if abs(families['zero_flip_control'][NEARPERFECT_FREE]['postpair_gain_over_no_probes'])>TOL:
        raise AssertionError('zero flip perfect-free control failed')
    for a,b in zip(COST_GRID,COST_GRID[1:]):
        if summary[arm_key(a)]['postpair_gain_over_no_probes']+TOL<summary[arm_key(b)]['postpair_gain_over_no_probes']:
            raise AssertionError('price monotonicity failed')
    for key in summary:
        if summary[key]['expected_additional_reads']>2+TOL:raise AssertionError('global read cap')
    return {'phase':PHASE,'seeds':list(seeds),'scenes':len(all_rows),
        'target_scenes':len(all_rows)-len(CONTROLS)*len(seeds)*n,
        'control_scenes':len(CONTROLS)*len(seeds)*n,
        'cost_grid':list(COST_GRID),'summary':summary,'families':families,
        'streams':{str(seed):summarize_scene_rows(v) for seed,v in stream_rows.items()},
        'interpretation':{'value_monotone_in_probe_price':True,'budget_fixed_at_four':True,
            'cost_zero_still_spends_read_slots':True,'nearperfect_free_changes_observation_law':True,
            'nearperfect_accuracy':NEARPERFECT_ACCURACY,'exact_perfect_boundary_unqualified':True,
            'candidate_hypotheses_public_true_h_hidden':True,'no_model_training':True,
            'current_probe_family_construction_frozen':True},
        'scientific_disposition':'PILOT_NONPROSPECTIVE' if pilot else 'C2C_PROBE_COST_FRONTIER_DIAGNOSTIC_ONLY'}


def reserve_bank(ticket):
    path=Path(ticket)
    if not path.parent.is_dir() or path.parent.is_symlink() or path.exists() or path.is_symlink():
        raise RuntimeError('bank registry unavailable or already consumed')
    protocol=Path(__file__).resolve().with_name('protocol.json')
    metadata={'phase':PHASE,'status':'CONSUMED_AT_EVAL_BEGIN','seeds':SEEDS,'families':FAMILIES,
        'cost_grid':COST_GRID,'scenes_per_family':SCENES_PER_FAMILY,
        'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest()}
    fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)
    with os.fdopen(fd,'w') as fp:
        json.dump(metadata,fp,sort_keys=True,separators=(',',':'));fp.write('\n');fp.flush();os.fsync(fp.fileno())
    print('EVAL_BEGIN bank_reserved='+str(path),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pilot','evaluate'))
    p.add_argument('--bank-ticket');args=p.parse_args()
    if args.mode=='evaluate':
        if not args.bank_ticket:raise SystemExit('bank ticket required')
        reserve_bank(args.bank_ticket)
    elif args.bank_ticket:raise SystemExit('pilot cannot reserve bank')
    t=time.perf_counter();result=run(args.mode=='pilot')
    result['runtime_s']=round(time.perf_counter()-t,4)
    print('C2C_PROBE_COST_FRONTIER_SUMMARY '+json.dumps(result,sort_keys=True,separators=(',',':')),flush=True)
    print('SCIENTIFIC_DISPOSITION='+result['scientific_disposition'],flush=True)
    print('EVALUATION_EXIT_STATUS=0',flush=True)

if __name__=='__main__':main()
