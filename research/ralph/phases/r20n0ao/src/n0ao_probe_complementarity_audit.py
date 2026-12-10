"""R20N0AO: prospective diagnostic of *decision* complementarity, not MI alone.

Actual SHA-pinned AG/AJ/AK/AL/AM/AN code supplies the C2c observation law,
initial-pair mass, full and restricted planners, and independent raw-world
controls. This adds no production inference component or trained parameters.

The two cost arms differ only in public read prices; both are evaluated under
exactly the same latent-world observation law. No near-perfect quality arms.
"""
from __future__ import annotations
from collections import defaultdict
import argparse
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
import n0al_probe_frontier as al
import n0am_task_relevance as am
import n0an_probe_value_attribution as an

PHASE='R20N0AO_C2C_PROBE_COMPLEMENTARITY_VALUE_DIAGNOSTIC_R1'
SEEDS=(104322111,104322129,104322147)
PILOT_SEED=62517391
FAMILIES=('cross_role','mixed_cost','high_flip','mixed_reliability',
          'same_role_split','three_hypotheses','asymmetric','weak_probes',
          'random_probe_control','zero_flip_control')
CONTROLS=frozenset(('random_probe_control','zero_flip_control'))
COST_ARMS={'free':0.0,'priced':0.012}
SCENES_PER_FAMILY=4
TOL=3e-9
MEASURES=('one_probe_value','second_probe_incremental_value','all_probe_option_value',
          'two_probe_execution_probability','full_policy_root_probe_probability',
          'joint_information_h_bits','joint_information_y_bits',
          'second_positive_scene','one_positive_scene')


def audit_scene(base_scene,independent=False):
    """Paired exact return comparisons, same initial state and observation law."""
    if base_scene.base.max_reads!=4 or base_scene.n_base!=6 or len(base_scene.probes)!=2:
        raise ValueError('invalid C2c scene dimensions')
    if any(p.accuracy >= 1. for p in base_scene.probes):
        raise ValueError('exact perfect probes excluded')
    if any(p.accuracy != base_scene.probes[0].accuracy for p in base_scene.probes):
        raise ValueError('unequal accuracy probes not in protocol')
    out={}
    for name,price in COST_ARMS.items():
        scene=al.with_probe_spec(base_scene,price)
        if scene.base != base_scene.base or scene.probe_groups != base_scene.probe_groups:
            raise AssertionError('changed public dependency model across price arms')
        if any(a.accuracy != b.accuracy for a,b in zip(scene.probes,base_scene.probes)):
            raise AssertionError('price changed observation law')
        row=an.paired_metrics(scene,independent=independent)
        record={key:float(row[key]) for key in MEASURES if key not in ('one_positive_scene','second_positive_scene')}
        record['second_positive_scene']=float(row['second_probe_incremental_value']>TOL)
        record['one_positive_scene']=float(row['one_probe_value']>TOL)
        if abs(record['one_probe_value']+record['second_probe_incremental_value']-record['all_probe_option_value'])>TOL:
            raise AssertionError('decomposition drift')
        if min(record['one_probe_value'],record['second_probe_incremental_value'])<-TOL:
            raise AssertionError('negative option value')
        if not all(math.isfinite(v) for v in record.values()):
            raise AssertionError('nonfinite metric')
        if not 0-TOL<=record['two_probe_execution_probability']<=1+TOL:
            raise AssertionError('invalid pair execution probability')
        out[name]=record
    if out['priced']['all_probe_option_value']>out['free']['all_probe_option_value']+TOL:
        raise AssertionError('higher probe price raised exact value')
    # C2c true observation law is unchanged by cost; MI is exactly identical.
    for metric in ('joint_information_h_bits','joint_information_y_bits'):
        if abs(out['priced'][metric]-out['free'][metric])>TOL:
            raise AssertionError('cost modified information law')
    return out


def average(items):
    if not items:raise ValueError('empty aggregation')
    if len(items)>500:raise ValueError('oversized aggregation')
    return {key:sum(row[key] for row in items)/len(items) for key in MEASURES}


def aggregate(rows):
    if not rows:raise ValueError('empty scene rows')
    if len(rows)>500:raise ValueError('unbounded scene rows')
    return {arm:average([r[arm] for r in rows]) for arm in COST_ARMS}


def run(pilot=False):
    seeds=(PILOT_SEED,) if pilot else SEEDS
    n=1 if pilot else SCENES_PER_FAMILY
    family_rows=defaultdict(list);stream_rows=defaultdict(list);all_rows=[];controls=[]
    for seed in seeds:
        rng=random.Random(seed)
        for family in FAMILIES:
            for j in range(n):
                scene=ak.make_scene(family,rng)
                # Validate a separate independent reference in nonprospective
                # pilot only, not dependent on observing the evaluation bank.
                row=audit_scene(scene,independent=pilot and j==0)
                all_rows.append(row);family_rows[family].append(row);stream_rows[str(seed)].append(row)
                if family in CONTROLS:controls.append(row)
            if not pilot:
                print('EVAL_CHECKPOINT stream='+str(seed)+' family='+family+' n='+str(n),flush=True)
    expected=len(seeds)*len(FAMILIES)*n
    if len(all_rows)!=expected or len(controls)!=len(seeds)*len(CONTROLS)*n:
        raise AssertionError('bank cardinality mismatch')
    family_results={f:aggregate(v) for f,v in family_rows.items()}
    for family in CONTROLS:
        for arm in COST_ARMS:
            r=family_results[family][arm]
            if any(abs(r[k])>TOL for k in ('one_probe_value','second_probe_incremental_value',
                  'all_probe_option_value','two_probe_execution_probability')):
                raise AssertionError('negative control falsely shows probe value '+family+':'+arm)
        if abs(family_results['random_probe_control']['free']['joint_information_h_bits'])>TOL:
            raise AssertionError('random probe control unexpectedly contains information')
    # Expected values are compared across the SAME scenes, not cross-seed samples.
    summary=aggregate(all_rows)
    target_rows=[row for f,rows in family_rows.items() if f not in CONTROLS for row in rows]
    target=aggregate(target_rows)
    stream={s:aggregate(rows) for s,rows in stream_rows.items()}
    result={'phase':PHASE,'scenes':len(all_rows),'target_scenes':len(target_rows),
        'control_scenes':len(controls),'seeds':list(seeds),
        'cost_arms':COST_ARMS,'summary':target,'families':family_results,'streams':stream,
        'controls_pass':True,'model_params_added':0,
        'interpretive_only':{
            'second_probe_value_mean_ge_0_002':target['free']['second_probe_incremental_value']>=.002,
            'second_probe_positive_each_stream':all(stream[s]['free']['second_probe_incremental_value']>TOL for s in stream),
            'second_probe_positive_families':sum(family_results[f]['free']['second_probe_incremental_value']>TOL for f in FAMILIES if f not in CONTROLS),
            'free_probe_value_ge_priced':True,
            'no_quality_intervention':True,
            'no_training':True},
        'scientific_disposition':('PILOT_NONPROSPECTIVE' if pilot
             else 'C2C_PROBE_COMPLEMENTARITY_VALUE_DIAGNOSTIC_ONLY')}
    return result


def reserve_bank(ticket):
    p=Path(ticket)
    if not p.parent.is_dir() or p.parent.is_symlink() or p.exists() or p.is_symlink():
        raise RuntimeError('bank registry unavailable or consumed')
    protocol=Path(__file__).resolve().with_name('protocol.json')
    meta={'phase':PHASE,'status':'CONSUMED_AT_EVAL_BEGIN','seeds':SEEDS,
          'families':FAMILIES,'scenes_per_family':SCENES_PER_FAMILY,
          'cost_arms':COST_ARMS,'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest()}
    fd=os.open(str(p),os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)
    with os.fdopen(fd,'w',encoding='utf8') as fp:
        json.dump(meta,fp,sort_keys=True,separators=(',',':'))
        fp.write('\n');fp.flush();os.fsync(fp.fileno())
    print('EVAL_BEGIN_BANK_CONSUMED='+str(p),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('pilot','evaluate'))
    ap.add_argument('--bank-ticket');args=ap.parse_args()
    if args.mode=='evaluate':
        if not args.bank_ticket:raise SystemExit('prospective run requires bank ticket')
        reserve_bank(args.bank_ticket)
    elif args.bank_ticket:raise SystemExit('pilot cannot reserve a bank')
    start=time.perf_counter()
    result=run(pilot=args.mode=='pilot')
    result['runtime_s']=round(time.perf_counter()-start,3)
    print('C2C_PROBE_COMPLEMENTARITY_SUMMARY '+json.dumps(result,sort_keys=True,separators=(',',':')),flush=True)
    print('SCIENTIFIC_DISPOSITION='+result['scientific_disposition'],flush=True)
    print('EVALUATION_EXIT_STATUS=0',flush=True)

if __name__=='__main__':main()
