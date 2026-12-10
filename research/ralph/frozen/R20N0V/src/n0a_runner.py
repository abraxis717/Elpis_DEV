"""Prospective R20N0A matched distillation study. Run ONCE on fresh bank only."""
from __future__ import annotations
import hashlib, json, math, struct, sys
import torch
from .matched_action_gain import (FAMILIES,GainNet,fit,inspected_evaluate,summary_extended)

SEEDS=(11,23,37)
EVAL={11:143911,23:243923,37:343937}
TRAIN_SCENES=140
TRAJECTORIES=2
UPDATES=240
EPISODES_PER_FAMILY=96

def weight_digest(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        for v in tensor.detach().cpu().contiguous().flatten().tolist():
            h.update(struct.pack('!d',float(v)))
    return h.hexdigest()


def adjudicate(summaries):
    """Predeclared exploratory utility gate. NOT native Elpis qualification."""
    if set(summaries)!=set(FAMILIES):raise ValueError('missing family')
    gains=[summaries[f]['delta_vs_myopic'] for f in FAMILIES]
    pairg=[summaries[f]['delta_vs_pair'] for f in FAMILIES]
    safety={'weak':summaries['weak']['full_horizon']>=.275,
            'redundant':abs(summaries['redundant']['full_horizon']-.3)<=.001,
            'mean_gain':sum(gains)/len(gains)>=.02,
            'family_wins':sum(x>0 for x in gains)>=5,
            'pair_gap':sum(pairg)/len(pairg)>=-.03,
            'worst_pair_regression':min(pairg)>=-.15}
    return 'EXPLORATORY_UTILITY_PASS' if all(safety.values()) else 'SCIENTIFIC_NONQUAL',safety


def main():
    torch.set_num_threads(1)
    print('STUDY=R20N0A MATCHED ONE-STEP VS FULL-HORIZON DISTILLATION',flush=True)
    print('R20L_NATIVE=NOT_AVAILABLE; THIS IS AN INDEPENDENT SYNTHETIC BRANCH',flush=True)
    print(f'CONFIG seeds={SEEDS} scenes_per_seed={TRAIN_SCENES} episodes_per_family={EPISODES_PER_FAMILY} updates={UPDATES}',flush=True)
    allrows=[];digests=[];seed_results=[]
    for seed in SEEDS:
        models,nrows=fit(seed,scenes=TRAIN_SCENES,trajectories=TRAJECTORIES,updates=UPDATES,report=True)
        if models['full_horizon'].count()!=models['myopic'].count():raise RuntimeError('parameter mismatch')
        before={k:weight_digest(v) for k,v in models.items()}
        digests.append({'seed':seed,'trained':before,'rows':nrows,'params':models['full_horizon'].count()})
        print(f'TRAINED seed={seed} params={models["full_horizon"].count()} rows={nrows} '+
              f'digest_myopic={before["myopic"]} digest_full={before["full_horizon"]}',flush=True)
        rows=inspected_evaluate(models,seed=EVAL[seed],count=EPISODES_PER_FAMILY)
        after={k:weight_digest(v) for k,v in models.items()}
        if before!=after:raise RuntimeError('evaluation mutated trained parameters')
        allrows.extend(rows)
        agg=summary_extended(rows)
        mean_gain=sum(v['delta_vs_myopic'] for v in agg.values())/len(agg)
        mean_pair=sum(v['delta_vs_pair'] for v in agg.values())/len(agg)
        print(f'EVAL seed={seed} family_mean_gain_vs_myopic={mean_gain:+.6f} '+
              f'family_mean_gap_vs_pair={mean_pair:+.6f} '+
              f'weak_return={agg["weak"]["full_horizon"]:.6f}',flush=True)
        seed_results.append({'seed':seed,'mean_gain':mean_gain,'mean_pair_gap':mean_pair})
    agg=summary_extended(allrows)
    for fam,stat in agg.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(stat[k],6) for k in (
          'full_horizon','myopic','pair','oracle','unknown','delta_vs_myopic','delta_vs_pair',
          'full_horizon_reads','full_horizon_root_action_regret','full_horizon_overread',
          'full_horizon_premature_exit','full_horizon_wrong_address')},sort_keys=True),flush=True)
        frag=[r for r in allrows if r['family']==fam]
        for depth in range(5):
            vals=[r['full_horizon_depth_regrets'] for r in frag]
            observed=[v for arr in vals for d,v in arr if d==depth]
            contribution=sum(observed)/len(frag)
            print(f'DEPTH family={fam} depth={depth} contribution={contribution:.6f} '+
                  f'visited={len(observed)}/{len(frag)}',flush=True)
        buckets=[sum(v for r in frag for d,v in r['full_horizon_depth_regrets'] if d==depth)/len(frag)
                 for depth in range(5)]
        print('DEPTH_SUMMARY family='+fam+' regrets='+json.dumps([round(x,6) for x in buckets]),flush=True)
    disp,gates=adjudicate(agg)
    total=sum(agg[f]['delta_vs_myopic'] for f in FAMILIES)/len(FAMILIES)
    pair=sum(agg[f]['delta_vs_pair'] for f in FAMILIES)/len(FAMILIES)
    print('PHASE=R20N0A_MATCHED_MULTISTEP_ACTION_GAIN_DISTILLATION_R0')
    print('SCIENTIFIC_DISPOSITION='+disp)
    print('EXPLORATORY_GATES='+json.dumps(gates,sort_keys=True))
    print(f'TRAINING_SEEDS={SEEDS} EVALUATION_SEEDS={tuple(EVAL.values())}')
    print(f'PER_SEED={json.dumps(seed_results,sort_keys=True)}')
    print(f'PARAMETERS_PER_ARM={digests[0]["params"]}')
    print('TRAINED_DIGESTS='+json.dumps(digests,sort_keys=True))
    print(f'FAMILY_MEAN_GAIN_VS_MYOPIC={total:+.6f}')
    print(f'FAMILY_MEAN_GAP_VS_PAIR={pair:+.6f}')
    print(f'FAMILY_WINS={sum(agg[f]["delta_vs_myopic"]>0 for f in FAMILIES)}/{len(FAMILIES)}')
    print(f'WEAK_RETURN={agg["weak"]["full_horizon"]:.6f}')
    print(f'REDUNDANT_RETURN={agg["redundant"]["full_horizon"]:.6f}')
    print('NATIVE_TRAINED_R20L=NOT_EVALUATED')
    print('PARENT_PROSPECTIVE_R20L=CONSUMED_UNTOUCHED')
    print('PROSPECTIVE_R20N0A=CONSUMED_BY_THIS_RUN')
    print('RUNTIME_WEIGHTS=RAM_ONLY_NO_CHECKPOINT')
    print('INFERENCE_PERSISTENCE=NONE')
    print('EXIT_STATUS=0')
if __name__=='__main__':main()
