"""Disjoint, nonprospective mechanical pilot, without reconstructing trained models."""
import json,torch
from .matched_action_gain import GainNet
from .n0h_runner import generate_probe_scene,evaluate_paired,aggregate,exact_information_dominance
from .n0h_public_information_admission import NoZeroInformationReads,publicly_zero_information
from .trace_bridge import EvidenceTrace
from .matched_action_gain import LearnedPolicy

def main():
    torch.set_num_threads(1);torch.manual_seed(9876)
    model=GainNet().eval()
    cases=[]
    for family in ('held_n6','held_n6_zero_AB','held_n6_zero_AB_highcost','held_n6_near_AB'):
        scene=generate_probe_scene(291021,family)
        result=exact_information_dominance(scene)
        cases.append(result)
        print('PROOF family=%s %s'%(family,json.dumps(result,sort_keys=True)),flush=True)
        raw=LearnedPolicy(model).score(scene,EvidenceTrace())
        kept=NoZeroInformationReads(LearnedPolicy(model)).score(scene,EvidenceTrace())
        assert kept.read_values==tuple((i,v) for i,v in raw.read_values if not publicly_zero_information(scene.sources[i].role,scene.sources[i].reliability))
    rows=evaluate_paired(model,291021,count=3,families=('held_n6_zero_AB','held_n6_near_AB','held_n6'))
    print('PILOT '+json.dumps({k:round(v['gain_vs_neutral_guard'],6) for k,v in aggregate(rows).items()},sort_keys=True),flush=True)
    print('PILOT_STATUS=MECHANICS_ONLY_UNTRAINED_NO_PROSPECTIVE',flush=True)

if __name__=='__main__':main()
