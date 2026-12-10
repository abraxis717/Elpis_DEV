"""Nonprospective mechanics pilot; does not reconstruct any historical weights."""
from __future__ import annotations
import json,torch
from .matched_action_gain import GainNet
from .n0l_root_gate import paired_eval,aggregate

def run():
    torch.manual_seed(24077)
    model=GainNet().eval()
    rows=paired_eval(model,197,count=3,families=('n16_informative','n6_neutral_front','n6_no_neutral_control'))
    for family,s in aggregate(rows).items():
        print('PILOT family='+family+' '+json.dumps(s,sort_keys=True),flush=True)
    print('PILOT_STATUS=NONPROSPECTIVE_UNTRAINED_MECHANICS_ONLY',flush=True)

if __name__=='__main__':run()
