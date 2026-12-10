"""Untrained mechanics only: entirely separate pilot seed and no historical weight reconstruction."""
from __future__ import annotations
import json,torch
from .matched_action_gain import GainNet
from .n0k_informative_address import paired_eval,aggregate

def main():
    model=GainNet().eval()
    rows=paired_eval(model,seed=823713,count=3,families=('n6_neutral_front','n16_neutral_twelve','n8_informative'))
    print('PILOT_STATUS=UNTRAINED_MECHANICS_ONLY',flush=True)
    for f,s in aggregate(rows).items():
        print('PILOT '+f+' '+json.dumps({'base':s['learned_guard'],'role':s['role_completion'],'all':s['all_maxp']},sort_keys=True),flush=True)
if __name__=='__main__':main()
