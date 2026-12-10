"""Small nonprospective cross-cardinality pilot, no historical weights required."""
from __future__ import annotations
import json,torch
from .matched_action_gain import GainNet
from .n0j_cardinality_transfer import FAMILIES_J,scene_for,paired_eval,aggregate

def main():
    torch.set_num_threads(1)
    torch.manual_seed(952771)
    a=GainNet().eval()
    models={'donor':a,'n_blind':a,'n_rank_aux':a}
    rows=paired_eval(models,854002,count=2)
    s=aggregate(rows)
    if len(s)!=len(FAMILIES_J) or len(rows)!=2*len(FAMILIES_J):
        raise AssertionError('pilot episode count')
    for fam in FAMILIES_J:
        print('PILOT '+fam+' '+json.dumps({k:round(v,5) if isinstance(v,float) else v for k,v in s[fam].items() if k in ('n','n_rank_aux','rank_guard','rank_guard_neutral_reads')},sort_keys=True))
    print('PILOT_STATUS=PASS_NONPROSPECTIVE_UNTRAINED_MECHANICS',flush=True)
if __name__=='__main__':main()
