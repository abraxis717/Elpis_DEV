"""Disjoint untrained public-feature/control pilot, not a scientific evaluation."""
import json
import torch
from .matched_action_gain import GainNet,LearnedPolicy,generate_scene
from .n0g_neutral_dominance import NoNeutralReads
from .n0g_runner import evaluate_paired,aggregate
from .voi_reference import PublicState
from .trace_bridge import EvidenceTrace

def main():
    torch.set_num_threads(1)
    torch.manual_seed(40961)
    models={'fixed_qpi':GainNet().eval(),'refreshed_qpi':GainNet().eval()}
    for fam in ('strong','weak','held_n6'):
        rows=evaluate_paired(models,321773,count=3,families=(fam,))
        entry=aggregate(rows)[fam]
        print('PILOT family=%s '%fam+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in entry.items() if k in ('refreshed_qpi_base','refreshed_qpi_guard','refreshed_qpi_base_neutral_reads','refreshed_qpi_guard_neutral_reads','refreshed_qpi_guard_gain')},sort_keys=True),flush=True)
    print('PILOT_STATUS=DISJOINT_UNTRAINED_NO_PROSPECTIVE_BANK',flush=True)

if __name__=='__main__':main()
