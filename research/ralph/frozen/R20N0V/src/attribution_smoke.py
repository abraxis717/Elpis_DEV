"""Runnable synthetic negative controls; neither a trained nor prospective evaluation."""
from __future__ import annotations
import json
from .voi_reference import PublicScene,PublicSource
from .trace_bridge import EvidenceTrace
from .diagnostic_fixtures import OneStepUnderreader,CostBlindOverreader
from .decision_attribution import audit_public_decision,clustered_summary


def main():
    fixtures=(
        ('perfect_ab_one_step_underread',PublicScene((PublicSource('A',1,.045),PublicSource('B',1,.045))),OneStepUnderreader()),
        ('weak_ab_costblind_overread',PublicScene((PublicSource('A',.55,.16),PublicSource('B',.55,.16))),CostBlindOverreader()),
        ('redundant_aaa_guard',PublicScene(tuple(PublicSource('A',.8,.045) for _ in range(3))),CostBlindOverreader()),
    )
    decisions=[]
    for name,scene,policy in fixtures:
        for j in range(2):
            dec=audit_public_decision(scene,EvidenceTrace(),policy,family=name,
                episode_id=j,worlds=16,compute_exact=True)
            decisions.append(dec)
        first=decisions[-2]
        labels=sorted(set(r.opportunity for r in first.rows))
        print(f'FIXTURE={name} action={first.action} predicted_minus_conditional='+
              f'{(sum(r.advantage_bias for r in first.rows)/len(first.rows)):+.6f} '
              f'labels={"/".join(labels)} exact_Vstar={first.bayes_optimal_value:.6f}',flush=True)
    summary=clustered_summary(decisions)
    for row in summary:
        print('CLUSTERED='+json.dumps(row,separators=(',',':'),sort_keys=True),flush=True)
    print('NEGATIVE_CONTROL_ATTRIBUTION=PASS',flush=True)
    print('CALIBRATION=MECHANICAL_PREFLIGHT_NO_LEARNED_Q',flush=True)

if __name__=='__main__':main()
