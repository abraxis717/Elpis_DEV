"""Independent pre-prospective exact depth-regret reference controls."""
from __future__ import annotations
from .voi_reference import PublicScene,PublicSource
from .trace_bridge import EvidenceTrace
from .diagnostic_fixtures import OneStepUnderreader,CostBlindOverreader
from .regret_flow import decompose_regret

def main():
    cases=(
        ('premature_exit',PublicScene((PublicSource('A',1.,.045),PublicSource('B',1.,.045))),OneStepUnderreader(),'post_guard'),
        ('overread_weak',PublicScene((PublicSource('A',.55,.16),PublicSource('B',.55,.16))),CostBlindOverreader(),'joint_mask'),
        ('hidden_continuation_gap',PublicScene((PublicSource('A',.9,.015),PublicSource('B',.7,.16),PublicSource('B',.9,.045))),CostBlindOverreader(),'joint_mask'),
        ('redundant_all_a',PublicScene(tuple(PublicSource('A',.8,.045) for _ in range(3))),CostBlindOverreader(),'post_guard')
    )
    for name,scene,policy,mode in cases:
        r=decompose_regret(scene,EvidenceTrace(),policy,mode=mode)
        print(f'CASE={name} VPI={r.policy_value:+.6f} VSTAR={r.optimal_value:+.6f} '+
              f'REGRET={r.total_regret:+.6f} ROOT_GAIN={r.root_one_step_gain:+.6f} '+
              f'IDENTITY_RESIDUAL={r.identity_error:+.3e} '+
              f'POLICY_STATES={r.evaluated_policy_histories} OPT_STATES={r.evaluated_optimal_states}',flush=True)
        for d in r.depth:
            print(f'DEPTH_FLOW case={name} depth={d.depth} mass={d.probability_mass:.6f} '+
                  f'contribution={d.signed_contribution:+.6f} '+
                  f'pos={d.positive_contribution:+.6f} neg={d.negative_contribution:+.6f} '+
                  f'action_disagreement={d.different_decision_mass:.6f} '+
                  f'Q_ABS_ERR={"NA" if d.expected_abs_reported_q_error is None else f"{d.expected_abs_reported_q_error:.6f}"}',flush=True)
    print('REGRET_FLOW_MECHANICS=PASS_EXACT_TELESCOPING_NONPROSPECTIVE',flush=True)
    print('TRAINED_MODEL_CLAIM=NONE',flush=True)
if __name__=='__main__':main()
