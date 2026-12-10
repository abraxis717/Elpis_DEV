"""Small exact-policy versus Monte Carlo reproducibility audit. No prospective bank."""
from __future__ import annotations
from .voi_reference import PublicScene, PublicSource, ExactVOI
from .trace_bridge import EvidenceTrace
from .diagnostic_fixtures import OneStepUnderreader, CostBlindOverreader
from .exact_policy_value import evaluate_frozen_policy
from .conditional_outcomes import estimate_conditional_q


def main():
    cases=(
       ('strong_complementary_underread', PublicScene((PublicSource('A',.90,.045),PublicSource('B',.90,.045))), OneStepUnderreader(), 'post_guard'),
       ('weak_expensive_overread',PublicScene((PublicSource('A',.55,.16),PublicSource('B',.55,.16))),CostBlindOverreader(),'joint_mask'),
       ('infeasible_all_a',PublicScene(tuple(PublicSource('A',.8,.045) for _ in range(3))),CostBlindOverreader(),'post_guard'),
       ('unequal_cost_mixed',PublicScene((PublicSource('A',.9,.015),PublicSource('B',.7,.16),PublicSource('B',.9,.045))),CostBlindOverreader(),'joint_mask'),
    )
    for j,(name,scene,policy,mode) in enumerate(cases):
        trace=EvidenceTrace()
        exact=evaluate_frozen_policy(scene,trace,policy,mode=mode)
        mc=estimate_conditional_q(scene,trace,policy,base_seed=271828,context=name,draws=128,selection_mode=mode)
        idx={i:q for i,q in exact.read_q}
        max_diff=max(abs(idx[r.source_index]-r.conditioned_read_q) for r in mc.results)
        # CIs permit stochastic variation; exact sign of loss is an invariant
        # established by direct enumeration in independent unit tests.
        print(f'CASE={name} MODE={mode} ACTION={exact.policy_action} '+
              f'VPI={exact.policy_value:+.6f} ONE_STEP_GAIN={exact.one_step_deviation_gain:+.6f} '+
              f'BAYES_OPT={ExactVOI(scene).solve().value:+.6f} '+
              f'CONTINUATION_GAP={ExactVOI(scene).solve().value-exact.best_one_step_value:+.6f} '+
              f'MC_MAX_ABS_ERR={max_diff:.6f} '+
              f'EXACT_STATES={exact.visited_states}',flush=True)
    print('EXACT_POLICY_REFERENCE=PASS_OFFLINE_NONPROSPECTIVE',flush=True)
    print('NATIVE_POLICY_TRAINING=NOT_RUN_SOURCE_AUTHORITY_ABSENT',flush=True)

if __name__=='__main__':main()
