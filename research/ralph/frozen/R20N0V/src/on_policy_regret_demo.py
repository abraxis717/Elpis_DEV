"""Pre-registered independent offline controls for dual occupancy analysis."""
from __future__ import annotations
from .voi_reference import PublicScene,PublicSource
from .trace_bridge import EvidenceTrace
from .diagnostic_fixtures import OneStepUnderreader,CostBlindOverreader
from .regret_flow import decompose_regret
from .on_policy_regret import decompose_on_policy

def main():
    cases=(
      ('early_stop',PublicScene((PublicSource('A',1.,.045),PublicSource('B',1.,.045))),OneStepUnderreader(),'post_guard'),
      ('costly_overread',PublicScene((PublicSource('A',.55,.16),PublicSource('B',.55,.16))),CostBlindOverreader(),'joint_mask'),
      ('mixed_cost',PublicScene((PublicSource('A',.9,.015),PublicSource('B',.7,.16),PublicSource('B',.9,.045))),CostBlindOverreader(),'joint_mask'),
      ('redundant',PublicScene(tuple(PublicSource('A',.8,.045) for _ in range(3))),CostBlindOverreader(),'post_guard'),
    )
    for label,scene,policy,mode in cases:
        a=decompose_on_policy(scene,EvidenceTrace(),policy,mode=mode)
        b=decompose_regret(scene,EvidenceTrace(),policy,mode=mode)
        assert abs(a.total_regret-b.total_regret)<2e-9
        print(f'DUAL_CASE={label} VPI={a.policy_value:+.6f} VSTAR={a.optimal_value:+.6f} '
              f'REGRET={a.total_regret:+.6f} POLICY_RESIDUAL={a.identity_error:+.3e} '
              f'ORACLE_RESIDUAL={b.identity_error:+.3e}',flush=True)
        for x in a.depths:
            print(f'EXECUTED_DEPTH case={label} depth={x.depth} mass={x.reach_mass:.6f} '
                  f'contribution={x.regret:+.6f} underread_mass={x.premature_exit_mass:.6f} '
                  f'overread_mass={x.overread_mass:.6f}',flush=True)
        for x in b.depth:
            print(f'OPTIMAL_DEPTH case={label} depth={x.depth} contribution={x.signed_contribution:+.6f}',flush=True)
        if label=='mixed_cost':
            assert abs(a.total_regret-.16)<1e-9
            assert abs(sum(x.regret for x in a.depths if x.depth==1)-.16)<1e-9
            assert abs(sum(x.signed_contribution for x in b.depth if x.depth==2)-.16)<1e-9
            print('DEPTH_ATTRIBUTION_DIVERGENCE=PASS_EXECUTED_DEPTH1_OPTIMAL_DEPTH2',flush=True)
    print('DUAL_PERFORMANCE_DIFFERENCE_IDENTITIES=PASS_NONPROSPECTIVE',flush=True)

if __name__=='__main__':main()
