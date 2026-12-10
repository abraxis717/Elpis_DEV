"""Deterministic non-prospective fixtures for the offline audit estimator."""
from .voi_reference import PublicScene, PublicSource, expected_terminal
from .rollout_audit import Scores
from .trace_bridge import EvidenceTrace
from .conditional_outcomes import estimate_conditional_q

class Pair:
    def score(self,scene,trace):
        value,choice=expected_terminal(scene,trace.bayesian_state(scene))
        used={i for i,_ in trace.events}
        return Scores(tuple((i,1.1) for i in range(len(scene.sources)) if i not in used),value,choice)
class Abstain:
    def score(self,scene,trace):
        used={i for i,_ in trace.events}
        return Scores(tuple((i,.1) for i in range(len(scene.sources)) if i not in used),.3,'EXIT(UNKNOWN)')

def main():
    strong=PublicScene((PublicSource('A',1.,.05),PublicSource('B',1.,.05)))
    weak=PublicScene((PublicSource('A',.52,.12),PublicSource('B',.52,.12)))
    a=estimate_conditional_q(strong,EvidenceTrace(),Pair(),base_seed=9,context='sanity_perfect',draws=24)
    b=estimate_conditional_q(weak,EvidenceTrace(),Abstain(),base_seed=9,context='sanity_weak',draws=24)
    print('FIXTURE_PERFECT_Q_PI={:.6f} EXIT={:.6f} ADV={:.6f}'.format(a.results[0].conditioned_read_q,a.results[0].conditioned_exit_q,a.results[0].conditioned_advantage))
    print('FIXTURE_WEAK_FORCE_READ_Q_PI={:.6f} EXIT={:.6f} ADV={:.6f}'.format(b.results[0].conditioned_read_q,b.results[0].conditioned_exit_q,b.results[0].conditioned_advantage))
    print('OFFLINE_CONDITIONAL_REFERENCE=SANITY_ONLY')

if __name__=='__main__':main()
