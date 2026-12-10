"""R20N0G: public-role-only dominance guard for zero-information N-source reads.

No posterior oracle, hidden signs, or target labels. Does not mutate the donor
or scorer. Valid only under the declared A*B synthetic environment contract.
"""
from __future__ import annotations
from dataclasses import dataclass
from .rollout_audit import Scores
from .voi_reference import PublicScene
from .trace_bridge import EvidenceTrace

@dataclass(frozen=True)
class NoNeutralReads:
    base: object
    def score(self, scene: PublicScene, trace: EvidenceTrace) -> Scores:
        trace.validate(scene)
        raw=self.base.score(scene,trace)
        raw.validate(scene,trace.bayesian_state(scene))
        kept=tuple((i,v) for i,v in raw.read_values if scene.sources[i].role != 'N')
        result=Scores(kept,raw.exit_value,raw.exit_action)
        result.validate(scene,trace.bayesian_state(scene))
        return result

def neutral_stats(scene:PublicScene, actions:tuple[str,...]):
    indices=[]
    for action in actions:
        if action.startswith('READ(') and action.endswith(')'):
            i=int(action[5:-1])
            indices.append(i)
            if len(indices)>scene.max_reads:raise AssertionError('read budget violated')
        elif action.startswith('EXIT('):
            if action!=actions[-1]:raise AssertionError('post-terminal actions')
        else:raise ValueError('invalid action in trajectory')
    neutral=tuple(i for i in indices if scene.sources[i].role=='N')
    return {'neutral_reads':len(neutral),
            'neutral_cost':sum(scene.sources[i].cost for i in neutral),
            'total_reads':len(indices),
            'any_neutral':int(bool(neutral))}
