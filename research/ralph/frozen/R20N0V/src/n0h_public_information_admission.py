"""R20N0H: strictly public, exact-zero-information READ admission.

For the DECLARED C1 independent A/B/N observation model only:
* role N carries no information about the target;
* an A/B source with reliability exactly 1/2 carries no information;
* every read has a positive cost in the qualification families.

No posterior solver or hidden world is consulted. No tolerance threshold is used:
0.500001 is NOT excluded. Does not change learned scores or terminal EXIT.
Never apply this rule to a different observation model without proof.
"""
from __future__ import annotations
from dataclasses import dataclass
from .rollout_audit import Scores
from .voi_reference import PublicScene
from .trace_bridge import EvidenceTrace


def publicly_zero_information(role:str,reliability:float)->bool:
    return role == 'N' or (role in ('A','B') and reliability == 0.5)


@dataclass(frozen=True)
class NoZeroInformationReads:
    base:object

    def score(self,scene:PublicScene,trace:EvidenceTrace)->Scores:
        trace.validate(scene)
        state=trace.bayesian_state(scene)
        raw=self.base.score(scene,trace)
        raw.validate(scene,state)
        kept=tuple((i,v) for i,v in raw.read_values if not publicly_zero_information(
                  scene.sources[i].role,scene.sources[i].reliability))
        out=Scores(kept,raw.exit_value,raw.exit_action)
        out.validate(scene,state)
        return out


def action_information_counts(scene:PublicScene,actions:tuple[str,...])->dict[str,float]:
    used=set();seen=[]
    for pos,action in enumerate(actions):
        if action.startswith('READ(') and action.endswith(')'):
            if len(actions)>scene.max_reads+1:raise AssertionError('too many actions')
            i=int(action[5:-1]);
            if i<0 or i>=len(scene.sources) or i in used:raise AssertionError('bad READ')
            used.add(i);seen.append(i)
        elif action.startswith('EXIT('):
            if pos!=len(actions)-1:raise AssertionError('terminal not final')
        else:raise ValueError('bad trajectory action')
    if not actions or not actions[-1].startswith('EXIT('):raise AssertionError('missing EXIT')
    zero=[i for i in seen if publicly_zero_information(scene.sources[i].role,scene.sources[i].reliability)]
    weak=[i for i in seen if scene.sources[i].role in ('A','B') and scene.sources[i].reliability == .5]
    neutral=[i for i in seen if scene.sources[i].role=='N']
    near=[i for i in seen if scene.sources[i].role in ('A','B') and .5<scene.sources[i].reliability<.50001]
    return {'reads':len(seen),'zero_reads':len(zero),'zero_cost':sum(scene.sources[i].cost for i in zero),
            'any_zero':int(bool(zero)),'root_zero':int(bool(seen) and seen[0] in zero),
            'half_AB_reads':len(weak),'neutral_reads':len(neutral),'near_half_reads':len(near)}
