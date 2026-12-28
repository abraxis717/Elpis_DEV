"""R20 configuration. Each mechanism can be switched off back to the R19 behaviour, which is how the R20F arms
and the ablations are built."""
from __future__ import annotations

import dataclasses

from ..config import R19Config


@dataclasses.dataclass(frozen=True)
class R20Config(R19Config):
    identity: str = 'exact'          # candidate features: 'exact' (full-segment and byte relations) or 'r19'
    construction: str = 'conditioned'  # second key segment: 'conditioned' on the first, or 'parallel'
    reads: str = 'conditioned'       # successive reads: the Observe query also reads previous keys, or 'independent'
    pairs: str = 'independent'       # 'joint' scores (identity, relation) pairs; 'independent' picks each segment
    workspace: bool = True           # relational publications (first/last/unresolved key, result, objective)
    compute: str = 'decide'          # transformations owned by Decide through APRA, or R19's 'act' compute head
    objective: bool = True           # persistent objective across committed bytes
    count_match: bool = True         # learned count interpretation compared with progress
    recovery: bool = True            # missed-identity features and at most ``max_missing`` missed reads
    max_missing: int = 3
    lookahead: bool = False          # R21: the keep decision sees the payload byte that would remain (off in R20)
    transform: int = 128             # hidden width of the Decide transformation
    version: int = 2

    def __post_init__(self):
        super().__post_init__()
        if self.identity not in ('exact', 'r19') or self.construction not in ('conditioned', 'parallel') \
                or self.reads not in ('conditioned', 'independent') or self.pairs not in ('joint', 'independent') \
                or self.compute not in ('decide', 'act'):
            raise ValueError('invalid R20 configuration')

    @staticmethod
    def from_dict(values: dict) -> 'R20Config':
        return R20Config(**values)


# the R20F arms (screened against R19 itself, arm A)
ARMS = {
    'r20': {},
    'exact_only': {'construction': 'parallel', 'reads': 'independent'},                          # B
    'conditioned_key': {'reads': 'independent'},                                                # C
    'conditioned_reads': {'construction': 'parallel'},                                          # D
    'joint_pairs': {'construction': 'parallel', 'reads': 'independent', 'pairs': 'joint'},      # E
    'combined': {'pairs': 'joint'},                                                             # F
    'act_compute': {'compute': 'act'},                                     # parameter allocation: R19 compute
    'r19_identity': {'identity': 'r19'},
    'no_workspace': {'workspace': False},
    'no_objective': {'objective': False},
    'no_recovery': {'recovery': False},
    'gru_controller': {'controller': 'gru'},
}
