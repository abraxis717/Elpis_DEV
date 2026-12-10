"""BunnyNet: the Recurrent Sufficient Inference State (RSIS) inside RALPH.

Preserve identifiable information. Bound residual uncertainty. Declare lost revisability.

BunnyNet implements the Recurrent Sufficient Inference State (RSIS) research
formulation within RALPH. The subsystem name recognizes Hope (@Hopegonedark on X) and
her contribution to the collaborative research discussions that motivated this work.
The implementation and mathematical claims are separately documented and qualified
(see BUNNYNET.md). Attribution does not assign or extinguish contributor rights.

The exact reference (this package without ``numerical``) uses only the Python standard
library. Every claim it makes is either an exact rational identity checked by the code,
a typed disposition with the obligation that decided it, or an explicitly labelled
floating-point verification. Nothing here is a machine-checked formal proof.
"""
from .contracts import (BASE_ASSUMPTIONS, BOUNDED_SYSTEMATIC_PERTURBATION, FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY,
                        GAUSSIAN_NOISE, INDEPENDENT_BLOCKS, KNOWN_ASSUMPTIONS, KNOWN_COVARIANCE, LINEAR_MODEL,
                        NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, BiasModel, Disposition, LinearModel,
                        NuisanceUncertainty, Outcome, assumptions)
from .exact import SpecificationError
from .governor import (AddEvidence, AddPartition, AdmissionQuery, AdmissionReport, BunnyNet, BunnyNetState,
                       ExtendDictionary, MergePartitions, Proposal, ReviseModel, RevokeSource, TRANSITIONS)
from .provenance import UNBOUNDED, BlockProvenance
from .resources import DEFAULT_POLICY, Meter, ResourceExhausted, ResourcePolicy
from .sufficient_state import EvidenceBlock, UnsupportedCorrelation
from .uncertainty import CoverageSpec
from .verification import VERIFIER_VERSION, Certificate

__all__ = [
    "AddEvidence", "AddPartition", "AdmissionQuery", "AdmissionReport", "BASE_ASSUMPTIONS",
    "BOUNDED_SYSTEMATIC_PERTURBATION", "BiasModel", "BlockProvenance", "BunnyNet", "BunnyNetState",
    "Certificate", "CoverageSpec", "DEFAULT_POLICY", "Disposition", "EvidenceBlock", "ExtendDictionary",
    "FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY", "GAUSSIAN_NOISE", "INDEPENDENT_BLOCKS", "KNOWN_ASSUMPTIONS",
    "KNOWN_COVARIANCE", "LINEAR_MODEL", "LinearModel", "MergePartitions", "Meter", "NO_SYSTEMATIC_PERTURBATION",
    "NuisanceUncertainty", "Outcome", "Proposal", "ResourceExhausted", "ResourcePolicy", "ReviseModel",
    "RevokeSource", "SpecificationError", "TRANSITIONS", "UNBOUNDED", "UnsupportedCorrelation",
    "VERIFIER_VERSION", "ZERO_MEAN_NOISE", "assumptions",
]
