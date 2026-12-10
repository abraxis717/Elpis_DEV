"""HQR experimental computational core, API v0.1.0."""

from .attention import (
    conditional_attention,
    retrieve_message,
)

from .transition import (
    project_address,
    identity_matches,
    transition_bank,
    hard_rollout,
)

from .rollout import (
    successor_margins,
    rollout_nll,
)

__version__ = "0.1.0"
