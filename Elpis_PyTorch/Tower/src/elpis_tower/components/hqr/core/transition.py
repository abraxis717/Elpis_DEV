"""Recurrent address-space transformations."""

import torch
import torch.nn.functional as F

from .attention import (
    conditional_attention,
    retrieve_message,
)


def project_address(message, bridge):
    return F.normalize(message @ bridge, dim=-1)


def identity_matches(address, descriptors):
    """
    address: [batch, current_records, address_width]
    descriptors: [batch, candidates, keys, address_width]
    """
    return torch.einsum(
        "bid,bjpd->bijp",
        address,
        descriptors,
    ).amax(-1)


def transition_bank(
    h, k, v, q, descriptors, distance,
    correction, bridge, scale, recency,
):
    """
    Offline transition bank.

    All eligible record states are materialized for
    training/diagnostics. Not an inference cache.
    """
    alpha = conditional_attention(
        h, k, q, correction
    )

    message = retrieve_message(alpha, v)

    address = project_address(
        message, bridge
    )

    matches = identity_matches(
        address, descriptors
    )

    scores = (
        matches[:, None, :, :] * scale
        - recency * torch.log1p(
            distance[:, :, None, :]
        )
    )

    return scores, alpha


def hard_rollout(scores, initial_scores):
    """
    Discrete address rollout over an offline bank.
    No target labels participate in selection.
    """
    current = initial_scores.argmax(-1)

    path = [current]

    batch = torch.arange(
        scores.shape[0],
        device=scores.device,
    )

    for step in range(scores.shape[1]):
        current = scores[
            batch, step, current
        ].argmax(-1)

        path.append(current)

    return torch.stack(path, dim=1)
