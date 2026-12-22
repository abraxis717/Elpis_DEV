"""Offline APRA trajectory supervision."""

import torch
import torch.nn.functional as F


def successor_margins(scores, gold_path):
    batch = torch.arange(
        len(gold_path),
        device=scores.device,
    )[:, None]

    steps = torch.arange(
        scores.shape[1],
        device=scores.device,
    )[None, :]

    local = scores[
        batch, steps, gold_path[:, :-1]
    ]

    target = gold_path[:, 1:]

    correct = local.gather(
        -1, target[..., None]
    ).squeeze(-1)

    competitor = local.masked_fill(
        F.one_hot(
            target,
            num_classes=scores.shape[-1],
        ).bool(),
        float("-inf"),
    ).amax(-1)

    return correct - competitor


def rollout_nll(
    scores,
    initial_scores,
    gold_path,
    temperature=2.0,
):
    """
    Soft probability propagation for training only.

    Matches the R6D4I objective. Incorrect initial
    address selections remain outside this loss.
    """
    first = initial_scores.argmax(-1)

    initial_ok = first == gold_path[:, 0]

    logp = torch.full_like(
        initial_scores, -1e9
    )

    logp.scatter_(
        1, first[:, None], 0.0
    )

    transitions = F.log_softmax(
        scores / temperature, dim=-1
    )

    losses = []

    for step in range(scores.shape[1]):
        logp = torch.logsumexp(
            logp[:, :, None]
            + transitions[:, step],
            dim=1,
        )

        target = gold_path[:, step + 1]

        losses.append(
            -logp.gather(
                1, target[:, None]
            ).squeeze(1)
        )

    losses = torch.stack(
        losses, dim=1
    ).mean(-1)

    return (
        (losses * initial_ok).sum()
        / initial_ok.sum().clamp_min(1)
    )
