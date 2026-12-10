"""Native relational attention tensor primitives."""

import torch


def conditional_attention(h, k, q, correction):
    """
    h: [batch, records, tokens, encoder_width]
    k: [batch, records, tokens, address_width]
    q: [batch, address_width]

    Returns conditional historical token attention.
    Does not replace the native terminal reader.
    """
    corrected = k + correction(h)

    logits = (
        corrected * q[:, None, None, :]
    ).sum(-1) * k.shape[-1] ** -0.5

    return logits.softmax(-1)


def retrieve_message(alpha, values):
    """Reduce native values using learned attention."""
    return (alpha[..., None] * values).sum(-2)
