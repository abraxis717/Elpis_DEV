"""Counterfactual publication credit (R13D).

For sampled positions ``s`` of each row, the register is recomputed twice from the trajectory's own gates and
values, with the publication at ``s`` forced on and forced off, all other publications unchanged:

    utility(s) = mean over scored u > s of [ CE_u(register without the write) - CE_u(register with it) ]

The utility supervises the publication gate at ``s`` (open iff writing helps, weighted by how much), and the
loss with the write trains the published value to serve the later positions. Both uses of future targets are
training objectives only; serving takes the gate's threshold on the current position's inputs. The decode at
``u`` uses that position's most probable plan.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from . import evolution


def _registers(gates: tuple, values: tuple) -> torch.Tensor:
    """The register read before each position, ``[B, K, T, width]``, from per-sample gates ``[B, K, T]``
    and values ``[B, K, T, width]`` of the orientation and evidence publications, in that order."""
    register = values[0].new_zeros(values[0].shape[0], values[0].shape[1], values[0].shape[-1])
    out = []
    for t in range(values[0].shape[2]):
        out.append(register)
        for g, v in zip(gates, values):
            register = register + g[:, :, t, None] * (v[:, :, t] - register)
    return torch.stack(out, 2)


def publication_credit(tower, ep, trace, generator: torch.Generator, *, samples: int = 4, margin: float = 0.05) -> dict:
    """``{'gate': loss, 'content': loss, 'positive': share of sampled writes with positive utility}``."""
    sub = tower.relational
    cfg = sub.config
    B, T = ep.x.shape
    width = cfg.register_width
    plan = trace.plan_probabilities().detach().argmax(0)                  # [B, T]
    pick = plan[None, :, :, None]
    z = torch.gather(trace.z, 0, pick.expand(1, *trace.z.shape[1:]))[0]    # [B, T, 128]
    messages = torch.gather(trace.messages, 0, pick.expand(1, *trace.messages.shape[1:]))[0]
    others = messages[..., :-cfg.width]                                   # everything but the recall message
    mask = ep.mask.float()

    out = {'gate': z.new_zeros(()), 'content': z.new_zeros(()), 'positive': 0.0}
    terms = 0
    positions = torch.randint(0, T - 1, (B, samples), generator=generator)   # a later position must exist
    rows = torch.arange(B)[:, None].expand(B, samples)
    later = torch.arange(T)[None, None, :] > positions[..., None]             # [B, K, T]
    weight = mask[:, None, :] * later                                          # scored later positions
    count = weight.sum(-1)                                                     # [B, K]
    active = count > 0
    if not bool(active.any()):
        return out

    def expand(x):
        return x[:, None].expand(B, samples, *x.shape[1:])
    gates = [expand(trace.write_o.detach()), expand(trace.write_e.detach())]
    values = [expand(trace.value_o.detach()), expand(trace.value_e.detach())]
    z_k, others_k = expand(z), expand(others)
    copy_gate = copy_value = None
    if trace.copy_value is not None:
        copy_gate, copy_value = expand(trace.copy_gate), expand(trace.copy_value)

    def loss_after(register):
        recall = sub.emit('state.recall', r=register) if cfg.enabled('state.recall') \
            else register.new_zeros(B, samples, T, cfg.width)
        logits = evolution.act(tower, z_k, torch.cat((others_k, recall), -1), copy_gate, copy_value)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ep.y[:, None].expand(B, samples, T).reshape(-1),
                             reduction='none').reshape(B, samples, T)
        return (ce * weight).sum(-1) / count.clamp_min(1)                  # [B, K]

    for kind, value, logit, ran in ((0, trace.value_o, trace.logits['write_o'], None),
                                    (1, trace.value_e, trace.logits['write_e'], trace.p1.detach())):
        index = positions[..., None]
        chosen_value = value[rows, positions]                               # [B, K, width], trains the content
        forced_values = list(values)
        forced_values[kind] = values[kind].scatter(2, index[..., None].expand(B, samples, 1, width),
                                                   chosen_value[:, :, None])
        results = []
        for on in (1.0, 0.0):
            forced_gates = list(gates)
            forced_gates[kind] = gates[kind].scatter(2, index, on)
            results.append(loss_after(_registers(tuple(forced_gates), tuple(forced_values))))
        with_write, without_write = results
        utility = (without_write - with_write).detach()
        target = (utility > margin).to(z.dtype)
        importance = utility.abs().clamp(max=4.0) + 0.05
        usable = active if ran is None else active & (ran[rows, positions] > 0.5)
        if not bool(usable.any()):
            continue
        gate_logit = logit[rows, positions]
        gate = F.binary_cross_entropy_with_logits(gate_logit[usable], target[usable], weight=importance[usable],
                                                  reduction='sum') / importance[usable].sum()
        out['gate'] = out['gate'] + gate
        out['content'] = out['content'] + with_write[usable].mean()
        out['positive'] += float(target[usable].mean())
        terms += 1
    if terms:
        out['gate'], out['content'], out['positive'] = out['gate'] / terms, out['content'] / terms, out['positive'] / terms
    return out
