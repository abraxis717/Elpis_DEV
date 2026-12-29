"""Optimizers with explicit state residency (§22). A parameter without a gradient (an unrouted expert or faculty) is
skipped by all of them: value, moments and step count stay put.

``adamw``      torch AdamW; moments beside the parameters.
``adamw-host`` the same update with moments and arithmetic in host memory (device holds weights and gradients only).
``adafactor``  torch Adafactor: second moments kept per row and column (small), no first moment."""
from __future__ import annotations

import torch

OPTIMIZERS = ('adamw', 'adamw-host', 'adafactor')


class HostAdamW(torch.optim.Optimizer):
    """AdamW (decoupled decay) whose ``exp_avg`` / ``exp_avg_sq`` live on the CPU; gradients are copied there, the
    updated parameter is copied back. Same update rule as ``torch.optim.AdamW``."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                with torch.device('cpu'):
                    state = self.state[p]
                    if not state:
                        state['step'] = torch.zeros((), dtype=torch.float32)
                        state['exp_avg'] = torch.zeros(p.shape, dtype=torch.float32)
                        state['exp_avg_sq'] = torch.zeros(p.shape, dtype=torch.float32)
                    g = p.grad.detach().to('cpu', torch.float32)
                    state['step'] += 1
                    t = float(state['step'])
                    state['exp_avg'].mul_(beta1).add_(g, alpha=1 - beta1)
                    state['exp_avg_sq'].mul_(beta2).addcmul_(g, g, value=1 - beta2)
                    value = p.detach().to('cpu', torch.float32)
                    value = value * (1 - group['lr'] * group['weight_decay']) if group['weight_decay'] else value
                    denom = (state['exp_avg_sq'].sqrt() / (1 - beta2 ** t) ** 0.5).add_(group['eps'])
                    value = value.addcdiv(state['exp_avg'], denom, value=-group['lr'] / (1 - beta1 ** t))
                p.copy_(value)
        return loss


def make(name: str, params, *, lr: float, weight_decay: float, device: str = 'cpu') -> torch.optim.Optimizer:
    params = list(params)
    if name == 'adamw':
        options = {'fused': True} if device.startswith('cuda') else {}
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98), **options)
    if name == 'adamw-host':
        return HostAdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    if name == 'adafactor':
        return torch.optim.Adafactor(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f'unknown optimizer {name!r}; one of {OPTIMIZERS}')
