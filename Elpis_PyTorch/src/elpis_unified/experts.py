"""Shared routed expert substrate applied as bounded residuals at declared sites.

One Tower ``PackedBank`` (state-conditioned top-2, or hybrid: expert 0 plus
the best routed expert) is shared by every site; each site has its own input
RMSNorm. A site output is ``target + r`` with ``r = bank(norm(source))`` capped
to ``cap * rms(target)`` per row, so existing operator semantics are only
perturbed boundedly. The bank's output projection starts at zero: a fresh
substrate is exactly neutral. Sites are independent; routing never synchronizes
across sites.

========= ==================================================================
observe   HARP evidence code (training readout and resident refinement)
orient    ERSA orientation output h (not the recurrence)
decide    APRA latent after each APRA hop (recurrence-internal)
cross     APRA latent conditioned on the orientation h (ERSA -> Decode skip)
geometry  addressed column of the conditioned state, as a state-dependent
          proposal under protected replacement
decode    latent entering the tied Decode readout
========= ==================================================================
"""
from __future__ import annotations

import math

import torch
from torch import nn

from elpis_tower.components.experts import PackedBank

from .config import DIM, ExpertConfig


def _rms(x):
    return x.square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()


LIVE_RMS = 1e-6     # below this a target carries no signal; its contribution ratio is not defined


class SiteUsage:
    """Bounded running statistics of one site (accounting, never serialized).

    Tallies accumulate as tensors on the execution device; nothing is converted on the
    host until ``summary`` is read, so recording never synchronizes an accelerator.
    """

    def __init__(self, experts: int):
        self.experts = experts
        self.reset()

    def reset(self):
        self.calls = self.rows = 0
        self.tallies = None         # [live rows, capped live rows], [contribution, entropy], selections

    def record(self, ids, logits, target, residual, capped):
        size = target.float().square().mean(-1).sqrt()
        live = size > LIVE_RMS
        ratio = (residual.float().square().mean(-1).sqrt() / size.clamp_min(LIVE_RMS)).masked_fill(~live, 0.0)
        p = logits.float().softmax(-1)
        flat = ids.reshape(-1)
        if self.tallies is None or self.tallies[0].device != flat.device:
            old = self.tallies or (torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.float64),
                                   torch.zeros(self.experts, dtype=torch.long))
            self.tallies = tuple(t.to(flat.device) for t in old)
        counts, sums, selections = self.tallies
        counts += torch.stack((live.sum(), (capped.reshape(-1) & live).sum()))
        sums += torch.stack((ratio.sum(), -(p * p.clamp_min(1e-30).log()).sum())).double()
        selections.scatter_add_(0, flat, torch.ones_like(flat))
        self.calls += 1
        self.rows += len(ids)

    def summary(self) -> dict:
        if self.tallies is None:
            live = capped = 0
            contribution = entropy = 0.0
            selections = torch.zeros(self.experts, dtype=torch.long)
        else:
            counts, sums, selections = (t.cpu() for t in self.tallies)
            (live, capped), (contribution, entropy) = counts.tolist(), sums.tolist()
        total = int(selections.sum())
        load = (selections.double() / total) if total else selections.double()
        norm = math.log(self.experts)
        return {
            'calls': self.calls, 'rows': self.rows,
            'selections': selections.tolist(),
            'utilization': float((selections > 0).double().mean()),
            'load_entropy': float(-(load * load.clamp_min(1e-30).log()).sum()) / norm if total else 0.0,
            'routing_entropy': entropy / self.rows / norm if self.rows else 0.0,
            'contribution_rms_ratio': contribution / live if live else 0.0,   # over live targets
            'capped_fraction': capped / live if live else 0.0,
            'zero_target_fraction': (self.rows - live) / self.rows if self.rows else 0.0,
        }


class ExpertSubstrate(nn.Module):
    def __init__(self, config: ExpertConfig):
        super().__init__()
        self.config = config
        self.bank = PackedBank(DIM, config.hidden, config.experts, config.routing == 'hybrid', initialize=False)
        self.norms = nn.ModuleDict({site: nn.RMSNorm(DIM, eps=1e-6) for site in config.sites})
        self.disabled: set = set()          # runtime ablation switch (not serialized)
        self.instrument = True
        self.usage_by_site = {site: SiteUsage(config.experts) for site in config.sites}

    @torch.no_grad()
    def reset_from_seed(self, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.bank.up.normal_(0.0, 0.02, generator=g)
        self.bank.down.zero_()                   # exact neutrality until trained
        self.bank.router.weight.normal_(0.0, 0.02, generator=g)
        for norm in self.norms.values():
            norm.weight.fill_(1.0)

    # ------------------------------------------------------------- execution
    def enabled(self, site: str) -> bool:
        return site in self.norms and site not in self.disabled

    def active(self) -> bool:
        return any(self.enabled(site) for site in self.norms)

    def residual(self, site: str, target: torch.Tensor, source: torch.Tensor | None = None):
        """Bounded residual for ``target [..., 128]``, or None when the site is disabled."""
        if not self.enabled(site):
            return None
        flat = target.reshape(-1, DIM)
        origin = flat if source is None else source.reshape(-1, DIM)
        inputs = self.norms[site](origin)
        out = self.bank(inputs)
        scale = (self.config.cap * _rms(flat) / _rms(out)).clamp(max=1.0)
        residual = out * scale
        if self.instrument:
            with torch.no_grad():
                seen = inputs.detach()
                ids, _ = self.bank.selection(seen)
                self.usage_by_site[site].record(ids, self.bank.router(seen), flat.detach(), residual.detach(),
                                                scale.detach() < 1.0)
        return residual.reshape(target.shape)

    def apply(self, site: str, target: torch.Tensor, source: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.residual(site, target, source)
        return target if residual is None else target + residual

    # ------------------------------------------------------------ accounting
    def usage(self) -> dict:
        return {site: stats.summary() for site, stats in self.usage_by_site.items()}

    def reset_usage(self) -> None:
        for stats in self.usage_by_site.values():
            stats.reset()

    def accounting(self) -> dict:
        n, h = self.config.experts, self.config.hidden
        per_expert = 3 * h * DIM                       # up [2h, d] and down [d, h]
        router = n * DIM
        return {
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'expert_weights': n * per_expert, 'router': router, 'site_norms': len(self.norms) * DIM,
            'active_per_row': 2 * per_expert + router + DIM, 'active_experts_per_row': 2,
            'routing': self.config.routing, 'sites': list(self.norms),
        }

    def gradient_attribution(self) -> dict:
        up, down = self.bank.up.grad, self.bank.down.grad
        per_expert = None
        if up is not None and down is not None:
            per_expert = (up.flatten(1).square().sum(1) + down.flatten(1).square().sum(1)).sqrt().tolist()
        norm = lambda p: None if p.grad is None else float(p.grad.norm())      # noqa: E731
        return {'per_expert': per_expert, 'router': norm(self.bank.router.weight),
                'site_norms': {site: norm(m.weight) for site, m in self.norms.items()}}
