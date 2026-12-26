"""Shared routed expert substrate applied as bounded residuals at declared sites.

One Tower ``PackedBank`` (state-conditioned top-2, or hybrid: expert 0 plus
the best routed expert) is shared by every site; each site has its own input
RMSNorm. Outside sparse training the routing is evaluated once per call and
reused by the accounting, and accounting is deferred by default: each call keeps
fresh tensors it already computed, and the statistics are tallied in call order
at the next synchronization (``usage``, ``flush``), a bounded number of calls
later at the latest. A site output is ``target + r`` with ``r = bank(norm(source))`` capped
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

import collections
import math

import torch
from torch import nn

from elpis_tower.components.experts import PackedBank

from .config import DIM, ExpertConfig


def _rms(x):
    return x.square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()


LIVE_RMS = 1e-6     # below this a target carries no signal; its contribution ratio is not defined
PENDING_LIMIT = 1024    # deferred records held before the oldest are tallied on the spot
DRAIN = 4               # records tallied per call once the limit is reached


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
        self.live = self.capped = 0                 # host tallies (CPU execution)
        self.contribution = self.entropy = 0.0
        self.selected = [0] * self.experts
        self.tallies = None                         # device tallies (accelerator execution)

    def record(self, ids, logits, target, residual, capped, *, size=None):
        """Tally one call. ``size`` is ``target``'s per-row RMS when already computed."""
        if size is None:
            size = target.float().square().mean(-1).sqrt()
        live = size > LIVE_RMS
        ratio = (residual.float().square().mean(-1).sqrt() / size.clamp_min(LIVE_RMS)).masked_fill(~live, 0.0)
        p = logits.float().softmax(-1)
        flat = ids.reshape(-1)
        entropy = -(p * p.clamp_min(1e-30).log()).sum()
        self.calls += 1
        self.rows += len(ids)
        if flat.device.type == 'cpu':
            # the same float32 sums, accumulated in double in call order, as the device tallies hold
            if len(ids) == 1:
                is_live = live.item()
                self.live += is_live
                self.capped += is_live and capped.reshape(-1).item()
                self.contribution += ratio.item()
            else:
                self.live += int(live.sum())
                self.capped += int((capped.reshape(-1) & live).sum())
                self.contribution += ratio.sum().item()
            self.entropy += entropy.item()
            for i in flat.tolist():
                self.selected[i] += 1
            return
        if self.tallies is None or self.tallies[0].device != flat.device:
            old = self.tallies or (torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.float64),
                                   torch.zeros(self.experts, dtype=torch.long))
            self.tallies = tuple(t.to(flat.device) for t in old)
        counts, sums, selections = self.tallies
        counts += torch.stack((live.sum(), (capped.reshape(-1) & live).sum()))
        sums += torch.stack((ratio.sum(), entropy)).double()
        selections.scatter_add_(0, flat, torch.ones_like(flat))

    def summary(self) -> dict:
        live, capped, contribution, entropy = self.live, self.capped, self.contribution, self.entropy
        selections = torch.tensor(self.selected, dtype=torch.long)
        if self.tallies is not None:
            counts, sums, chosen = (t.cpu() for t in self.tallies)
            (more_live, more_capped), (more_contribution, more_entropy) = counts.tolist(), sums.tolist()
            live, capped = live + more_live, capped + more_capped
            contribution, entropy = contribution + more_contribution, entropy + more_entropy
            selections = selections + chosen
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
        self.deferred = True                # tally at synchronization points, not on the byte path
        self.pending: collections.deque = collections.deque()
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
        out, route = self._bank(inputs)
        mean_square = flat.square().mean(-1, keepdim=True)
        scale = (self.config.cap * mean_square.clamp_min(1e-20).sqrt() / _rms(out)).clamp(max=1.0)
        residual = out * scale
        if self.instrument:
            if route is None:                       # sparse training: route again without its bookkeeping
                with torch.no_grad():
                    seen = inputs.detach()
                    route = self.bank.selection(seen)[0], self.bank.router(seen)
            ids, scores = route
            # fresh tensors only (the target itself may be a state buffer that is updated in place); what the
            # tally derives from them is derived when tallying
            energy = mean_square if flat.dtype == torch.float32 else flat.detach().float().square().mean(-1, True)
            record = (site, ids, scores, energy, residual, scale)
            if torch.is_grad_enabled():             # hold no autograd graph
                record = (site, ids, scores.detach(), energy.detach(), residual.detach(), scale.detach())
            if self.deferred and ids.device.type == 'cpu':
                self.pending.append(record)
                if len(self.pending) > PENDING_LIMIT:
                    self.flush(DRAIN)
            else:
                with torch.no_grad():
                    self._tally(record)
        return residual.reshape(target.shape)

    def _bank(self, x: torch.Tensor):
        """``bank(x)`` and, outside sparse training, the routing it used (``ids``, router ``scores``)."""
        bank = self.bank
        if bank.sparse_training:                    # its bookkeeping and casts stay the bank's own
            return bank(x), None
        scores = bank.router(x)
        if bank.hybrid:
            j = scores[:, 1:].argmax(-1, keepdim=True) + 1
            ids = torch.cat((torch.zeros_like(j), j), -1)
            values = scores.gather(-1, ids)
        else:
            values, ids = scores.topk(2, dim=-1, sorted=True)
        p = values.softmax(-1)
        if x.shape[0] == 1:
            i, j = ids[0].tolist()
            return p[0, 0] * bank.expert(x, i) + p[0, 1] * bank.expert(x, j), (ids, scores)
        if bank.grouped_dispatch:
            return bank(x), (ids, scores)
        y = torch.zeros_like(x)
        for i in ids.unique().tolist():
            row, slot = (ids == i).nonzero(as_tuple=True)
            y = y.index_add(0, row, bank.expert(x.index_select(0, row), i) * p[row, slot, None])
        return y, (ids, scores)

    def _tally(self, record) -> None:
        site, ids, scores, energy, residual, scale = record
        self.usage_by_site[site].record(ids, scores, None, residual, scale < 1.0, size=energy[:, 0].sqrt())

    def flush(self, count: int | None = None) -> None:
        """Tally deferred records, oldest first (all of them, or ``count``)."""
        with torch.no_grad():
            while self.pending and (count is None or count > 0):
                self._tally(self.pending.popleft())
                count = None if count is None else count - 1

    def apply(self, site: str, target: torch.Tensor, source: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.residual(site, target, source)
        return target if residual is None else target + residual

    # ------------------------------------------------------------ accounting
    def usage(self) -> dict:
        self.flush()
        return {site: stats.summary() for site, stats in self.usage_by_site.items()}

    def reset_usage(self) -> None:
        self.pending.clear()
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
