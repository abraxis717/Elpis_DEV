#!/usr/bin/env python3
"""R11F: expert routing reuse and deferred accounting against the R10 substrate.

The reference is the R10 ``ExpertSubstrate.residual`` and ``SiteUsage.record``
(kept here verbatim): outputs and, after synchronization, every accounting total
must be equal bit for bit.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

SEED = 40001
LIVE_RMS = 1e-6


class R10Usage:
    def __init__(self, experts: int):
        self.experts, self.calls, self.rows, self.tallies = experts, 0, 0, None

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

    def totals(self) -> dict:
        counts, sums, selections = self.tallies
        return {'calls': self.calls, 'rows': self.rows, 'live': int(counts[0]), 'capped': int(counts[1]),
                'contribution': float(sums[0]), 'entropy': float(sums[1]), 'selections': selections.tolist()}


def r10_residual(substrate, usage, site, target, source=None):
    """R10 ``ExpertSubstrate.residual`` with its accounting into ``usage``."""
    flat = target.reshape(-1, 128)
    origin = flat if source is None else source.reshape(-1, 128)
    inputs = substrate.norms[site](origin)
    out = substrate.bank(inputs)
    rms = lambda x: x.square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()      # noqa: E731
    scale = (substrate.config.cap * rms(flat) / rms(out)).clamp(max=1.0)
    residual = out * scale
    with torch.no_grad():
        seen = inputs.detach()
        ids, _ = substrate.bank.selection(seen)
        usage[site].record(ids, substrate.bank.router(seen), flat.detach(), residual.detach(), scale.detach() < 1.0)
    return residual.reshape(target.shape)


def totals(stats) -> dict:
    return {'calls': stats.calls, 'rows': stats.rows, 'live': stats.live, 'capped': stats.capped,
            'contribution': stats.contribution, 'entropy': stats.entropy, 'selections': list(stats.selected)}


def substrate(routing: str):
    from elpis_unified.config import EXPERT_SITES, ExpertConfig
    from elpis_unified.experts import ExpertSubstrate
    s = ExpertSubstrate(ExpertConfig(sites=EXPERT_SITES, routing=routing))
    s.reset_from_seed(SEED)
    g = torch.Generator().manual_seed(SEED + 1)
    with torch.no_grad():                                 # non-zero outputs, some of them above the cap
        s.bank.down.normal_(0.0, 0.05, generator=g)
    return s.eval().requires_grad_(False)


def inputs(rows: int, g: torch.Generator):
    target = torch.randn(rows, 128, generator=g) * (10.0 ** float(torch.randint(-2, 2, (1,), generator=g)))
    if rows > 1 or torch.rand(1, generator=g) < 0.1:
        target[0] = 0                                       # a zero target: not live
    source = torch.randn(rows, 128, generator=g) if torch.rand(1, generator=g) < 0.3 else None
    return target, source


def equality(suite, routing: str, *, exact_mode: bool):
    from elpis_unified.config import EXPERT_SITES
    from elpis_unified.swarm.exact import RowExact
    s = substrate(routing)
    reference = {site: R10Usage(s.config.experts) for site in EXPERT_SITES}
    g = torch.Generator().manual_seed(SEED + (7 if exact_mode else 3))
    outputs = True
    calls = 0
    for trial in range(300):
        rows = 1 if trial % 3 else int(torch.randint(2, 40, (1,), generator=g))
        site = EXPERT_SITES[trial % len(EXPERT_SITES)]
        target, source = inputs(rows, g)
        with torch.no_grad():
            if exact_mode and rows > 1:
                with RowExact():
                    a = s.residual(site, target, source)
                    b = r10_residual(s, reference, site, target, source)
            else:
                a = s.residual(site, target, source)
                b = r10_residual(s, reference, site, target, source)
        outputs &= torch.equal(a, b)
        calls += 1
    pending = len(s.pending)
    usage = s.usage()
    mode = 'row-exact' if exact_mode else 'plain'
    suite.check(outputs, f'{routing}/{mode}: residuals equal the R10 substrate bit for bit', calls=calls)
    mismatched = {site: (totals(s.usage_by_site[site]), reference[site].totals()) for site in EXPERT_SITES
                  if totals(s.usage_by_site[site]) != reference[site].totals()}
    suite.check(not mismatched and not s.pending and pending > 0,
                f'{routing}/{mode}: deferred totals equal the R10 accounting exactly after synchronization',
                pending_before_sync=pending, mismatched=mismatched)
    suite.check(usage['orient']['calls'] == reference['orient'].calls, f'{routing}/{mode}: usage() synchronizes')


def bounded_and_modes(suite):
    """The pending records are bounded; immediate mode, instrumentation off and training agree too."""
    from elpis_unified import experts as module
    s = substrate('top2')
    g = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for _ in range(module.PENDING_LIMIT + 500):
            s.residual('decode', torch.randn(1, 128, generator=g))
    suite.check(len(s.pending) <= module.PENDING_LIMIT, 'pending records stay bounded', pending=len(s.pending))
    s.reset_usage()
    suite.check(not s.pending and s.usage()['decode']['calls'] == 0, 'reset discards pending records')

    deferred, immediate = substrate('hybrid'), substrate('hybrid')
    immediate.deferred = False
    g1, g2 = torch.Generator().manual_seed(SEED + 2), torch.Generator().manual_seed(SEED + 2)
    with torch.no_grad():
        for _ in range(64):
            deferred.residual('orient', torch.randn(1, 128, generator=g1))
            immediate.residual('orient', torch.randn(1, 128, generator=g2))
    deferred.flush()
    suite.check(totals(deferred.usage_by_site['orient']) == totals(immediate.usage_by_site['orient'])
                and not immediate.pending, 'immediate and deferred accounting give identical totals')

    s = substrate('top2')
    reference = {'apra': None}
    s.train().requires_grad_(True)
    s.bank.enable_sparse_training()
    t = substrate('top2')
    t.train().requires_grad_(True)
    t.bank.enable_sparse_training()
    x = torch.randn(9, 128, generator=torch.Generator().manual_seed(SEED + 3))
    reference = {'decide': R10Usage(8)}
    s.bank.begin()
    t.bank.begin()
    a = s.residual('decide', x.clone().requires_grad_(True))
    b = r10_residual(t, reference, 'decide', x.clone().requires_grad_(True))
    a.square().sum().backward()
    b.square().sum().backward()
    grads = s.bank.leaves.keys() == t.bank.leaves.keys() and all(
        torch.equal(x.grad, y.grad) for i in s.bank.leaves for x, y in zip(s.bank.leaves[i], t.bank.leaves[i]))
    router = torch.equal(s.bank.router.weight.grad, t.bank.router.weight.grad)
    s.flush()
    suite.check(torch.equal(a, b) and grads and router
                and totals(s.usage_by_site['decide']) == reference['decide'].totals(),
                'sparse training: output, expert and router gradients and totals equal the R10 substrate')
    s.bank.release()
    t.bank.release()


def main() -> int:
    suite = Suite('q11_experts', 'R11', seed=SEED)
    torch.manual_seed(SEED)
    for routing in ('top2', 'hybrid'):
        equality(suite, routing, exact_mode=False)
        equality(suite, routing, exact_mode=True)
    bounded_and_modes(suite)
    suite.metric('pending_limit', 1024)
    suite.note('accounting totals are compared after usage()/flush(); floating sums accumulate in call order')
    _ = math
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
