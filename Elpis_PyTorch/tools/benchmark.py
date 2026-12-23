#!/usr/bin/env python3
"""Per-component and end-to-end CPU latency and memory profile of the unified tower.

    python -B tools/benchmark.py                                # -> evidence/R8/profile.json
    python -B tools/benchmark.py --iterations 30 --out /tmp/p.json

Wall clock on this host only: CPU results qualify no accelerator. Every section
runs real tower code; ``reference_retrieve_sequence`` and ``ReferenceSiteUsage``
keep the pre-optimization retrieval loop and expert accounting so before/after
stays reproducible.
"""
from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import resource
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001


def quantiles(samples: list) -> dict:
    ordered = sorted(samples)
    at = lambda p: ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))]   # noqa: E731
    return {'n': len(ordered), 'p50_us': round(at(.5), 2), 'p95_us': round(at(.95), 2), 'p99_us': round(at(.99), 2),
            'mean_us': round(sum(ordered) / len(ordered), 2), 'min_us': round(ordered[0], 2)}


def timed(fn, n: int, *, setup=None, teardown=None, warmup=None) -> dict:
    """``fn`` (given ``setup()``'s value when a setup is supplied) over ``n`` samples after a warm-up."""
    warmup = max(2, n // 10) if warmup is None else warmup
    samples = []
    for i in range(warmup + n):
        arg = None if setup is None else setup()
        start = time.perf_counter_ns()
        fn() if setup is None else fn(arg)
        end = time.perf_counter_ns()
        if teardown is not None:
            teardown(arg)
        if i >= warmup:
            samples.append((end - start) / 1e3)
    return quantiles(samples)


def sealed(config):
    from elpis_unified import UnifiedTower
    tower = UnifiedTower(config).eval().requires_grad_(False)
    tower.authority.capture()
    return tower


def corpus(pages: int):
    import torch
    g = torch.Generator().manual_seed(SEED)
    return torch.randint(32, 127, (pages, 32), dtype=torch.uint8, generator=g)


def reference_retrieve_sequence(tower, h, pages):
    """The per-row retrieval loop that preceded batched page encoding (kept for comparison)."""
    import torch
    batch, length, dim = h.shape
    if pages.ndim == 2:
        code, gs, ls = tower.retrieve(h.reshape(-1, dim), tower.hierarchy(pages))
    else:
        parts = [tower.retrieve(h[b], tower.hierarchy(pages[b])) for b in range(batch)]
        code, gs, ls = (torch.cat([p[i] for p in parts], 0) for i in range(3))
    return code.reshape(batch, length, dim), gs.reshape(batch, length, 4), ls.reshape(batch, length, 4, 4)


class ReferenceSiteUsage:
    """The expert accounting that converted every statistic on the host per call (kept for comparison)."""

    def __init__(self, experts: int):
        import torch
        self.experts, self.calls, self.rows, self.live, self.capped = experts, 0, 0, 0, 0
        self.entropy = self.contribution = 0.0
        self.selections = torch.zeros(experts, dtype=torch.long)

    def record(self, ids, logits, target, residual, capped, *, size=None):
        import torch

        from elpis_unified.experts import LIVE_RMS
        size = target.float().square().mean(-1).sqrt() if size is None else size
        live = size > LIVE_RMS
        self.live += int(live.sum())
        self.contribution += float((residual.float().square().mean(-1).sqrt()[live] / size[live]).sum())
        self.capped += int(capped.reshape(-1)[live].sum())
        self.calls += 1
        self.rows += len(ids)
        self.selections += torch.bincount(ids.flatten().cpu(), minlength=self.experts)
        p = logits.float().softmax(-1)
        self.entropy += float(-(p * p.clamp_min(1e-30).log()).sum())


# ----------------------------------------------------------------- sections
def admission(n: int) -> dict:
    from elpis_unified import EvidenceRefinerConfig, TowerConfig
    from elpis_unified.session import TowerSession
    out = {}
    for label, config in (('core', TowerConfig()), ('with_evidence', TowerConfig(evidence=EvidenceRefinerConfig()))):
        tower = sealed(config)
        for pages in (16, 128, 512):
            resident = corpus(pages)
            prefix = resident.reshape(-1)[:64]
            for suffix, batched in (('', False), ('/batched', True)):
                out[f'{label}/pages{pages}{suffix}'] = timed(
                    lambda s: s.admit_initial(resident, prefix), max(5, n // 20),
                    setup=lambda: TowerSession(tower, batched_admission=batched),
                    teardown=lambda s: s.retire(), warmup=1)
    return out


def session_with_corpus(tower, pages: int = 128, specialized: bool = False):
    """An admitted session plus the teacher stream (resident bytes following the prefix)."""
    from elpis_unified.session import TowerSession
    resident = corpus(pages)
    stream = resident.reshape(-1).tolist()
    session = TowerSession(tower, specialized=specialized)
    session.admit_initial(resident, resident.reshape(-1)[:64])
    return session, iter(stream[64:] * 50)


def byte_actions(n: int) -> dict:
    import torch

    from elpis_unified import EvidenceRefinerConfig, ExpertConfig, TowerConfig
    from elpis_unified.config import EXPERT_SITES
    out = {}

    def action(session, stream, policy, **kwargs):
        ticket, _, report = session.hypothesize(policy, **kwargs)
        session.commit(ticket, torch.tensor([[next(stream)]]))
        return report

    configs = [('core_canonical', TowerConfig(), False), ('core_specialized', TowerConfig(), True),
               ('full_canonical', TowerConfig.full(), False),
               ('experts_all_sites', TowerConfig(experts=ExpertConfig(sites=EXPERT_SITES)), False)]
    for label, config, specialized in configs:
        tower = sealed(config)
        if specialized:
            tower.install_inference_plan()
        session, stream = session_with_corpus(tower, specialized=specialized)
        out[f'{label}/direct'] = timed(lambda: action(session, stream, 'direct'), n)
        session.retire()
    tower = sealed(TowerConfig(evidence=EvidenceRefinerConfig()))
    session, stream = session_with_corpus(tower)
    for _ in range(24):
        action(session, stream, 'direct')
    query = corpus(128)[9, :24]                         # a resident page prefix, so the cue is present
    routes = []
    out['evidence/refined'] = timed(lambda: routes.append(action(session, stream, 'refined', prefix=query)['route']),
                                    n)
    out['evidence/refined']['routes'] = {r: routes.count(r) for r in set(routes)}
    out['evidence/recurrent'] = timed(lambda: action(session, stream, 'recurrent'), max(10, n // 4))
    # commitment alone, and hypothesis alone
    commits = []

    def commit_only():
        ticket, _, _ = session.hypothesize('direct')
        byte = torch.tensor([[next(stream)]])
        start = time.perf_counter_ns()
        session.commit(ticket, byte)
        commits.append((time.perf_counter_ns() - start) / 1e3)
    for _ in range(n):
        commit_only()
    out['commitment_only'] = quantiles(commits)
    out['observe_resident_retrieval'] = timed(lambda: session.observe(query), n)
    session.retire()
    session, stream = session_with_corpus(tower)
    chunk = corpus(2).reshape(-1).tolist()
    out['observe_external_64_bytes'] = timed(lambda: session.observe_external(bytes(chunk)), max(10, n // 4))
    session.retire()
    return out


def components(n: int) -> dict:
    import torch

    from elpis_unified import ExpertConfig, TowerConfig
    from elpis_unified.temporal import TemporalChannel, TemporalLane
    out = {}
    tower = sealed(TowerConfig())
    tower.install_inference_plan()
    byte = torch.tensor([[65]])
    state = tower.new_state(1)
    with torch.no_grad():
        for _ in range(32):
            tower.encode_bytes(byte, state)
        h = tower.encode_bytes(byte, state)[:, -1]
        z = tower.latent(h)
        out['ersa_eager_byte'] = timed(lambda: tower.encode_bytes(byte, state), n)
        out['ersa_traced_byte'] = timed(lambda: tower.encode_byte(byte, state), n)
        out['apra_latent'] = timed(lambda: tower.latent(h), n)
        code = torch.zeros_like(h)
        out['apra_refined_with_evidence'] = timed(lambda: tower.refined_logits(h, code), n)
        out['decode_eager'] = timed(lambda: tower.core.read(z), n)
        out['decode_traced'] = timed(lambda: tower.plan.read(z), n)
        out['geometric_conditioning'] = timed(lambda: tower.condition(state, torch.tensor([0.5])), n)

        experts = sealed(TowerConfig(experts=ExpertConfig(sites=('decode',))))
        with torch.no_grad():
            experts.experts.bank.down.normal_(0, 0.02, generator=torch.Generator().manual_seed(1))
        out['expert_routing_instrumented'] = timed(lambda: experts.experts.residual('decode', h), n)
        current = experts.experts.usage_by_site['decode']
        experts.experts.usage_by_site['decode'] = ReferenceSiteUsage(current.experts)
        out['expert_routing_instrumented/before'] = timed(lambda: experts.experts.residual('decode', h), n)
        experts.experts.usage_by_site['decode'] = current
        experts.experts.instrument = False
        out['expert_routing'] = timed(lambda: experts.experts.residual('decode', h), n)
        rows = torch.randn(128, 128, generator=torch.Generator().manual_seed(SEED))
        bank = experts.experts.bank
        for label, grouped in (('per_expert', False), ('grouped', True)):
            bank.grouped_dispatch = grouped
            out[f'expert_dispatch_128_rows/{label}'] = timed(lambda: bank(rows), n)
        bank.grouped_dispatch = False

    g = torch.Generator().manual_seed(SEED)
    history = torch.randn(512, generator=g)
    values = iter(torch.randn(10 * n + 2000, generator=g).tolist())
    channel = TemporalChannel(history)
    out['temporal_update_sync'] = timed(lambda: channel.observe(next(values)), n)
    forecaster = TemporalChannel(history, forecaster=lambda window: torch.stack([window[-16:] - 0.1, window[-16:],
                                                                                 window[-16:] + 0.1], 1))
    out['temporal_update_with_forecast_slot'] = timed(lambda: forecaster.observe(next(values)), n)
    lane = TemporalLane(TemporalChannel(history), capacity=4096)
    out['temporal_submit_nonblocking'] = timed(lambda: lane.submit(next(values)), n)
    lane.drain()
    lane.close()
    return out


def training(n: int) -> dict:
    import torch

    from elpis_unified import EvidenceRefinerConfig, TowerConfig, UnifiedTower, assays
    from elpis_unified.training import Trainer, TrainingConfig, deterministic_algorithms
    out = {}
    samples = max(3, n // 40)
    for task in assays.TASKS:                       # a fresh trainer per task: independent of task order
        torch.manual_seed(SEED)
        trainer = Trainer(UnifiedTower(TowerConfig(seed=SEED, evidence=EvidenceRefinerConfig())),
                          TrainingConfig(tbptt=assays.TBPTT))
        batch = assays.training_batch(task, SEED, 0)

        def forward():
            with deterministic_algorithms(True):
                trainer._run(batch, None, trainer._new_metrics())
        out[f'{task}/forward'] = timed(forward, samples, warmup=1)
        out[f'{task}/forward_backward'] = timed(lambda: trainer.backward([batch]), samples, warmup=1)
        out[f'{task}/step'] = timed(lambda: trainer.step([batch]), samples, warmup=1)
    return out


def gradient_agreement(dtype) -> dict:
    """Outputs and gradients of the batched retrieval path against the per-row reference."""
    import torch

    from elpis_unified import TowerConfig, UnifiedTower, assays
    torch.manual_seed(SEED)
    tower = UnifiedTower(TowerConfig(seed=SEED))
    if dtype != torch.float32:
        tower.move(dtype=dtype)
    batch = assays.training_batch('retrieval', SEED, 0)
    h = torch.randn(8, 16, 128, generator=torch.Generator().manual_seed(SEED)).to(dtype)
    outputs, gradients = {}, {}
    for name, fn in (('before', reference_retrieve_sequence), ('after', type(tower).retrieve_sequence)):
        tower.zero_grad(set_to_none=True)
        leaf = h.clone().requires_grad_(True)
        code, gs, ls = fn(tower, leaf, batch.pages)
        (code.square().sum() + gs.sum() + ls.square().sum()).backward()
        outputs[name] = [code.detach(), gs.detach(), ls.detach()]
        gradients[name] = [leaf.grad] + [p.grad.to_dense() if p.grad.is_sparse else p.grad
                                         for p in tower.harp.parameters() if p.grad is not None]
    assert len(gradients['before']) == len(gradients['after'])
    return {'gradients_compared': len(gradients['before']),
            'max_abs_output_difference': max(float((a - b).abs().max())
                                             for a, b in zip(outputs['before'], outputs['after'])),
            'max_relative_gradient_difference': max(float((a - b).abs().max() / a.abs().max().clamp_min(1e-30))
                                                    for a, b in zip(gradients['before'], gradients['after']))}


def retrieval_optimization(n: int) -> dict:
    """Before (per-row loop) and after for the training retrieval path, with numerical agreement."""
    import torch

    from elpis_unified import TowerConfig, UnifiedTower, assays
    from elpis_unified.training import Trainer, TrainingConfig
    out = {'float32': gradient_agreement(torch.float32), 'float64': gradient_agreement(torch.float64)}
    torch.manual_seed(SEED)
    tower = UnifiedTower(TowerConfig(seed=SEED))
    batch = assays.training_batch('retrieval', SEED, 0)
    h = torch.randn(8, 16, 128, generator=torch.Generator().manual_seed(SEED))
    with torch.no_grad():
        out['retrieve_sequence/before'] = timed(lambda: reference_retrieve_sequence(tower, h, batch.pages), n)
        out['retrieve_sequence/after'] = timed(lambda: tower.retrieve_sequence(h, batch.pages), n)
    trainer = Trainer(tower, TrainingConfig(tbptt=assays.TBPTT))
    samples = max(5, n // 20)
    tower.retrieve_sequence = types.MethodType(reference_retrieve_sequence, tower)
    out['training_step_retrieval/before'] = timed(lambda: trainer.step([batch]), samples, warmup=1)
    del tower.retrieve_sequence
    out['training_step_retrieval/after'] = timed(lambda: trainer.step([batch]), samples, warmup=1)
    return out


SERVING_PROBE = """
import json, resource, sys
sys.path.insert(0, sys.argv[1])
import torch
torch.set_num_threads(int(sys.argv[2]))
page = resource.getpagesize()
def rss():
    with open('/proc/self/statm') as f:
        current = int(f.read().split()[1]) * page
    return {'current': current, 'peak': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
out = {'after_torch_import': rss()}
import benchmark
from elpis_unified import EvidenceRefinerConfig, TowerConfig
tower = benchmark.sealed(TowerConfig(evidence=EvidenceRefinerConfig()))
out['after_tower'] = rss()
session, stream = benchmark.session_with_corpus(tower, pages=512)
for policy in ('direct',) * 64 + ('recurrent',) * 4:
    ticket, _, _ = session.hypothesize(policy)
    session.commit(ticket, torch.tensor([[next(stream)]]))
out['after_serving'] = rss()
print(json.dumps(out))
"""


def memory() -> dict:
    """Bytes held by parameters, state, resident context and optimizer; RSS of a serving-only process."""
    import subprocess

    import torch

    from elpis_unified import EvidenceRefinerConfig, ExpertConfig, TowerConfig, UnifiedTower, assays
    from elpis_unified.config import EXPERT_SITES
    from elpis_unified.training import Trainer, TrainingConfig
    size = lambda tensors: sum(t.numel() * t.element_size() for t in tensors)   # noqa: E731
    out = {}
    for label, config in (('core', TowerConfig()), ('full', TowerConfig.full()),
                          ('full_with_experts', TowerConfig.full(experts=ExpertConfig(sites=EXPERT_SITES)))):
        tower = UnifiedTower(config)
        out[f'parameter_bytes/{label}'] = size(tower.parameters())
        out[f'buffer_bytes/{label}'] = size(tower.buffers())
    tower = sealed(TowerConfig(evidence=EvidenceRefinerConfig()))
    for pages in (128, 512):
        session, stream = session_with_corpus(tower, pages=pages)
        out[f'session_state_bytes/pages{pages}'] = session.state_bytes()
        out[f'resident_carrier_bytes/pages{pages}'] = tower.resident.note()['buffer_bytes']
        session.retire()
    torch.manual_seed(SEED)
    trainer = Trainer(UnifiedTower(TowerConfig(seed=SEED, evidence=EvidenceRefinerConfig())),
                      TrainingConfig(tbptt=assays.TBPTT))
    trainer.step([assays.training_batch('evidence', SEED, 0)])
    out['optimizer_state_bytes'] = trainer.memory_report()['optimizer_state_bytes']
    probe = subprocess.run([sys.executable, '-B', '-c', SERVING_PROBE, str(ROOT / 'tools'),
                            str(torch.get_num_threads())], capture_output=True, text=True, check=True)
    out['serving_process_rss'] = json.loads(probe.stdout.strip().splitlines()[-1])
    return out


def dominant_costs() -> dict:
    """Operator self-time (torch profiler) and Python hot spots (cProfile) of the direct byte path."""
    import torch

    from elpis_unified import TowerConfig
    tower = sealed(TowerConfig())
    session, stream = session_with_corpus(tower)

    def run(count):
        for _ in range(count):
            ticket, _, _ = session.hypothesize('direct')
            session.commit(ticket, torch.tensor([[next(stream)]]))
    run(10)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        start = time.perf_counter()
        run(100)
        wall = (time.perf_counter() - start) * 1e6
    events = profile.key_averages()
    total = sum(e.self_cpu_time_total for e in events)
    top = sorted(events, key=lambda e: -e.self_cpu_time_total)[:8]
    python = cProfile.Profile()
    python.enable()
    run(100)
    python.disable()
    stats = pstats.Stats(python)
    rows = sorted(((v[2], k) for k, v in stats.stats.items()), reverse=True)[:8]
    session.retire()
    return {'bytes_profiled': 100, 'torch_ops_fraction_of_wall_under_profiler': round(total / wall, 3),
            'top_torch_ops_self_us_per_byte': {e.key: round(e.self_cpu_time_total / 100, 1) for e in top},
            'top_functions_self_ms_per_100_bytes': {f'{Path(k[0]).name}:{k[1]}:{k[2]}': round(t * 1e3, 2)
                                                    for t, k in rows}}


def profile(iterations: int, sections=None) -> dict:
    import torch
    registry = {'admission': lambda: admission(iterations), 'byte_actions': lambda: byte_actions(iterations),
                'components': lambda: components(iterations), 'training': lambda: training(iterations),
                'retrieval_optimization': lambda: retrieval_optimization(iterations),
                'memory': memory, 'dominant_costs': dominant_costs}
    out = {'environment': {'device': 'cpu', 'cuda': 'NOT_EXECUTED (no GPU)', 'threads': torch.get_num_threads(),
                           'torch': torch.__version__, 'machine': __import__('platform').machine()},
           'iterations': iterations}
    for name, section in registry.items():
        if sections is None or name in sections:
            started = time.monotonic()
            out[name] = section()
            print(f'{name}: done in {time.monotonic() - started:.1f}s', flush=True)
    out['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--threads', type=int, default=None)
    parser.add_argument('--sections', default=None, help='comma-separated subset')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R8' / 'profile.json'))
    args = parser.parse_args(argv)
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    result = profile(args.iterations, None if args.sections is None else set(args.sections.split(',')))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + '\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
