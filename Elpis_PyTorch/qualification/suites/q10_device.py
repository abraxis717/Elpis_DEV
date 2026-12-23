"""R10L: device placement contract of the swarm runtime and accelerator qualification.

The contract (``swarm.context``): context bytes and address directories stay on
the host; page keys, byte codes, address tables and banks, recurrent state and
parameters live on the model device. It is checked on the CPU always, and on
CUDA when a device exists (the RTX PRO 4000 Blackwell target). There the CPU
reference session is the oracle: the starting implementation cannot serve as an
on-device reference, because its resident reads mix host and device tensors.
Discrete outcomes must be equal; logits within ``CROSS_DEVICE_TOLERANCE``
(declared before any GPU run); batched and one-at-a-time GPU execution must be
equal (exactly when the device passes the row-exact self check). Without CUDA
every accelerator gate is BLOCKED.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

from q10_swarm import POLICIES, configs, context  # noqa: E402

SEED = 40001
CROSS_DEVICE_TOLERANCE = 1e-4     # max absolute logit difference, CUDA swarm against the CPU reference


def tower(config, device: str):
    from elpis_unified import UnifiedTower
    t = UnifiedTower(config).eval().requires_grad_(False)
    if t.experts is not None:
        with torch.no_grad():
            t.experts.bank.down.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(7))
    t.to(device)
    t.authority.capture()
    return t


def placement(suite, device: str):
    from elpis_unified.swarm.runtime import SwarmRuntime
    runtime = SwarmRuntime(tower(configs()['full'], device), _config(device))
    contexts = [context(1, 32), context(2, 32)]
    ids = runtime.create_many([dict(pages=c, prefix=c.reshape(-1)[:40]) for c in contexts])
    for policy in ('direct', 'adaptive', 'refined', 'recurrent'):
        kwargs = {'prefix': contexts[0][3, :24]} if policy in ('adaptive', 'refined') else {}
        runtime.run([runtime.act(ids[0], policy, **kwargs)])
    runtime.run([runtime.observe(i, bytes(range(32, 127))) for i in ids])
    runtime.drones[ids[1]].session.evict_oldest(2)
    runtime.run([runtime.act(i, 'recurrent') for i in ids])
    kind = torch.device(device).type
    wrong = []
    for i in ids:
        s = runtime.drones[i].session
        c, p = s.model.resident, s.resident_evidence.provider
        if hasattr(c, 'blocks'):              # segmented: every block and segment (cue directories are numpy)
            host = {'pages': [b.pages for b in c.blocks], 'appended cues': [b.cues for b in c.blocks
                                                                           if b.cues is not None]}
            resident = {'keys': [b.keys for b in c.blocks], 'bank': [g.bank for g in s.resident_evidence.segments]}
        else:
            host = {'pages': [c.pages], 'cues': [c.cues], 'order': [c.order]}
            resident = {'keys': [c.keys], 'bank': [p.bank]}
        model = {**resident, 'codes': [c.codes], 'ids': [p.ids], 'table': [p.table], 'hidden': [s._h],
                 'cells': [s._s.cells[0]], 'tails': [s._s.tails[0]], 'history': [s._s.history]}
        wrong += [f'drone {i} {n} on {t.device}' for n, ts in host.items() for t in ts if t.device.type != 'cpu']
        wrong += [f'drone {i} {n} on {t.device}' for n, ts in model.items() for t in ts if t.device.type != kind]
        inventory = {n: {'side': side, 'device': str(ts[0].device), 'dtype': str(ts[0].dtype),
                         'shape': list(ts[0].shape), 'tensors': len(ts)}
                     for side, group in (('host', host), ('model', model)) for n, ts in group.items() if ts}
    inventory.update({n: {'side': 'host', 'kind': what} for n, what in (
        ('pending_cues, pending_pages', 'python ints'), ('tail bytes, recent bytes', 'bytearray'),
        ('evidence trigram index', 'numpy'), ('evidence query bytes', 'int64 tensor built per recurrence'))})
    inventory.update({n: {'side': 'model', 'kind': what} for n, what in (
        ('parameters and buffers', 'shared by every drone'), ('kernel graphs', 'per weight generation'))})
    suite.metric(f'{kind}/placement_inventory', inventory)
    suite.check(not wrong, f'{kind}: every tensor is on the side the contract assigns it', wrong=wrong[:8])
    runtime.close()


def _config(device: str):
    """Exact kernels where the device passes the row-exact self check, plain batched kernels otherwise."""
    from elpis_unified.swarm.exact import self_check
    from elpis_unified.swarm.runtime import RuntimeConfig
    exact = self_check(torch.float32, device)['ok']
    return RuntimeConfig(exact=exact, graph='auto')


def _script(drone: int, steps: int) -> list:
    return [(POLICIES[(i + drone) % len(POLICIES)], (i * 7 + drone) % 32, 32 + (i * 13 + drone) % 90)
            for i in range(steps)]


def _play(runtime, ids, contexts, scripts, *, one_at_a_time: bool = False) -> list:
    logs = [[] for _ in ids]
    for step in range(len(scripts[0])):
        waiting = []
        for k, ident in enumerate(ids):
            policy, page, byte = scripts[k][step]
            kwargs = {'prefix': contexts[k][page, :24]} if policy in ('refined', 'adaptive') else {}
            request = runtime.act(ident, policy, byte=byte, **kwargs)
            if one_at_a_time:
                runtime.run([request])
            waiting.append((k, request))
        runtime.run([r for _, r in waiting])
        for k, r in waiting:
            chosen, logits, route = r.result()
            session = runtime.drones[ids[k]].session
            logs[k].append((chosen, route, session.last_evidence_path, logits.cpu()))
    return logs


def cuda_conservation(suite, drones: int = 6, steps: int = 40):
    from elpis_unified.session import TowerSession
    from elpis_unified.swarm.runtime import SwarmRuntime
    for name in ('core', 'full', 'experts'):
        config = configs()[name]
        contexts = [context(100 + k % 3, 32) for k in range(drones)]
        prefixes = [c.reshape(-1)[:40] for c in contexts]
        scripts = [_script(k, steps) for k in range(drones)]
        expected = []
        for k in range(drones):
            session = TowerSession(tower(config, 'cpu'))
            session.admit_initial(contexts[k], prefixes[k])
            log = []
            for policy, page, byte in scripts[k]:
                if policy == 'recurrent' and session.model.evidence is None:
                    policy = 'direct'
                kwargs = {'prefix': contexts[k][page, :24]} if policy in ('refined', 'adaptive') else {}
                ticket, logits, report = session.hypothesize(policy, **kwargs)
                session.commit(ticket, torch.tensor([[byte]]))
                log.append((byte, report['route'], getattr(session, 'last_evidence_path', None), logits))
            expected.append(log)
        cuda_scripts = scripts
        if config.evidence is None:
            cuda_scripts = [[('direct' if p == 'recurrent' else p, a, b) for p, a, b in s] for s in scripts]
        results = {}
        for label, one in (('batched', False), ('one-at-a-time', True)):
            runtime = SwarmRuntime(tower(config, 'cuda'), _config('cuda'))
            ids = runtime.create_many([dict(pages=c, prefix=x) for c, x in zip(contexts, prefixes)])
            results[label] = _play(runtime, ids, contexts, cuda_scripts, one_at_a_time=one)
            runtime.close()
        discrete = [(k, i) for k in range(drones) for i, (a, b) in enumerate(zip(expected[k], results['batched'][k]))
                    if a[:3] != b[:3]]
        error = max(float((a[3] - b[3]).abs().max()) for k in range(drones)
                    for a, b in zip(expected[k], results['batched'][k]))
        suite.metric(f'{name}/cuda_vs_cpu_max_logit_error', error)
        suite.check(not discrete and error <= CROSS_DEVICE_TOLERANCE,
                    f'{name}: CUDA swarm equals the CPU reference (discrete exact, logits within tolerance)',
                    error=error, discrete=discrete[:4])
        exact = _config('cuda').exact
        composition = max(float((a[3] - b[3]).abs().max()) for k in range(drones)
                          for a, b in zip(results['batched'][k], results['one-at-a-time'][k]))
        same = all(a[:3] == b[:3] for k in range(drones)
                   for a, b in zip(results['batched'][k], results['one-at-a-time'][k]))
        suite.check(same and composition <= (0.0 if exact else CROSS_DEVICE_TOLERANCE),
                    f'{name}: batched and one-at-a-time CUDA execution agree', exact_mode=exact, error=composition)


def cuda_performance(suite):
    from elpis_unified.swarm.runtime import SwarmRuntime
    runtime = SwarmRuntime(tower(configs()['core'], 'cuda'), _config('cuda'))
    ctx = context(3, 32)
    torch.cuda.reset_peak_memory_stats()
    for n in (1, 16, 256):
        ids = runtime.create_many([dict(pages=ctx, prefix=ctx.reshape(-1)[:64])] * n)
        for _ in range(5):
            runtime.run([runtime.act(i) for i in ids])
        torch.cuda.synchronize()
        samples = []
        for _ in range(200 if n == 1 else 30):
            start = time.perf_counter()
            runtime.run([runtime.act(i) for i in ids])
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
        samples.sort()
        suite.metric(f'cuda/n{n}_round_p50_us', round(samples[len(samples) // 2] * 1e6, 1))
        suite.metric(f'cuda/n{n}_round_p99_us', round(samples[int(len(samples) * 0.99)] * 1e6, 1))
        for i in ids:
            runtime.retire(i)
    suite.metric('cuda/peak_allocated_bytes', torch.cuda.max_memory_allocated())
    suite.metric('cuda/device', torch.cuda.get_device_name())
    suite.check(True, 'CUDA latency and peak memory recorded (no target asserted)')


def main() -> int:
    suite = Suite('q10_device', 'R10', seed=SEED)
    torch.manual_seed(SEED)
    placement(suite, 'cpu')
    if torch.cuda.is_available():
        placement(suite, 'cuda')
        cuda_conservation(suite)
        cuda_performance(suite)
    else:
        for gate in ('cuda_placement', 'cuda_conservation', 'cuda_batch_composition', 'cuda_latency_and_memory'):
            suite.block(gate, 'no CUDA device on this host (target: RTX PRO 4000 Blackwell 24 GB)')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
