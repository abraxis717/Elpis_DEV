#!/usr/bin/env python3
"""R14K: hardware qualification entry point for explicit memory.

    python -B qualification/suites/q14_device.py

On the CPU the suite checks that every tensor the relational code creates during serving, swarm serving and the
hard forward path follows the tower's device, that protected and byte-driven columns stay untouched, that batched
operator calls equal single calls, and it records operator latencies. Where a CUDA device exists, the same
serving, forward, control and batching checks run on it against the CPU reference within a tolerance (bit equality
across devices is not expected). Without one, every accelerator gate is BLOCKED and no accelerator property is
claimed. Training on an accelerator is not covered.
"""
from __future__ import annotations

import collections
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()
TOLERANCE = 1e-3
GATES = ('cuda_placement', 'cuda_forward_parity', 'cuda_serving_parity', 'cuda_memory_control_parity',
         'cuda_protected_columns', 'cuda_batched_operator', 'cuda_operator_latency', 'blackwell_24gb_qualification')
#: tensors that are host data by design: the resident carrier's cue bytes, matched against its host-side index
HOST_DATA = ('_cue',)
CONFIGS = (('partition', {}), ('augment', {'policy': 'augment'}), ('override', {'policy': 'override'}),
           ('dense', {'addressing': 'dense', 'temporal': 'displaced'}))


def audit_mode():
    """A function mode that records tensor factory calls in the relational code that name no device."""
    import torch
    from torch.overrides import TorchFunctionMode
    factories = {torch.zeros, torch.ones, torch.full, torch.tensor, torch.as_tensor, torch.arange, torch.rand,
                 torch.randn, torch.randint, torch.eye, torch.empty, torch.linspace}

    class Audit(TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.missing: collections.Counter = collections.Counter()
            self.seen = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func in factories:
                frame = sys._getframe(1)
                path = frame.f_code.co_filename
                if '/elpis_unified/relational/' in path:
                    self.seen += 1
                    if kwargs.get('device') is None and frame.f_code.co_name not in HOST_DATA:
                        self.missing[f'{Path(path).name}:{frame.f_lineno} {func.__name__}'] += 1
            return func(*args, **kwargs)

    return Audit()


def make(torch, device: str, memory: dict, seed: int = 40001):
    """A tower with a busy memory controller (every operation path is taken), sealed on ``device``."""
    import q14_memory_contracts as q
    tower = q.busy(torch, q.make_tower(torch, seed, **memory))
    tower.to(device)
    tower.seal_inference()
    return tower


def episode(torch, device: str, row: int = 3, length: int = 36):
    """One row of a mixed memory episode, its tensors on ``device`` (bytes stay where serving expects them)."""
    import dataclasses

    from elpis_unified.relational import fixtures14 as f14
    ep = f14.heldout('memory_mixed', 40001)[0]
    sliced = {f.name: getattr(ep, f.name) for f in dataclasses.fields(ep)}
    for name in ('x', 'y', 'mask', 'kind', 'hops', 'write_o', 'write_e', 'gold', 'horizon'):
        sliced[name] = sliced[name][row:row + 1, :length].to(device)
    sliced['pages'] = ep.pages[row:row + 1].to(device)
    sliced['ops'] = {k: v[row:row + 1, :length].to(device) for k, v in ep.ops.items()}
    return type(ep)(**sliced), ep.pages[row], ep.x[row, :length]


def serve(torch, tower, pages, stream, positions=range(8, 36)) -> dict:
    """Serving decisions, controller outputs and final state of one session over ``stream``."""
    from elpis_unified.relational.memory_session import MemorySession
    session = MemorySession(tower)
    session.admit_initial(pages, stream[:8])
    logits, controls = [], []
    for t in positions:
        session.observe_external(bytes([int(stream[t])]), resident=False)
        ticket, served, _ = session.prepare_relational()
        logits.append(served[0].detach().clone())
        controls.append(session.read_state.copy if session.read_state is not None else 0.0)
        session.discard(ticket)
    cells = session._s.cells[0].detach().clone()
    return {'logits': torch.stack(logits), 'controls': controls, 'cells': cells,
            'counters': dict(session.memory_counters), 'device': {logits[0].device.type, cells.device.type}}


def swarm(torch, tower, pages, stream, drones: int = 4, steps: int = 12) -> dict:
    from elpis_unified.relational.memory_swarm import MemorySwarmRuntime
    runtime = MemorySwarmRuntime(tower)
    ids = runtime.create_many([dict(pages=pages, prefix=stream[:4].to(torch.uint8)) for _ in range(drones)])
    out = []
    for i in range(4, 4 + steps):
        requests = [runtime.act(d, 'relational', byte=int(stream[(i + k) % len(stream)])) for k, d in enumerate(ids)]
        runtime.run(requests)
        out.append(torch.cat([r.result()[1] for r in requests]))
    states = torch.cat([runtime.drones[d].session._s.cells[0] for d in ids]).clone()
    runtime.close()
    return {'logits': torch.stack(out), 'cells': states}


def forward_logits(torch, tower, ep):
    from elpis_unified.relational import memory_forward as mf
    with torch.no_grad():
        trace, record = mf.run(tower, ep, decisions='hard', mode='hard')
        return mf.plan_logits(tower, trace), record


def operations(torch, device: str, config, seed: int = 1):
    """Each operation kind with random keys and values on random state on ``device``: ``(new cells, read)``."""
    from elpis_unified.relational.memory import MemoryOp, MemoryRevisions, execute, validate
    g = torch.Generator().manual_seed(seed)
    cells = (torch.randn(1, 4, 32, 32, generator=g) * 0.5).to(device)
    E = config.width()
    keys = torch.nn.functional.one_hot(torch.randint(0, E, (4,), generator=g), E).float()
    if config.addressing == 'dense':
        keys = torch.nn.functional.normalize(torch.randn(4, E, generator=g), dim=-1)
    value = torch.randn(4, 32, generator=g)
    rev = MemoryRevisions(5, 1, 0, 1, 0)
    out = {}
    for n, kind in enumerate(('overwrite', 'erase', 'accumulate', 'retain', 'read')):
        op = MemoryOp(kind, rev, n + 1, None if kind == 'retain' else keys.to(device),
                      value.to(device) if kind in ('overwrite', 'accumulate') else None,
                      None if kind == 'read' else torch.full((4,), 0.7 if kind == 'retain' else 1.0, device=device))
        reason = validate(op, config, rev, n, 1)
        if reason is not None:
            raise AssertionError(f'{kind}: {reason}')
        new, read = execute(cells, op, config)
        out[kind] = (cells, new, read)
    return out


def protected(torch, results: dict, config) -> list:
    """Kinds that changed a protected or byte-driven column (must be none)."""
    moved = []
    outside = torch.ones(32, dtype=torch.bool)
    outside[config.explicit()] = False
    for kind, (before, after, _) in results.items():
        if not torch.equal(after[..., outside.to(after.device)], before[..., outside.to(before.device)]):
            moved.append(kind)
    return moved


def batched(torch, tower, device: str, n: int = 6) -> float:
    """The largest difference between batched operator calls and single calls on ``device``."""
    from elpis_unified.relational import memory as explicit
    from elpis_unified.relational.kernels import RelationalKernels
    g = torch.Generator().manual_seed(9)
    E = tower.relational.config.memory.width()
    applies, reads = [], []
    for _ in range(n):
        part = (torch.randn(4, 32, E, generator=g) * 0.5).to(device)
        key = torch.nn.functional.one_hot(torch.randint(0, E, (4,), generator=g), E).float().to(device)
        value = torch.randn(4, 32, generator=g).to(device)
        one, zero = torch.ones(4, device=device), torch.zeros(4, device=device)
        applies.append((part, key, value, one, one if _ % 2 else zero, one))
        reads.append((part, key))
    kernels = RelationalKernels(tower)
    worst = 0.0
    for items, got in ((applies, kernels.memory_apply(applies)), (reads, kernels.memory_read(reads))):
        name = 'apply' if items is applies else 'read'
        for args, result in zip(items, got):
            worst = max(worst, float((explicit.operator(name, args) - result).abs().max()))
    return worst


def latency(torch, device: str, config, repeat: int = 300) -> dict:
    """Median microseconds of one validated operation on ``device`` (synchronized on CUDA)."""
    from elpis_unified.relational.memory import MemoryOp, MemoryRevisions, execute
    g = torch.Generator().manual_seed(2)
    cells = (torch.randn(1, 4, 32, 32, generator=g) * 0.5).to(device)
    E = config.width()
    key = torch.nn.functional.one_hot(torch.randint(0, E, (4,), generator=g), E).float().to(device)
    value = torch.randn(4, 32, generator=g).to(device)
    one = torch.ones(4, device=device)
    rev = MemoryRevisions(5, 1, 0, 1, 0)
    out = {}
    for kind in ('overwrite', 'erase', 'read'):
        op = MemoryOp(kind, rev, 1, key, value if kind == 'overwrite' else None, None if kind == 'read' else one)
        times = []
        for _ in range(repeat):
            started = time.perf_counter()
            execute(cells, op, config)
            if device == 'cuda':
                torch.cuda.synchronize()
            times.append(time.perf_counter() - started)
        out[kind] = round(statistics.median(times) * 1e6, 1)
    return out


def main() -> int:
    import torch
    torch.set_num_threads(1)
    suite = Suite('q14_device', 'R14', seed=40001)
    cpu_runs = {}
    for label, memory in CONFIGS:
        tower = make(torch, 'cpu', memory)
        ep, pages, stream = episode(torch, 'cpu')
        other = make(torch, 'cpu', memory)                  # module construction is not part of the audit
        audit = audit_mode()
        with audit:
            served = serve(torch, tower, pages, stream)
            logits, record = forward_logits(torch, tower, ep)
            batched_runs = swarm(torch, other, pages, stream)
        operations_run = sum(served['counters'].get(k, 0) for k in ('overwrite', 'erase', 'read'))
        suite.check(audit.seen > 0 and not audit.missing and operations_run > 10,
                    f'{label}: every tensor the relational code creates during serving, swarm serving and hard forward '
                    'names its device', factory_calls=audit.seen, without_device=dict(audit.missing),
                    operations=served['counters'])
        suite.check(served['device'] == {'cpu'} and torch.isfinite(served['logits']).all()
                    and torch.isfinite(batched_runs['logits']).all() and torch.isfinite(logits).all(),
                    f'{label}: outputs and state are finite and on the tower device')
        config = tower.relational.config.memory
        results = operations(torch, 'cpu', config)
        suite.check(not protected(torch, results, config), f'{label}: no operation changes a column outside the '
                    'explicit region', changed=protected(torch, results, config))
        worst = batched(torch, tower, 'cpu')
        suite.check(worst == 0.0, f'{label}: batched operator calls equal single calls bit for bit', worst=worst)
        suite.metric(f'cpu_operator_median_microseconds_{label}', latency(torch, 'cpu', config))
        cpu_runs[label] = (served, logits, record, batched_runs, results)
        if not torch.cuda.is_available():
            continue
        ctower = make(torch, 'cuda', memory)
        cep, _, _ = episode(torch, 'cuda')
        cserved = serve(torch, ctower, pages, stream)
        clogits, crecord = forward_logits(torch, ctower, cep)
        cswarm = swarm(torch, make(torch, 'cuda', memory), pages, stream)
        suite.check(cserved['device'] == {'cuda'} and clogits.device.type == 'cuda', f'{label} cuda: placement')
        error = float((clogits.cpu() - logits).abs().max())
        suite.check(error <= TOLERANCE, f'{label} cuda: forward parity', max_error=error)
        error = max(float((cserved['logits'].cpu() - served['logits']).abs().max()),
                    float((cswarm['logits'].cpu() - batched_runs['logits']).abs().max()))
        suite.check(error <= TOLERANCE, f'{label} cuda: serving and swarm parity', max_error=error)
        same = cserved['counters'] == served['counters'] \
            and torch.equal(crecord.props.write.cpu() > 0.5, record.props.write > 0.5) \
            and torch.equal(crecord.props.read.cpu() > 0.5, record.props.read > 0.5)
        suite.check(same, f'{label} cuda: the controller takes the same decisions', counters=cserved['counters'])
        cresults = operations(torch, 'cuda', config)
        error = max(float((cresults[k][1].cpu() - results[k][1]).abs().max()) for k in results)
        suite.check(not protected(torch, cresults, config) and error <= TOLERANCE,
                    f'{label} cuda: protected columns and operator parity', max_error=error)
        suite.check(batched(torch, ctower, 'cuda') <= TOLERANCE, f'{label} cuda: batched operator calls')
        suite.metric(f'cuda_operator_median_microseconds_{label}', latency(torch, 'cuda', config))
    if not torch.cuda.is_available():
        for gate in GATES:
            suite.block(gate, 'no CUDA device on this host (target: RTX PRO 4000 Blackwell 24 GB)')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
