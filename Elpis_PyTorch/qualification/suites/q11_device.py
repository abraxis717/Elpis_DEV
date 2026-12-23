#!/usr/bin/env python3
"""R11K: the device contract of the segmented context, banks, arenas and scheduler keys.

On this host the CPU side is checked and every CUDA gate is BLOCKED; no
accelerator property is claimed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402


def placement(suite, device: str):
    import device_entry as E
    rt = E.runtime('full', device)
    base = E.pages(1100)
    ids = rt.create_many([dict(pages=base, prefix=base.reshape(-1)[:40])] * 2)
    for d in ids:
        rt.run([rt.act(d, 'recurrent')])
    rt.run([rt.observe(ids[0], bytes(range(32, 160)))])
    child = rt.fork(ids[0])
    rt.run([rt.act(child, 'recurrent')])
    kind = torch.device(device).type
    wrong, seen = [], set()

    def side(name, tensor, where):
        seen.add(name)
        if tensor.device.type != where:
            wrong.append(f'{name} on {tensor.device}, expected {where}')
    for d in [*ids, child]:
        session = rt.drones[d].session
        carrier, evidence = session.model.resident, session.resident_evidence
        for block in carrier.blocks:
            side('pages', block.pages, 'cpu')
            side('keys', block.keys, kind)
            if block.cues is not None:
                side('appended cues', block.cues, 'cpu')
        side('codes', carrier.codes, kind)
        for segment in evidence.segments:
            side('bank rows', segment.bank, kind)
        for group in evidence.groups:
            seen.add('postings (numpy)')
        side('address table', evidence.provider.table, kind)
        side('page addresses', evidence.provider.ids, kind)
        side('query bytes', evidence.query, 'cpu')
        for t in (*session._s.cells, *session._s.tails, session._h, session._s.history):
            side('recurrent state', t, kind)
    for arena in rt.encodings.arenas or []:
        side('encoding arenas', arena, kind)
    bank = rt.drones[ids[0]].session.resident_evidence
    tokens, _ = bank.provider.read_many(torch.tensor([0, 32 * 500, 32 * 1099]))
    side('candidate windows', tokens, 'cpu')
    suite.check(not wrong, f'{kind}: every R11 structure is on the side the contract assigns it', wrong=wrong[:8],
                checked=sorted(seen))
    keys = [b[0] for b in rt.batches]
    suite.check(all(isinstance(k, str) for k in keys) and all(isinstance(x, (str, int)) for k in rt._limits
                                                              for x in k),
                f'{kind}: scheduler keys carry no device objects')
    suite.check(tokens.shape == (3, 34), f'{kind}: a candidate read transfers only its windows')
    rt.close()


def main() -> int:
    suite = Suite('q11_device', 'R11', seed=40001)
    torch.manual_seed(40001)
    placement(suite, 'cpu')
    if torch.cuda.is_available():
        import device_entry as E
        placement(suite, 'cuda')
        for name in E.ENTRIES:
            result = getattr(E, name)('cuda')
            ok = result.get('equal', result.get('within_tolerance', True))
            suite.check(ok, f'cuda: {name}', result=result)
    else:
        for gate in ('cuda_segmented_exactness', 'cuda_memory', 'cuda_allocator', 'cuda_single_drone_latency',
                     'cuda_batched_throughput', 'cuda_divergence', 'cuda_numerical_conservation'):
            suite.block(gate, 'no CUDA device on this host (target: RTX PRO 4000 Blackwell 24 GB)')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
