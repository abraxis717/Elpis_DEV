#!/usr/bin/env python3
"""R14: capacity of the existing associative geometry, and what each authority policy does to stored content.

    python -B tools/r14_capacity.py --out evidence/R14

Writes ``memory_capacity.json`` (oracle keys on the unprotected geometry: exact wide and narrow cells, random and
orthogonalized dense keys; load-recall, overwrite, erasure, retention, key conditioning, interference, readout
through the frozen Decode, state bytes, latency) and ``memory_authority_comparison.json`` (oracle writes followed
by frozen byte steps under each policy). Mechanical: nothing is learned.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src', 'qualification')]

LOADS = (1, 2, 4, 8, 16, 29, 32, 58, 64, 116, 128, 256)
VALUES = tuple(range(97, 113))
SEEDS = (40001, 7, 123)
GAIN = 32.0


def keys_for(torch, scheme: str, load: int, E: int, generator):
    """``[load, 4, E]`` addresses of ``load`` items."""
    keys = torch.zeros(load, 4, E)
    if scheme == 'exact_wide':                    # one column shared by the heads: a 128-d value per address
        for i in range(load):
            keys[i, :, i % E] = 1.0
    elif scheme == 'exact_narrow':                # one head's column: a 32-d value per address
        for i in range(load):
            keys[i, i % 4, (i // 4) % E] = 1.0
    elif scheme == 'dense_random':
        k = torch.randn(load, E, generator=generator)
        keys[:] = (k / k.norm(dim=-1, keepdim=True))[:, None, :]
    else:                                         # dense_orthogonal: orthonormal in blocks of E
        blocks = []
        while sum(len(b) for b in blocks) < load:
            q, _ = torch.linalg.qr(torch.randn(E, E, generator=generator))
            blocks.append(q.T)
        keys[:] = torch.cat(blocks)[:load][:, None, :]
    return keys


def value_tensor(torch, embed, byte_ids):
    return (GAIN * embed[byte_ids]).reshape(len(byte_ids), 4, 32)


def decode_values(torch, read, embed, scheme: str, items):
    """Nearest of the 16 values: from the whole 128-d read (wide) or the addressed head's chunk (narrow)."""
    table = (GAIN * embed[list(VALUES)]).reshape(16, 4, 32)
    if scheme == 'exact_narrow':
        heads = torch.tensor([i % 4 for i in items])
        chunk = read[torch.arange(len(items)), heads]
        candidates = table[:, heads].permute(1, 0, 2)
        return torch.nn.functional.cosine_similarity(chunk[:, None], candidates, dim=-1).argmax(-1)
    return torch.nn.functional.cosine_similarity(read.flatten(1)[:, None], table.flatten(1)[None], dim=-1).argmax(-1)


def capacity(torch, tower, seed: int) -> dict:
    from elpis_tower.components.ersa.kernel import delta_step, read_cells
    E = 29                                        # unprotected columns per head
    embed = tower.core.backbone.embed.weight.detach()
    out: dict = {}
    for scheme in ('exact_wide', 'exact_narrow', 'dense_random', 'dense_orthogonal'):
        rows = out[scheme] = {}
        for load in LOADS:
            g = torch.Generator().manual_seed(seed * 1000 + load)
            keys = keys_for(torch, scheme, load, E, g)
            labels = torch.randint(0, 16, (load,), generator=g)
            values = value_tensor(torch, embed, torch.tensor(VALUES)[labels])
            state = torch.zeros(4, 32, E)
            gate = torch.ones(4)
            began = time.perf_counter()
            for i in range(load):
                v = values[i] if scheme != 'exact_narrow' else values[i]
                state = delta_step(state, keys[i], v, retain=gate, erase=gate, write=gate)
            write_us = (time.perf_counter() - began) / load * 1e6
            began = time.perf_counter()
            reads = torch.stack([read_cells(state, keys[i]) for i in range(load)])
            read_us = (time.perf_counter() - began) / load * 1e6
            want = values.clone()
            if scheme == 'exact_narrow':
                mask = torch.zeros(load, 4, 1)
                mask[torch.arange(load), torch.tensor([i % 4 for i in range(load)])] = 1
                want = want * mask
            items = list(range(load))
            correct = decode_values(torch, reads, embed, scheme, items) == labels
            distinct = {'exact_wide': E, 'exact_narrow': 4 * E}.get(scheme)
            # overwrite half the items with new values, erase the other half: the latest content only
            half = list(range(0, load, 2))
            other = [i for i in items if i not in set(half)]
            new_labels = (labels + 1 + torch.randint(0, 15, (load,), generator=g)) % 16
            new_values = value_tensor(torch, embed, torch.tensor(VALUES)[new_labels])
            after = state.clone()
            for i in half:
                after = delta_step(after, keys[i], new_values[i], retain=gate, erase=gate, write=gate)
            for i in other:
                after = delta_step(after, keys[i], values[i] * 0, retain=gate, erase=gate, write=0 * gate)
            overwritten = torch.stack([read_cells(after, keys[i]) for i in half])
            over_correct = decode_values(torch, overwritten, embed, scheme, half) == new_labels[half]
            erased = torch.stack([read_cells(after, keys[i]) for i in other]) if other else None
            residual = float(erased.norm(dim=-1).max()) if other else 0.0
            flat = keys[:, 0] if scheme != 'exact_narrow' else keys.flatten(1)
            gram = flat @ flat.T
            off = gram - torch.diag(torch.diagonal(gram))
            spectrum = torch.linalg.svdvals(state.reshape(4 * 32, E))
            rank = float((spectrum.sum() ** 2) / (spectrum ** 2).sum().clamp_min(1e-30))
            rows[load] = {
                'within_capacity': None if distinct is None else load <= distinct,   # dense: no hard bound
                'recall_accuracy': float(correct.float().mean()),
                'recall_exact': float(((reads - want).abs().flatten(1).amax(1) < 1e-6).float().mean()),
                'relative_error': float(((reads - want).norm(dim=-1).sum() / want.norm(dim=-1).sum().clamp_min(1e-9))),
                'overwrite_accuracy': float(over_correct.float().mean()),
                'erase_residual_norm_max': residual,
                'mean_abs_key_overlap': float(off.abs().sum() / max(1, load * (load - 1))),
                'gram_condition': float(torch.linalg.cond(gram)) if load <= E else None,
                'state_effective_rank': rank,
                'state_norm': float(state.norm()),
                'write_us': write_us, 'read_us': read_us}
    return out


def readout(torch, tower, seed: int) -> dict:
    """Whether the frozen Decode reads a stored value from the copy path alone (no learned integration)."""
    from elpis_unified.relational import faculties as ops
    embed = tower.core.backbone.embed.weight.detach()
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(48, 123, (64, 16), generator=g)
    h = ops.orient(tower, x, None)[0][:, -1]
    z = ops.neutral(tower, h)
    labels = torch.randint(0, 16, (64,), generator=g)
    target = torch.tensor(VALUES)[labels]
    direction = embed[target]
    direction = direction / direction.pow(2).mean(-1, keepdim=True).sqrt()
    out = {}
    for scale in (0.5, 1.0, 2.0, 4.0):
        logits = ops.decode(tower, z + scale * z.pow(2).mean(-1, keepdim=True).sqrt() * direction)
        out[f'copy_gate_{scale}'] = {'decode_accuracy_256': float((logits.argmax(-1) == target).float().mean()),
                                     'decode_accuracy_16': float((logits[:, list(VALUES)].argmax(-1) == labels)
                                                                 .float().mean())}
    return out


def interference(torch, tower, seed: int) -> dict:
    """Resident retrieval and refinement never touch the recurrent state: bit-identical before and after."""
    from elpis_unified.relational import faculties as ops
    g = torch.Generator().manual_seed(seed)
    state = tower.new_state(4)
    tower.orient(torch.randint(48, 123, (4, 24), generator=g), state)
    cells = state.cells[0].clone()
    pages = torch.randint(48, 123, (4, 16, 32), generator=g, dtype=torch.long).to(torch.uint8)
    keys = ops.page_keys(tower, pages)
    h = torch.randn(4, 1, 128, generator=g)
    ops.scores(tower, h, keys, torch.ones(4, 16, dtype=torch.bool))
    ops.refine(tower, h[:, 0], h[:, 0] * 0.1)
    return {'harp_retrieval_and_apra_change_recurrent_state': bool(not torch.equal(cells, state.cells[0]))}


def private_bytes(tower) -> dict:
    from elpis_unified.relational.memory import MemoryConfig
    out = {}
    for policy in ('augment', 'override', 'partition'):
        config = MemoryConfig(policy=policy)
        out[policy] = {'explicit_columns': config.width(), 'explicit_state_bytes': 4 * 32 * config.width() * 4,
                       'additional_private_bytes': 4 if policy == 'override' else 0,
                       'complete_recurrent_and_orientation_bytes': 18432}
    return out


def authority(torch, tower_of, seed: int) -> dict:
    """Oracle writes of eight associations, then ``t`` frozen byte steps over symbols and digits, then recall."""
    from elpis_tower.components.ersa.kernel import delta_step, read_cells
    from elpis_unified.relational.memory import MemoryConfig, byte_step
    delays = (0, 1, 4, 16, 64, 256)
    out: dict = {}
    for policy, protect in (('augment', None), ('override', 1.0), ('override', 0.5), ('partition', None)):
        label = policy if policy != 'override' else f'override_protect_{protect}'
        config = MemoryConfig(policy=policy)
        tower = tower_of(policy)
        embed = tower.core.backbone.embed.weight.detach()
        g = torch.Generator().manual_seed(seed)
        rows = 16
        state = tower.new_state(rows)
        tower.orient(torch.randint(48, 58, (rows, 8), generator=g), state)      # a running stream
        cells, tail = state.cells[0], state.tails[0]
        explicit = config.explicit()
        keys = torch.zeros(8, 4, config.width())
        for i in range(8):
            keys[i, :, 2 + i] = 1.0
        labels = torch.randint(0, 16, (rows, 8), generator=g)
        values = (GAIN * embed[torch.tensor(VALUES)[labels]]).reshape(rows, 8, 4, 32)
        gate = torch.ones(rows, 4)
        for i in range(8):
            part = delta_step(cells[..., explicit], keys[i].expand(rows, -1, -1), values[:, i], retain=gate,
                              erase=gate, write=gate)
            cells = torch.cat((cells[..., :explicit.start], part), -1)
        stream = torch.randint(48, 58, (rows, max(delays)), generator=g)
        shield = None if protect is None else torch.full((rows, 4), protect)
        table = (GAIN * embed[list(VALUES)])
        per_delay = {}
        current = cells.clone()
        t = 0
        for delay in delays:
            while t < delay:
                z = embed[stream[:, t:t + 1]]
                _, current, tail = byte_step(tower, z, current, tail, config, shield)
                t += 1
            reads = torch.stack([read_cells(current[..., explicit], keys[i].expand(rows, -1, -1)) for i in range(8)],
                                1).flatten(2)
            decoded = torch.nn.functional.cosine_similarity(reads[..., None, :], table, dim=-1).argmax(-1)
            want = values.flatten(2)
            per_delay[delay] = {'recall_accuracy': float((decoded == labels).float().mean()),
                                'relative_error': float((reads - want).norm() / want.norm())}
        out[label] = per_delay
    return out


def frozen_retention(torch, tower, seed: int) -> dict:
    """Policy A, the frozen controller alone: how well the orientation keeps a value byte shown ``t`` bytes ago
    (a ridge probe on the orientation; no explicit operation exists)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for delay in (0, 1, 4, 16, 64):
        n = 600
        value = torch.randint(0, 16, (n,), generator=g)
        x = torch.randint(48, 58, (n, delay + 9), generator=g)
        x[:, 8] = torch.tensor(VALUES)[value]
        h = tower.orient(x, tower.new_state(n))[:, -1]
        train, test = slice(0, 500), slice(500, n)
        a = torch.cat((h[train], torch.ones(500, 1)), 1).double()
        w = torch.linalg.solve(a.T @ a + 1e-3 * torch.eye(a.shape[1], dtype=torch.float64),
                               a.T @ torch.nn.functional.one_hot(value[train], 16).double())
        predicted = (torch.cat((h[test], torch.ones(100, 1)), 1).double() @ w).argmax(1)
        out[delay] = float((predicted == value[test]).float().mean())
    return out


def orientation_cost(torch, tower_of, seed: int) -> dict:
    """What each policy costs the orientation itself: a ridge probe for the previous symbol (information only the
    recurrence or the short convolution can carry)."""
    from elpis_unified.relational.memory import MemoryConfig, byte_step
    g = torch.Generator().manual_seed(seed + 3)
    data = lambda n: torch.randint(113, 123, (n, 24), generator=g)          # noqa: E731
    train, test = data(128), data(64)
    out = {}
    for label, policy, protect in (('augment', 'augment', None), ('override_protect_1.0', 'override', 1.0),
                                   ('partition', 'partition', None)):
        tower, config = tower_of(policy), MemoryConfig(policy=policy)

        def orient(x):
            state = tower.new_state(len(x))
            shield = None if protect is None else torch.full((len(x), 4), protect)
            z = tower.core.backbone.embed(x)
            return byte_step(tower, z, state.cells[0], state.tails[0], config, shield)[0]

        h, hv = orient(train), orient(test)
        a = torch.cat((h[:, 1:].reshape(-1, 128), torch.ones(128 * 23, 1)), 1).double()
        y = torch.nn.functional.one_hot(train[:, :-1].reshape(-1) - 113, 10).double()
        w = torch.linalg.solve(a.T @ a + 1e-4 * torch.eye(a.shape[1], dtype=torch.float64), a.T @ y)
        b = torch.cat((hv[:, 1:].reshape(-1, 128), torch.ones(64 * 23, 1)), 1).double()
        out[label] = float(((b @ w).argmax(1) == test[:, :-1].reshape(-1) - 113).float().mean())
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14'))
    args = parser.parse_args(argv)
    import torch
    from harness import environment, git_head

    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.memory import MemoryConfig
    torch.set_num_threads(1)

    def tower_of(seed, policy='partition'):
        t = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64,
                                                                             memory=MemoryConfig(policy=policy))))
        t.seal_inference()
        return t

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    head = git_head()
    report = {'schema': 'elpis-r14-memory-capacity/1', 'environment': environment(), 'git': head,
              'geometry': {'heads': 4, 'unprotected_key_columns_per_head': 29, 'value_width': 32,
                           'narrow_cells': 116, 'wide_cells': 29,
                           'note': '116 counts addresses, not dense capacity: dense keys share 29 dimensions'},
              'seeds': {}, 'private_state': None}
    authority_report = {'schema': 'elpis-r14-memory-authority-comparison/1', 'environment': environment(), 'git': head,
                        'policies': {'A': 'frozen byte controller only', 'B': 'augment', 'C': 'override (oracle '
                                     'protect gate)', 'D': 'partition'}, 'seeds': {}}
    with torch.no_grad():
        for seed in SEEDS:
            tower = tower_of(seed)
            report['seeds'][str(seed)] = {'capacity': capacity(torch, tower, seed), 'readout':
                                          readout(torch, tower, seed), 'interference': interference(torch, tower, seed)}
            report['private_state'] = private_bytes(tower)
            authority_report['seeds'][str(seed)] = {
                'explicit_after_delay': authority(torch, lambda policy: tower_of(seed, policy), seed),
                'frozen_controller_retention_probe': frozen_retention(torch, tower_of(seed, 'augment'), seed),
                'previous_symbol_from_orientation': orientation_cost(torch, lambda policy: tower_of(seed, policy),
                                                                     seed)}
            print(seed, json.dumps({s: {k: round(v['recall_accuracy'], 2) for k, v in r.items()}
                                    for s, r in report['seeds'][str(seed)]['capacity'].items()}))
            print(seed, json.dumps({p: {d: round(v['recall_accuracy'], 2) for d, v in r.items()} for p, r in
                                    authority_report['seeds'][str(seed)]['explicit_after_delay'].items()}))
            print(seed, 'A', authority_report['seeds'][str(seed)]['frozen_controller_retention_probe'],
                  'copy', report['seeds'][str(seed)]['readout'])
            print(seed, 'previous symbol', authority_report['seeds'][str(seed)]['previous_symbol_from_orientation'])
    (out / 'memory_capacity.json').write_text(json.dumps(report, indent=1) + '\n')
    (out / 'memory_authority_comparison.json').write_text(json.dumps(authority_report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
