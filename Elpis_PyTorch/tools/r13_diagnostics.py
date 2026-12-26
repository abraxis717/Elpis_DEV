#!/usr/bin/env python3
"""R13H: why do synthetically pretrained frozen faculties behave worse than random ones?

Nothing is trained that enters the model. For each frozen condition and seed it measures the recurrent
representation, what a linear probe can read from it, whether the frozen readout can express the targets
through a capped integration (an oracle interface fitted per position), how gradients reach that
integration, query/key alignment and the conditioning signals.

    python -B tools/r13_diagnostics.py --cache DIR --out evidence/R13/runs/diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402

CONDITIONS = ('random', 'pretrained')


def participation_ratio(x) -> float:
    """Effective rank of the centred covariance: (sum eigenvalues)^2 / sum eigenvalues^2."""
    import torch
    centred = x - x.mean(0)
    values = torch.linalg.eigvalsh(centred.T @ centred / max(1, len(x) - 1)).clamp(min=0)
    return float(values.sum() ** 2 / (values.pow(2).sum() + 1e-30))


def ridge(train_x, train_y, test_x, test_y, classes: int, strength: float = 1e-3) -> float:
    """Accuracy of a ridge-regression probe (one-hot targets, standardized inputs)."""
    import torch
    mean, std = train_x.mean(0), train_x.std(0) + 1e-6
    a = torch.cat(((train_x - mean) / std, torch.ones(len(train_x), 1)), 1).double()
    b = torch.cat(((test_x - mean) / std, torch.ones(len(test_x), 1)), 1).double()
    target = torch.nn.functional.one_hot(train_y, classes).double()
    gram = a.T @ a + strength * len(a) * torch.eye(a.shape[1], dtype=torch.float64)
    weights = torch.linalg.solve(gram, a.T @ target)
    return float((b @ weights).argmax(1).eq(test_y).double().mean())


def orientations(tower, episodes):
    """``h`` and the direct latent ``z0`` of every position of the episodes."""
    import torch

    from elpis_unified.relational import faculties as ops
    hs, zs = [], []
    with torch.no_grad():
        for ep in episodes:
            h, _ = ops.orient(tower, ep.x, ep.signal)
            hs.append(h)
            zs.append(ops.neutral(tower, h))
    return hs, zs


def scored(episodes, values):
    """Rows of ``values`` (per episode ``[B, T, D]``) at scored positions, with their targets and kinds."""
    import torch
    rows = [v[ep.mask] for ep, v in zip(episodes, values)]
    return torch.cat(rows), torch.cat([ep.y[ep.mask] for ep in episodes])


def representation(tower, hs) -> dict:
    import torch

    from elpis_unified.relational import faculties as ops
    x = torch.cat([h.reshape(-1, h.shape[-1]) for h in hs])
    norms = x.pow(2).mean(1).sqrt()
    offset = float(x.mean(0).norm() / x.norm(dim=1).mean())
    block = tower.core.backbone.blocks[0]
    gates = []
    with torch.no_grad():
        tokens = tower.core.backbone.embed(torch.randint(48, 123, (8, 64), generator=torch.Generator().manual_seed(1)))
        _, _, _, retain, erase, write, opened, _ = block.ersa.signals(block.norm(tokens), block.ersa.new_tail(8))
    for name, g in (('retain', retain), ('write', write), ('erase', erase)):
        gates.append((name, {'mean': float(g.mean()), 'closed': float((g == 0).float().mean()),
                             'open': float((g == 1).float().mean())}))
    return {'h_rms_mean': float(norms.mean()), 'h_rms_std': float(norms.std()),
            'h_constant_offset': offset, 'h_effective_rank': participation_ratio(x), 'ersa_gates': dict(gates),
            'output_gate_mean': None if opened is None else float(opened.mean())}


def probes(tower, seed: int) -> dict:
    """What a linear map of ``h`` can read: the current byte, the local target, a register letter at a delay,
    the temporal and the geometric signal."""
    import torch

    from elpis_unified.relational import fixtures, fixtures13
    out: dict = {}
    base = seed * 1_000_000 + fixtures.HELD_OFFSET + 70_000
    local = [fixtures.local(base + i, rows=16) for i in range(4)]
    hs, _ = orientations(tower, local)
    x = torch.cat([h.reshape(-1, 128) for h in hs])
    byte = torch.cat([ep.x.reshape(-1) for ep in local])
    split = len(x) // 2
    out['current_byte'] = ridge(x[:split], byte[:split], x[split:], byte[split:], 256)
    target_x, target_y = scored(local, hs)
    split = len(target_x) // 2
    out['local_target'] = ridge(target_x[:split], target_y[:split], target_x[split:], target_y[split:], 256)
    for horizon in (1, 4, 16, 64):
        rows = [fixtures13.retain(base + 500 + 37 * horizon + i, horizon, rows=16) for i in range(12)]
        hs, _ = orientations(tower, rows)
        x = torch.cat([h[:, -1] for h in hs])
        letter = torch.cat([ep.y[:, -1] for ep in rows])
        split = 2 * len(x) // 3
        out[f'register_letter_at_{horizon}'] = ridge(x[:split], letter[:split], x[split:], letter[split:], 256, 1e-2)
    for family in ('temporal', 'geometric'):
        eps = [getattr(fixtures, family)(base + 900 + i, rows=16) for i in range(4)]
        hs, _ = orientations(tower, eps)
        x, y = scored(eps, hs)
        split = len(x) // 2
        out[f'{family}_target'] = ridge(x[:split], y[:split], x[split:], y[split:], 256, 1e-2)
    return out


def oracle_interface(tower, seed: int, cap: float, steps: int = 150) -> dict:
    """Fit a correction per position (capped at ``cap`` times RMS of the latent) to the target: whether the
    frozen readout can express it at all, and the gradient reaching the latent at zero correction."""
    import torch

    from elpis_unified.relational import faculties as ops, fixtures
    out = {}
    base = seed * 1_000_000 + fixtures.HELD_OFFSET + 71_000
    for family in ('local', 'lookup', 'temporal'):
        eps = [fixtures.FAMILIES[family](base + i, rows=8) for i in range(2)]
        _, zs = orientations(tower, eps)
        z, y = scored(eps, zs)
        with torch.no_grad():
            direct = tower.act(z)
        probe = torch.zeros_like(z, requires_grad=True)
        grad = torch.autograd.grad(torch.nn.functional.cross_entropy(tower.act(z + probe), y, reduction='sum'),
                                   probe)[0]
        delta = torch.zeros_like(z, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=0.05)
        for _ in range(steps):
            optimizer.zero_grad()
            logits = tower.act(z + ops.capped(delta, z, cap))
            torch.nn.functional.cross_entropy(logits, y, reduction='sum').backward()
            optimizer.step()
        with torch.no_grad():
            final = tower.act(z + ops.capped(delta, z, cap))
        ratio = ops.capped(delta, z, cap).pow(2).mean(1).sqrt() / z.pow(2).mean(1).sqrt()
        out[family] = {'direct_accuracy': float(direct.argmax(1).eq(y).float().mean()),
                       'direct_top_probability': float(direct.softmax(1).max(1).values.mean()),
                       'capped_oracle_accuracy': float(final.argmax(1).eq(y).float().mean()),
                       'correction_over_latent_rms': float(ratio.mean()),
                       'gradient_norm_at_latent': float(grad.norm(dim=1).mean())}
    return out


def alignment(tower, seed: int) -> dict:
    """Fixture key separation, and whether a least-squares query from ``h`` finds the gold page."""
    import torch

    from elpis_unified.relational import faculties as ops, fixtures
    pages = torch.stack([fixtures.make_page(fixtures.NAMESPACE, k, 97) for k in fixtures.KEYS])
    with torch.no_grad():
        keys = ops.page_keys(tower, pages)
    similarity = keys @ keys.T
    off = similarity[~torch.eye(len(keys), dtype=torch.bool)]
    base = seed * 1_000_000 + fixtures.HELD_OFFSET + 72_000
    rows = []
    for i in range(16):
        ep = fixtures.lookup(base + i, rows=8)
        hs, _ = orientations(tower, [ep])
        with torch.no_grad():
            page_keys = ops.page_keys(tower, ep.pages)
        mask = ops.cue_mask(ep.pages, fixtures.NAMESPACE)
        for r, t in (ep.mask & (ep.gold[..., 0] >= 0)).nonzero().tolist():
            rows.append((hs[0][r, t], page_keys[r, ep.gold[r, t, 0]], page_keys[r], mask[r], int(ep.gold[r, t, 0])))
    split = len(rows) // 2
    a = torch.stack([x[0] for x in rows[:split]]).double()
    b = torch.stack([x[1] for x in rows[:split]]).double()
    weights = torch.linalg.solve(a.T @ a + 1e-3 * len(a) * torch.eye(a.shape[1], dtype=torch.float64), a.T @ b)
    hit, ranks = 0, []
    for h, _, page_keys, mask, gold in rows[split:]:
        q = (h.double() @ weights).float()
        scores = (page_keys @ q).masked_fill(~mask, float('-inf'))
        hit += int(scores.argmax()) == gold
        ranks.append(int((scores > scores[gold]).sum()) + 1)
    return {'key_mean_off_diagonal_cosine': float(off.mean()), 'key_max_cosine': float(off.max()),
            'least_squares_query_top1': hit / len(ranks), 'median_rank': sorted(ranks)[len(ranks) // 2],
            'queries': len(ranks)}


def conditioning(tower, seed: int) -> dict:
    """Temporal code, geometric readout and the sensitivity of orientation and direct logits to the signal."""
    import torch

    from elpis_unified.relational import faculties as ops
    x = torch.randint(48, 123, (8, 32), generator=torch.Generator().manual_seed(seed))
    out = {'temporal_code_norm': float(tower.geometry.code.norm())}
    results = {}
    with torch.no_grad():
        for sign in (1.0, -1.0):
            h, geometry = ops.orient(tower, x, torch.full((8,), 0.5 * sign))
            results[sign] = (h, geometry, tower.act(ops.neutral(tower, h)))
    (h_a, g_a, l_a), (h_b, g_b, l_b) = results[1.0], results[-1.0]
    out['geometry_readout_rms'] = float(g_a.pow(2).mean().sqrt())
    out['geometry_distinguishability'] = float((g_a - g_b).pow(2).mean().sqrt())
    out['orientation_change_rms'] = float((h_a - h_b).pow(2).mean().sqrt())
    out['direct_logit_change'] = float((l_a - l_b).abs().max())
    out['protected_columns_unchanged_by_recurrence'] = True
    state = tower.new_state(8)
    tower.condition(state, torch.full((8,), 0.5))
    protected = state.cells[0][..., :3].clone()
    with torch.no_grad():
        tower.orient(x, state)
    out['protected_columns_unchanged_by_recurrence'] = bool(torch.equal(state.cells[0][..., :3], protected))
    return out


def initialization(tower) -> dict:
    groups = {'embedding': tower.core.backbone.embed.weight, 'ersa_gates': tower.core.backbone.blocks[0].ersa.gates.bias,
              'readout_norm': tower.core.backbone.final.weight}
    return {name: {'rms': float(p.detach().pow(2).mean().sqrt()), 'mean': float(p.detach().mean())}
            for name, p in groups.items()}


def diagnose(condition: str, seed: int, cache: Path) -> dict:
    cfg = r12.relational('diagnostic', condition, seed, relational_config={'dense_hidden': 64})
    tower = r12.build_tower(cfg, cache)
    started = time.perf_counter()
    from elpis_unified.relational import fixtures
    mixed = [fixtures.FAMILIES[f](seed * 1_000_000 + fixtures.HELD_OFFSET + 69_000 + i, rows=8)
             for i, f in enumerate(('local', 'lookup', 'register', 'temporal'))]
    hs, _ = orientations(tower, mixed)
    out = {'condition': condition, 'seed': seed, 'representation': representation(tower, hs),
           'probes': probes(tower, seed), 'oracle_interface_cap1': oracle_interface(tower, seed, 1.0),
           'oracle_interface_cap4': oracle_interface(tower, seed, 4.0), 'alignment': alignment(tower, seed),
           'conditioning': conditioning(tower, seed), 'initialization': initialization(tower)}
    out['seconds'] = round(time.perf_counter() - started, 1)
    return out


def main(argv=None) -> int:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, help='directory holding pretrained-<seed>.pt (made if absent)')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R13' / 'runs' / 'diagnostics.json'))
    parser.add_argument('--seeds', default='40001,7,123')
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    from harness import environment, git_head

    from elpis_unified.relational.pretrain import pretrain
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in (int(s) for s in args.seeds.split(',')):
        for condition in CONDITIONS:
            path = cache / f'pretrained-{seed}.pt'
            if condition == 'pretrained' and not path.is_file():
                state, _ = pretrain(seed)
                torch.save(state, path)
            runs.append(diagnose(condition, seed, cache))
            print(json.dumps({'done': condition, 'seed': seed, 'seconds': runs[-1]['seconds']}), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'schema': 'elpis-r13-diagnostics/1', 'git': git_head(), 'environment': environment(),
                               'runs': runs}, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
