#!/usr/bin/env python3
"""R14I: what random and synthetically pretrained frozen faculties make accessible (probes, nothing promoted).

    python -B tools/r14_frozen.py --cache DIR_WITH_pretrained-SEED.pt --out evidence/R14/readout_expressibility.json

Separately: orientation rank and conditioning; information the recurrence keeps about earlier bytes (ridge probes
on the orientation, a probe only); accessibility of explicit memory reads through the frozen Decode (copy path);
what a correction bounded as the integration's can reach; and interface inputs' constant-offset share, with the
R13 fixed calibration where it applies. Historical weights are not available and stay BLOCKED.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402
import r14_capacity as capacity  # noqa: E402

SEEDS = (40001, 7, 123)


def tower_of(cache: Path, seed: int, condition: str):
    tower = r12.build_tower({'arm': 'relational', 'seed': seed, 'condition': condition,
                             'relational': {'dense_hidden': 64}}, cache)
    tower.seal_inference()
    return tower


def rank_and_offset(torch, tower, seed: int) -> dict:
    from elpis_unified.relational import faculties as ops
    g = torch.Generator().manual_seed(seed + 5)
    x = torch.randint(48, 123, (64, 48), generator=g)
    h = ops.orient(tower, x, None)[0].reshape(-1, 128)
    pages = torch.randint(48, 123, (64, 1, 32), generator=g, dtype=torch.long).to(torch.uint8)
    codes = ops.byte_codes(tower)[pages[:, 0, 24].long()]
    z, d = ops.refine(tower, h[::48][:64], ops.capped(codes, h[::48][:64], 1.0))

    def describe(t):
        centered = t - t.mean(0)
        s = torch.linalg.svdvals(centered.double())
        energy = s ** 2
        return {'participation_ratio': float(energy.sum() ** 2 / (energy ** 2).sum().clamp_min(1e-30)),
                'condition_top32': float(s[0] / s[min(31, len(s) - 1)].clamp_min(1e-12)),
                'constant_offset_share': float(t.mean(0).norm() / t.norm(dim=-1).mean())}
    out = {'h': describe(h), 'z_refined': describe(z), 'd_correction': describe(d)}
    interface = tower.relational.faculties['orient'].inputs['h']
    mean = getattr(interface, 'calibration_mean', None)
    if mean is not None:                     # what the relational interface receives once calibrated
        out['h_at_interface'] = describe((h - mean) @ interface.calibration_matrix)
    return out


def bounded_reach(torch, tower, seed: int) -> dict:
    """Of 64 (decision latent, target byte) pairs, how many a correction within the integration cap can decode:
    gradient ascent on the target margin inside the cap ball."""
    from elpis_unified.relational import faculties as ops
    g = torch.Generator().manual_seed(seed + 9)
    x = torch.randint(48, 123, (64, 16), generator=g)
    h = ops.orient(tower, x, None)[0][:, -1]
    z = ops.neutral(tower, h)
    target = torch.randint(97, 113, (64,), generator=g)
    out = {}
    for cap in (1.0, 2.0):
        delta = torch.zeros_like(z, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=0.05)
        limit = cap * z.pow(2).mean(-1, keepdim=True).sqrt()
        for _ in range(100):
            size = delta.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            logits = ops.decode(tower, z + delta * (limit / size).clamp(max=1.0))
            loss = torch.nn.functional.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            size = delta.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            logits = ops.decode(tower, z + delta * (limit / size).clamp(max=1.0))
        out[f'cap_{cap}'] = float((logits.argmax(-1) == target).float().mean())
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'readout_expressibility.json'))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import torch
    from harness import environment, git_head, sha256_file
    from elpis_unified.relational import calibration, fixtures14
    torch.set_num_threads(1)
    cache = Path(args.cache)
    report = {'schema': 'elpis-r14-readout-expressibility/1', 'environment': environment(), 'git': git_head(),
              'historical_weights': 'BLOCKED: not available', 'seeds': {}}
    for seed in SEEDS:
        entry = report['seeds'][str(seed)] = {}
        for condition, calibrate in (('random', False), ('pretrained', False), ('pretrained', True)):
            label = condition + ('_calibrated' if calibrate else '')
            tower = tower_of(cache, seed, condition)
            row = entry[label] = {}
            if condition == 'pretrained':
                row['weights_sha256'] = sha256_file(cache / f'pretrained-{seed}.pt')
            if calibrate:                        # the R13 fixed input calibration of the relational interfaces
                streams = [fixtures14.FAMILIES[f](calibration.SEED + i).x
                           for i, f in enumerate(('assoc', 'local', 'lookup'))]
                row['calibration'] = calibration.calibrate(tower, ('h', 'z'), streams=streams)
            with torch.no_grad():
                row['rank_and_offset'] = rank_and_offset(torch, tower, seed)
                row['retention_probe_from_orientation'] = capacity.frozen_retention(torch, tower, seed)
                row['copy_path_readout'] = capacity.readout(torch, tower, seed)
            row['bounded_correction_reach'] = bounded_reach(torch, tower, seed)
            print(seed, label, 'rank %.1f' % row['rank_and_offset']['h']['participation_ratio'],
                  'offset %.2f' % row['rank_and_offset']['h']['constant_offset_share'],
                  'retain', {k: round(v, 2) for k, v in row['retention_probe_from_orientation'].items()},
                  'copy', round(row['copy_path_readout']['copy_gate_1.0']['decode_accuracy_256'], 2),
                  'reach', row['bounded_correction_reach'], flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=str) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
