"""Parity of the R19 controller blocks with Superintelligence-1 ``model.py`` (pinned commit and hash), from a local
checkout of the upstream repository. Upstream code is loaded for comparison only; it is not vendored.

    python -I tools/r19_upstream.py --upstream /path/to/Superintelligence-1 --out evidence/R19/UPSTREAM_PARITY.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from elpis_unified.dispatch.blocks import Stack                         # noqa: E402
from elpis_unified.dispatch.config import R19Config                     # noqa: E402

COMMIT = '078be52ccd99e4c573dd8d702293bd53bb841727'
MODEL_SHA256 = 'eba62868f2a509a10408cea0fd5843d8acdf886019f23ef714061d9c24f658a9'


def load(path: Path):
    spec = importlib.util.spec_from_file_location('upstream_si_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(upstream, depth: str, blocks: int) -> dict:
    cfg = R19Config(depth=depth, blocks=blocks)
    ucfg = SimpleNamespace(d_model=cfg.width, n_heads=cfg.heads, n_kv_heads=cfg.kv_heads, d_ff=cfg.ffn,
                           dropout=0.0, sliding_window=0, value_residual=True, gated_attention=True, qk_norm=True,
                           sandwich_norm=True, attn_res_blocks=cfg.attn_res_blocks if depth == 'attn_res' else 0)
    torch.manual_seed(0)
    mine = Stack(cfg).eval()
    layers = [upstream.Block(ucfg, local=False, layer_idx=i).eval() for i in range(cfg.blocks)]
    for a, b in zip(mine.layers, layers):
        b.load_state_dict(a.state_dict(), strict=True)              # identical parameter sets and names
    norm = upstream.RMSNorm(cfg.width)
    norm.load_state_dict(mine.norm.state_dict())
    final = None
    if depth == 'attn_res':
        final = upstream.BlockAttnRes(cfg.width).eval()
        final.load_state_dict(mine.final_attn_res.state_dict())
        with torch.no_grad():                                       # non-zero queries, so the softmax matters
            for module in [mine.final_attn_res, final] + [getattr(layer, n) for layer in (*mine.layers, *layers)
                                                          for n in ('attn_res_a', 'attn_res_m')]:
                module.query.copy_(torch.linspace(-1, 1, cfg.width))
    torch.manual_seed(1)
    x = torch.randn(5, 9, cfg.width)
    valid = torch.rand(5, 9) > 0.3
    valid[:, 0] = True
    mask = valid[:, None, None, :].expand(-1, 1, 9, 9)

    def rope(t, **kwargs):                                          # role-typed tokens: no positions
        return t
    with torch.no_grad():
        ours = mine(x, valid)
        v0 = None
        if depth == 'attn_res':                                     # Model.forward's loop, on upstream modules
            size = max(1, math.ceil(cfg.blocks / cfg.attn_res_blocks))
            done, partial = [x], None
            for i, layer in enumerate(layers):
                partial, v0, _ = layer(partial, rope, global_mask=mask, v0=v0, blocks=done)
                if (i + 1) % size == 0 and (i + 1) < cfg.blocks:
                    done.append(partial)
                    partial = None
            theirs = norm(final(done, partial))
        else:
            h = x
            for layer in layers:
                h, v0, _ = layer(h, rope, global_mask=mask, v0=v0)
            theirs = norm(h)
    # rows of invalid queries are never read by the controller; compare every valid token
    difference = (ours - theirs)[valid].abs().max()
    return {'depth': depth, 'blocks': blocks, 'max_abs_difference': float(difference), 'identical_state_dicts': True,
            'pass': bool(difference < 1e-5)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--upstream', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    model = args.upstream / 'model.py'
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        print(f'model.py is not the pinned upstream file ({digest})')
        return 2
    upstream = load(model)
    cases = [compare(upstream, 'residual', 2), compare(upstream, 'residual', 3), compare(upstream, 'attn_res', 2),
             compare(upstream, 'attn_res', 4)]
    out = {'upstream_repository': 'https://github.com/CyberTofue/Superintelligence-1', 'commit': COMMIT,
           'model_sha256': digest, 'license': 'Apache-2.0', 'torch': torch.__version__, 'cases': cases,
           'adaptations': ['no rotary positions and no causal mask: tokens are a typed set, full valid-token attention',
                           'single-source Block Attention Residual returns the source without the zero-weighted '
                           'parameter term, so unused parameters keep grad None']}
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n')
    return 0 if all(c['pass'] for c in cases) else 1


if __name__ == '__main__':
    raise SystemExit(main())
