"""R17 C: the upstream block-attention-residual operator against a row loop, a vectorized form and (optionally) the
pinned implementation, on outputs and gradients, plus the converter's static-query fold.

python -I -B tools/r17_upstream.py --out evidence/R17/UPSTREAM_PARITY.json [--pinned DIR]

``--pinned`` is a checkout of the pinned upstream repository. Only its RMSNorm and BlockAttnRes classes are
instantiated (model.py was read first); no upstream script runs and nothing else in Elpis needs the checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch

EPS = 1e-6
PIN = '078be52ccd99e4c573dd8d702293bd53bb841727'


def rms(x, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def loop(q, g, sources):
    """Spec form, position by position: stack M sources, gain-scaled RMS keys, softmax over M, raw values."""
    M, (B, T, D) = len(sources), sources[0].shape
    out = torch.empty(B, T, D)
    for b in range(B):
        for t in range(T):
            V = torch.stack([s[b, t].float() for s in sources])
            K = g.float() * rms(V)
            a = torch.softmax(torch.stack([(q.float() * K[m]).sum() for m in range(M)]), 0)
            out[b, t] = sum(a[m] * V[m] for m in range(M))
    return out.to(sources[0].dtype)


def vectorized(q, g, sources):
    V = torch.stack(sources)
    if len(sources) == 1:
        return sources[0] + (q.sum() + g.sum()).to(sources[0].dtype) * 0.0
    K = (rms(V.float()) * g.float()).to(V.dtype)
    a = torch.einsum('d,mbtd->mbt', q.float(), K.float()).softmax(0)
    return torch.einsum('mbt,mbtd->btd', a, V.float()).to(V.dtype)


def folded(q, g, sources):
    """The converter's form for a static query: q * g against keys without gain."""
    V = torch.stack(sources).float()
    a = torch.einsum('d,mbtd->mbt', (q * g).float(), rms(V)).softmax(0)
    return torch.einsum('mbt,mbtd->btd', a, V).to(sources[0].dtype)


def pinned_module(root: Path, dim: int, q, g):
    path = root / 'model.py'
    spec = importlib.util.spec_from_file_location('pinned_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    block = module.BlockAttnRes(dim)
    with torch.no_grad():
        block.query.copy_(q)
        block.key_norm.weight.copy_(g)
    return block, hashlib.sha256(path.read_bytes()).hexdigest()


def compare(q0, g0, base_sources, dtype, pinned: Path | None) -> dict:
    results, grads = {}, {}
    forms = {'loop': loop, 'vectorized': vectorized, 'converter_fold': folded}
    if pinned is not None:
        forms['pinned'] = None
    for name, fn in forms.items():
        q = q0.clone().requires_grad_(True)
        g = g0.clone().requires_grad_(True)
        sources = [s.to(dtype).clone().requires_grad_(True) for s in base_sources]
        if name == 'pinned':
            block, digest = pinned_module(pinned, q.numel(), q, g)
            out = block(sources[:-1], sources[-1])
            q, g = block.query, block.key_norm.weight
            results['pinned_sha256'] = digest
        else:
            out = fn(q, g, sources)
        out.float().pow(2).sum().backward()
        results[name] = out.detach().float()
        grads[name] = [q.grad.float() if q.grad is not None else None, g.grad.float() if g.grad is not None else None,
                       *[s.grad.float() for s in sources]]
    reference = results['loop']
    report = {}
    for name in forms:
        if name == 'loop':
            continue
        report[name] = {'output_max_error': float((results[name] - reference).abs().max()),
                        'gradient_max_error': max(float((a - b).abs().max()) for a, b in zip(grads[name], grads['loop'])
                                                  if a is not None and b is not None)}
    if 'pinned_sha256' in results:
        report['pinned_sha256'] = results['pinned_sha256']
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pinned', type=Path)
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    dim, B, T, M = 64, 2, 5, 4
    sources = [torch.randn(B, T, dim) for _ in range(M)]
    cases = {'random': (torch.randn(dim), torch.rand(dim) + 0.5), 'initial': (torch.zeros(dim), torch.ones(dim))}
    out = {'spec': 'K=g*V/rms(V); a=softmax_m(q.K); sum_m a_m V_m; FP32', 'eps': EPS, 'pinned_commit': PIN,
           'cases': {}}
    for name, (q, g) in cases.items():
        for dtype in (torch.float32, torch.bfloat16):
            out['cases'][f'{name}/{str(dtype).split(".")[-1]}'] = compare(q, g, sources, dtype, args.pinned)
    q, g = cases['initial']
    uniform = vectorized(q, g, sources)
    out['initial_query_is_uniform_mean'] = float((uniform - torch.stack(sources).mean(0)).abs().max())
    one = sources[0].clone()
    out['single_source_passthrough_exact'] = bool(torch.equal(vectorized(q, g, [one]), one))
    out['learned_scalars_at_41_sites_width_512'] = 41 * 2 * 512
    out['pinned'] = 'compared' if args.pinned is not None else 'BLOCKED: no checkout given'
    args.out.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out['cases'], indent=1))


if __name__ == '__main__':
    main()
