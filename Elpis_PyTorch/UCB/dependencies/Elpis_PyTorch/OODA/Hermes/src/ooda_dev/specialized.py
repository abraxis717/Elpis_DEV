"""Exact single-position ERSA specialization (T=1).

Vendored verbatim-in-semantics from the authenticated W5B4/W5B7/W5C3 lineage
(recovered/ELPIS_OODA_W5C3B7_GRAPH_GUARD_COST/scan.py and conv.py; archive
SHA-256 2077c88756113e8af4a362bf2bd18d37a510504f7f12cb5ba1289c606d4fce22).

Arithmetic invariants established by W5B4 (scan_exact/immutable/finite, 36
FP32/64 cases) and W5B7 (conv_exact over 256 cases, tail immutability, finite):

* Width-four bias-free depthwise convolution replaced by an ordered chain of
  torch.addcmul operations: a0=w0*x(t-3); a1=addcmul(a0,w1,x(t-2));
  a2=addcmul(a1,w2,x(t-1)); y=addcmul(a2,w3,x(t)). Naive summation does NOT
  reproduce exact local arithmetic — preserve the ordered chain.
* Canonical matmul ordering preserved: u = w*v - (e*r)*(k @ S^T);
  read = r*(q @ S^T) + (q @ k^T) @ u; S' = r*S + u^T @ k.
* Protected columns 0,1,2 are zeroed in keys/queries and preserved in state.
* Old state is never mutated in place.
"""
from __future__ import annotations

import torch

from elpis_tower.components.ersa.kernel import chunked_scan, hard_sigmoid


def single(state, query, key, value, retain, erase, write):
    """Exact T=1 recurrence; algebraically identical to one chunked_scan step."""
    q, k, v = (x.transpose(1, 2) for x in (query, key, value))
    r, e, w = (x.transpose(1, 2) for x in (retain, erase, write))
    u = w[..., None] * v - (e * r)[..., None] * (k @ state.transpose(-1, -2))
    read = r[..., None] * (q @ state.transpose(-1, -2)) + (q @ k.transpose(-1, -2)) @ u
    return read.transpose(1, 2), r[..., -1, None, None] * state + u.transpose(-1, -2) @ k


def reduce4(x, t, w):
    """Exact width-four depthwise convolution for one new position."""
    p = t[:, 0] * w[:, 0]
    p = torch.addcmul(p, t[:, 1], w[:, 1])
    p = torch.addcmul(p, t[:, 2], w[:, 2])
    p = torch.addcmul(p, x[:, 0], w[:, 3])
    return p[:, None], torch.cat((t[:, 1:], x), 1)


def signals(mixer, x, tail):
    """Mixer signals with protected-column partitioning (canonical PartitionedMixer semantics)."""
    x, tail = reduce4(x, tail, mixer.conv.weight[:, 0, :])
    batch, length, _ = x.shape
    split = lambda a, d: a.view(batch, length, mixer.heads, d)  # noqa: E731
    q, k, v = split(mixer.q(x), mixer.key_dim), split(mixer.k(x), mixer.key_dim), split(mixer.v(x), mixer.value_dim)
    if mixer.key_norm:
        k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    gates = hard_sigmoid(mixer.gates(x)).view(batch, length, mixer.heads, -1)
    r, w = 1.0 - gates[..., 0], gates[..., 1]
    e = w if mixer.tie_erase else gates[..., 2]

    def active(z):
        z = torch.cat((torch.zeros_like(z[..., :3]), z[..., 3:]), -1)
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    return active(q), active(k), v, r, e, w, torch.sigmoid(mixer.og(x)), tail


def build_block_graph(mixer, block, *, dtype=torch.float32):
    """Traceable exact T=1 block transition: (x_emb, cells, tails) -> (y, cells', tails')."""

    def graph(x, c, t):
        q, k, v, r, e, w, o, tail = signals(mixer, block.norm(x), t)
        active = torch.cat((torch.zeros_like(c[..., :3]), c[..., 3:]), -1)
        read, nc = single(active, *(a.to(c.dtype) for a in (q, k, v, r, e, w)))
        read = read * torch.rsqrt(read.pow(2).mean(-1, keepdim=True) + 1e-6)
        x = x + mixer.out((read * o[..., None]).flatten(-2))
        return x + block.channel(block.channel_norm(x)), torch.cat((c[..., :3], nc[..., 3:]), -1), tail.to(c.dtype)

    return graph


def scan_checks():
    """W5B4 scan qualification re-run: exactness, immutability, finiteness."""
    gen = torch.Generator().manual_seed(415)
    count = error = 0
    exact = immutable = finite = True
    for dtype in (torch.float32, torch.float64):
        for batch in (1, 3):
            for scale in (1.0, 1e8, 1e-8):
                for gate in (0.0, 1.0, 0.37):
                    def rand(*shape):
                        return torch.randn(*shape, generator=gen, dtype=dtype) * scale
                    s = rand(batch, 4, 32, 32)
                    q = rand(batch, 1, 4, 32)
                    k = rand(batch, 1, 4, 32)
                    v = rand(batch, 1, 4, 32)
                    r = torch.full((batch, 1, 4), gate, dtype=dtype)
                    e = 1 - r
                    w = r
                    old = s.clone()
                    a = chunked_scan(s, q, k, v, r, e, w)
                    b = single(s, q, k, v, r, e, w)
                    exact &= all(torch.equal(x, y) for x, y in zip(a, b))
                    immutable &= torch.equal(old, s)
                    finite &= all(bool(torch.isfinite(x).all()) for x in a + b)
                    error = max(error, *(float((x - y).abs().max()) for x, y in zip(a, b)))
                    count += 1
    return {'scan_exact': exact, 'scan_immutable': immutable, 'scan_finite': finite,
            'cases': count, 'max_error': error}


def conv_checks(mixer):
    """W5B7 convolution qualification re-run against the real nn.Conv1d."""
    w = mixer.conv.weight[:, 0, :]
    gen = torch.Generator().manual_seed(416)
    exact = immutable = finite = True
    err = mismatches = 0
    n = 0
    for scale in (0.0, 1.0, 1e-8, 1e8):
        for _ in range(64):
            t = torch.randn(1, 3, 128, generator=gen) * scale
            x = torch.randn(1, 1, 128, generator=gen) * scale
            ts, xs = t.clone(), x.clone()
            a = mixer.conv(torch.cat((t, x), 1).transpose(1, 2)).transpose(1, 2)
            b, tail = reduce4(x, t, w)
            exact &= torch.equal(a, b)
            mismatches += int((a != b).sum())
            err = max(err, float((a - b).abs().max()))
            immutable &= torch.equal(t, ts) and torch.equal(x, xs) and torch.equal(tail, torch.cat((t[:, 1:], x), 1))
            finite &= bool(torch.isfinite(b).all())
            n += 1
    return {'conv_exact': exact, 'conv_tail_immutable': immutable, 'conv_finite': finite,
            'cases': n, 'max_error': err, 'mismatched_elements': mismatches}