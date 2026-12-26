"""Row-exact batched execution of the canonical operators.

A batched call of the canonical code is not bit-identical to the same call made
for each item alone, for two reasons on CPU:

* ``torch.nn.functional.linear`` (MKL sgemm) chooses its kernel by row count;
* element-wise sigmoid, silu and softplus vectorize the leading multiple of the
  host's vector block of each contiguous tensor and run the rest in scalar code,
  so which kernel an element gets depends on how many items share the tensor.

Inside ``RowExact`` every batched call is computed the way each item would be
computed alone: one matrix product per item (``bmm`` with the expanded weight;
items are the leading dimension) and, for element-wise ops, each item's
vectorized head and scalar tail. Everything else the canonical operators use
(batched matmul, convolution, RMS / layer norm, softmax, attention) is already
item-exact. The unchanged canonical code therefore runs batched with identical
results; nothing is re-implemented.

``vector_block`` calibrates the host and ``self_check`` compares batched against
per-item results for each operator class. The runtime refuses exact batching on
a host where the check fails. Qualified for CPU float32 and float64 only.
"""
from __future__ import annotations

import functools

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

_ELEMENTWISE = (torch.sigmoid, torch.Tensor.sigmoid, F.silu, F.softplus)


def _strided(t: torch.Tensor) -> torch.Tensor:
    """The same values in a non-contiguous layout, which element-wise kernels process in scalar code."""
    return torch.stack((t, t), -1)[..., 0]


@functools.lru_cache(maxsize=4)
def vector_block(dtype: torch.dtype = torch.float32) -> int:
    """Smallest contiguous size at which element-wise kernels vectorize on this host (0: no difference).

    Registers hold half as many float64 values, so each dtype is calibrated."""
    base = torch.randn(4096, generator=torch.Generator().manual_seed(0), dtype=dtype)
    scalar, vector = torch.sigmoid(_strided(base)), torch.sigmoid(base)
    differ = (scalar != vector).nonzero().flatten().tolist()
    if not differ:
        return 0
    for size in (4, 8, 16, 32, 64, 128, 256):
        if any(float(torch.sigmoid(base[at - at % size:at - at % size + size].clone())[at % size]) == float(vector[at])
               for at in differ[:64]):
            return size
    return 512


def _linear_per_item(x, weight, bias):
    n = x.shape[0]
    flat, w = x.reshape(n, -1, x.shape[-1]), weight.t().unsqueeze(0).expand(n, -1, -1)
    if bias is None:
        y = torch.bmm(flat, w)
    else:                               # bias inside the BLAS call, as the single-item linear does
        y = torch.baddbmm(bias.expand(n, flat.shape[1], -1), flat, w)
    return y.reshape(*x.shape[:-1], weight.shape[0])


def _elementwise_per_item(op, x, block):
    n, m = x.shape[0], x[0].numel()
    if m % block == 0:
        return op(x)                    # every element of every item is vectorized either way
    if m < block:
        return op(_strided(x))          # every element is scalar either way
    flat = x.reshape(n, m)
    head = m - m % block
    return torch.cat((op(flat[:, :head]), op(_strided(flat[:, head:]))), 1).reshape(x.shape)


class RowExact(TorchFunctionMode):
    """Compute every batched ``linear`` / narrow element-wise call item by item (same results, one call)."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear:
            x = args[0]
            if x.dim() >= 2 and x.shape[0] > 1:
                bias = args[2] if len(args) > 2 else kwargs.get('bias')
                return _linear_per_item(x, args[1] if len(args) > 1 else kwargs['weight'], bias)
        elif func in _ELEMENTWISE and len(args) == 1 and not kwargs.get('inplace', False) \
                and set(kwargs) <= {'inplace'}:
            x = args[0]
            if x.dim() >= 2 and x.shape[0] > 1:
                block = vector_block(x.dtype)
                if block:
                    return _elementwise_per_item(func, x, block)
        return func(*args, **kwargs)


@functools.lru_cache(maxsize=2)
def self_check(dtype: torch.dtype = torch.float32, device: str = 'cpu') -> dict:
    """Batched-in-mode against per-item results for every operator class the kernels rely on."""
    g = torch.Generator().manual_seed(1)
    rand = lambda *s: torch.randn(*s, generator=g, dtype=dtype).to(device)             # noqa: E731
    failures = []

    def same(name, fn, x):
        single = torch.cat([fn(x[i:i + 1]) for i in range(len(x))])
        with RowExact():
            batched = fn(x)
        if not torch.equal(single, batched):
            failures.append(f'{name}: max error {float((single - batched).abs().max()):.2e}')

    for din, dout, bias in ((128, 128, False), (128, 8, True), (128, 4, True), (384, 256, True), (128, 512, False),
                            (256, 128, False), (64, 384, True), (32, 32, False)):
        w, b = rand(dout, din), rand(dout) if bias else None
        for n in (2, 3, 17, 64):
            same(f'linear {din}->{dout} n={n}', lambda t: F.linear(t, w, b), rand(n, din))
            same(f'linear {din}->{dout} n={n} chunk', lambda t: F.linear(t, w, b), rand(n, 5, din))
    for op in (torch.sigmoid, F.silu, F.softplus):
        for width in (1, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 64, 96, 100, 256):
            for n in (2, 5, 33):
                same(f'{op.__name__} width={width} n={n}', op, rand(n, 1, width))
    conv = torch.nn.Conv1d(16, 16, 4, groups=16, bias=False).to(device=device, dtype=dtype)
    same('depthwise conv1d', conv, rand(9, 16, 8))
    state, key = rand(9, 4, 32, 32), rand(9, 4, 1, 32)
    with RowExact():
        batched = key @ state.transpose(-1, -2)
    if not torch.equal(batched, torch.cat([key[i:i + 1] @ state[i:i + 1].transpose(-1, -2) for i in range(9)])):
        failures.append('batched state read')
    return {'ok': not failures, 'vector_block': vector_block(dtype), 'failures': failures[:20]}
