"""Faithful model-owned PyTorch re-expression of the native TBCC TEMP policy.

Recovers `TBCC_R10B` temporal_policy.c / temporal_policy_simd.c semantics as a
device-independent nn.Module (buffers carry state; no learned parameters).
Deterministic volatile forecaster: 512-F32 history -> AR(1) + lag-selection ->
softmax over 5 EMA loss channels -> quantized scalar. Compute is float64 to
match the C `double` path; history is float32 like the C `float[512]`.

Native/PyTorch differential qualification: tests/TEMP_DIFF_QUAL.py
(native binding_fixture.so <-> Python shadow admission_reuse <-> this module).
"""
import math
import torch
from torch import nn


class _Record:
    """Mirrors native `record {int64 target, rev; double p[5]; unsigned mask}`."""
    __slots__ = ("target", "rev", "p", "mask")

    def __init__(self):
        self.target = None
        self.rev = None
        self.p = None
        self.mask = 0


class TempPolicy(nn.Module):
    """Bounded refresh policy, staged until owner admission. No target access or I/O."""

    def __init__(self):
        super().__init__()
        self.register_buffer("x", torch.zeros(512, dtype=torch.float32))
        self.register_buffer("loss", torch.zeros(5, dtype=torch.float64))
        self.register_buffer("q", torch.zeros(16, dtype=torch.float64))
        self.register_buffer("scale", torch.zeros((), dtype=torch.float64))
        self.has_q = False
        self.tick = -1
        self.rev = -1
        self.origin = -1
        self.matured = 0
        self.refreshes = 0
        self.reuses = 0
        self.finalized = 0
        self.rejected = 0
        self.ready = False
        self.staged = False
        self.new = False
        self.pending = [_Record() for _ in range(6)]

    # --- native tp_start -------------------------------------------------------
    def start(self, x, t, revision=0):
        x = torch.as_tensor(x, dtype=torch.float32)
        assert x.shape == (512,) and bool(torch.isfinite(x).all())
        assert t == self.tick + 1 and not self.ready and not self.staged
        assert isinstance(revision, int) and revision >= 0 and (self.rev < 0 or revision >= self.rev)
        changed = self.rev >= 0 and revision != self.rev
        if self.tick >= 0 and not changed:
            assert torch.equal(x[:-1], self.x[1:]), "history shift"
        if changed:
            self.has_q = False
            self.origin = -1
            for r in self.pending:
                r.target = None
            self.loss.zero_()
        if self.scale.item() == 0.0:
            self.scale.fill_(max(0.1, float(torch.std(x, unbiased=False).double())))
        rec = self.pending[t % 6]
        if rec.target is not None:
            assert rec.target == t and rec.rev == revision
            m = torch.tensor([(rec.mask >> i) & 1 for i in range(5)], dtype=torch.bool)
            self.loss[m] = 0.8 * self.loss[m] + 0.2 * torch.abs(float(x[-1]) - rec.p[m]) / self.scale
            self.matured += 1
            rec.target = None
            rec.p = None
            rec.mask = 0
        self.tick = t
        self.rev = revision
        self.x.copy_(x)
        self.ready = True
        self.new = changed or t % 8 == 0
        if self.new:
            self.has_q = False
            self.origin = -1
        return self.new

    # --- native tp_complete ----------------------------------------------------
    def complete(self, q):
        q = torch.as_tensor(q, dtype=torch.float64)
        assert self.new and not self.staged and not self.has_q
        assert q.shape == (16, 3) and bool(torch.isfinite(q).all())
        lo, mid, hi = q[:, 0], q[:, 1], q[:, 2]
        assert bool((lo <= mid).all()) and bool((mid <= hi).all())
        self.q.copy_(mid)
        self.origin = self.tick
        self.has_q = True
        self.refreshes += 1

    # --- native tp_predict -----------------------------------------------------
    def predict(self):
        assert self.ready and not self.staged
        rec = self.pending[self.tick % 6]
        assert rec.target is None, "pending slot occupied"
        xd = self.x.double()
        a, b = xd[448:511], xd[449:512]
        ma, mb = a.mean(), b.mean()
        ac = a - ma
        den = float(ac @ ac)
        num = float(ac @ (b - mb))
        rho = max(-0.99, min(0.99, num / den)) if den > 1e-12 else 0.0
        ar = float(xd[511])
        intercept = float(mb) - rho * float(ma)
        for _ in range(6):
            ar = intercept + rho * ar
        # Vectorized lag search: errs[l-8] = sum_i |x[448+i] - x[448-l+i]|.
        # argmin returns the first (smallest-l) minimum, matching the native
        # strict-< tie-break; identical semantics, far fewer dispatches.
        lags = torch.arange(8, 65, device=xd.device)
        pos = torch.arange(64, device=xd.device)
        idx = 448 - lags[:, None] + pos[None, :]
        errs = (xd[448:512][None, :] - xd[idx]).abs().sum(dim=1)
        lag = 8 + int(errs.argmin())
        last = float(xd[511])
        if self.has_q:
            delta = self.tick - self.origin
            assert 0 <= delta < 8
            age, r = delta, float(self.q[delta + 5])
            v1 = r if age == 0 else r + (last - float(self.q[age - 1])) * max(0.0, rho) ** 6
            vals = torch.tensor([r, v1, last, ar, float(xd[517 - lag])], dtype=torch.float64)
            first = 0
            if age > 0:
                self.reuses += 1
        else:
            age, r = -1, 0.0
            vals = torch.tensor([0.0, 0.0, last, ar, float(xd[517 - lag])], dtype=torch.float64)
            first = 2
        assert bool(torch.isfinite(vals).all())
        mn = self.loss[first:].min()
        w = torch.exp(-8.0 * (self.loss[first:] - mn))
        v = float((w * vals[first:]).sum() / w.sum())
        assert math.isfinite(v)
        rec.target = self.tick + 6
        rec.rev = self.rev
        rec.p = vals
        rec.mask = 0b11100 if first == 2 else 0b11111
        self.ready = False
        self.staged = True
        return v, age, (r if age >= 0 else None)

    # --- native tp_finalize ----------------------------------------------------
    def finalize(self, admitted):
        assert self.staged and isinstance(admitted, bool)
        if not admitted:
            self.pending[self.tick % 6].target = None
            self.pending[self.tick % 6].p = None
            self.pending[self.tick % 6].mask = 0
            if self.new:
                self.has_q = False
                self.origin = -1
            self.rejected += 1
        self.staged = False
        self.finalized += 1

    # --- native tp_view --------------------------------------------------------
    def view(self):
        meta = [self.tick, self.rev, self.origin, self.matured, self.refreshes,
                self.reuses, self.finalized, self.rejected, int(self.ready),
                int(self.staged), int(self.new), int(self.has_q)]
        q = self.q.detach().clone() if self.has_q else None
        return meta, self.loss.detach().clone(), self.scale.item(), q