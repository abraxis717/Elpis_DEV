"""Temporary CI diagnostic (never merged): q17's 'vectorized mixture equals the row-by-row loop', same inputs."""
import hashlib
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'qualification'), str(ROOT / 'qualification/suites')]
from q17_relational_control import loop_read  # noqa: E402
from elpis_unified.native import r17  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)
cfg = r17.R17Config(reader='composer', mix='conditional', typed_keys=True)
reader = r17.Reader(64, 64, cfg)
with torch.no_grad():
    reader.types.normal_(std=0.3)
    reader.gain.normal_(1.0, 0.2)
    reader.q0.normal_()
n, K = 6, r17.K
u, X = torch.randn(n, 64), torch.randn(n, K, 64)
valid = torch.rand(n, K) < 0.6
valid[0], valid[1] = False, False
valid[1, 3] = True
reader(u, X, valid, u, torch.arange(K).expand(n, K))
safe = r17.sanitize(X, valid)
keys = r17.rms(safe) * reader.gain + reader.types[None]
q = reader.q0 + reader.Bq(reader.Aq(u))
weights = r17.masked_softmax(torch.einsum('nd,nkd->nk', q, keys), valid)
value = torch.einsum('nk,nkd->nd', weights, safe)
looped = loop_read(torch, q, keys, safe, valid)
diff = (value - looped).abs().max().item()
digest = lambda t: hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:10]
print(f"{os.environ.get('PROBE', '?'):26s} isa={torch.backends.cpu.get_cpu_capability():7s} diff={diff:.3g} "
      f"{'ok  ' if diff <= 1e-6 else 'OVER'} value={digest(value)} looped={digest(looped)} q={digest(q)} keys={digest(keys)}")
