"""R21 APRA audit: what the frozen APRA operator contributes to controlled operand tasks, and whether it is causal.

    python -B tools/r21_apra_audit.py --out FILE [--seed 7] [--steps 1500]

APRA (ooda_dev.apra.refine_state, frozen): a 384->256->128 MLP on (h, e, e*q(h)) with q a frozen 256->128 query,
output relative to the neutral state, gain 4, capped at 0.125 RMS(z). Tasks over 16 operand bytes, with operand pairs
held out from training. Arms: A supplied stimulation (the gold answer's embedding as evidence, nothing learned:
APRA as a channel); B learned stimulation, frozen interpretation; C fixed stimulation, learned interpretation; D
learned stimulation and interpretation; E one feed-forward operand head decoded directly (the shape of the existing
Act compute); F the parameters of D with APRA removed (stimulation feeds interpretation).
Causal tests on D: APRA output taken from another row, removed, the state exchanged, stimulation removed,
interpretation removed."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from elpis_unified import TowerConfig, UnifiedTower
from elpis_unified.relational import RelationalConfig
from elpis_unified.relational.faculties import capped
from ooda_dev.apra import neutral_state, refine_state

OPERANDS = list(range(48, 58)) + list(range(97, 103))          # 16 operand bytes
YES, NO = ord('y'), ord('n')
TASKS = ('comparison', 'equality', 'accumulation', 'difference', 'conditional', 'refinement', 'repeated_refinement',
         'revision')
SCALE = 8.0
HIDDEN = 128


def rms(x):
    return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


HELD = frozenset(torch.randperm(256, generator=torch.Generator().manual_seed(1))[:64].tolist())   # 16a + b


def sample(task: str, n: int, gen: torch.Generator, held: bool) -> tuple:
    """``(steps [n, K, 2] operand indices, flags [n, K], answer bytes [n])``; a fixed random quarter of the operand
    pairs is held out (every operand and answer value still occurs in training)."""
    pool = [(a, b) for a in range(16) for b in range(16) if (16 * a + b in HELD) == held]
    K = 3 if task == 'repeated_refinement' else 1
    pick = torch.tensor(pool)[torch.randint(0, len(pool), (n, K), generator=gen)]
    flags = torch.randint(0, 2, (n, K), generator=gen)
    a, b = pick[..., 0], pick[..., 1]
    ops = torch.tensor(OPERANDS)
    if task == 'comparison':
        out = ops[torch.maximum(a, b)[:, 0]]
    elif task == 'equality':
        same = torch.rand(n, generator=gen) < 0.5
        pick[:, 0, 1] = torch.where(same, a[:, 0], b[:, 0])
        out = torch.where(pick[:, 0, 0] == pick[:, 0, 1], YES, NO)
    elif task == 'accumulation':
        out = ops[(a + b)[:, 0] % 16]
    elif task == 'difference':
        out = ops[(a - b)[:, 0] % 16]
    elif task == 'conditional':
        out = ops[torch.where(flags[:, 0] == 1, a[:, 0], b[:, 0])]
    elif task == 'refinement':                       # keep the estimate a unless the evidence b is marked better
        out = ops[torch.where(flags[:, 0] == 1, b[:, 0], a[:, 0])]
    elif task == 'repeated_refinement':              # a running total refined by three pieces of evidence
        out = ops[pick[..., 0].sum(1) % 16]
    else:                                            # revision: replace the held a with b only when flagged
        out = ops[torch.where(flags[:, 0] == 1, b[:, 0], a[:, 0])]
    return pick, flags, out


class Arm(nn.Module):
    def __init__(self, tower, arm: str, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        core = tower.core
        self.core, self.act, self.arm = core, tower.act, arm
        self.emb = core.backbone.embed.weight.detach()
        self.ops = self.emb[torch.tensor(OPERANDS)]
        d = self.emb.shape[1]
        fixed = torch.randn(2 * d + 1, d) / (2 * d) ** 0.5
        self.register_buffer('fixed', fixed)
        self.stim = nn.Sequential(nn.Linear(2 * d + 1, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, d))
        self.interpret = nn.Sequential(nn.Linear(d, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, d))
        anchor = torch.zeros(d)
        anchor[0] = 1.0
        self.register_buffer('anchor', anchor * d ** 0.5)

    def learned(self) -> list:
        parts = {'A': (), 'B': (self.stim,), 'C': (self.interpret,), 'D': (self.stim, self.interpret),
                 'E': (self.stim,), 'F': (self.stim, self.interpret)}[self.arm]
        return [p for m in parts for p in m.parameters()]

    def forward(self, pick, flags, gold=None, ablate: str | None = None):
        n = pick.shape[0]
        anchor = self.anchor.expand(n, -1)
        z = anchor
        state = anchor
        neutral = neutral_state(self.core, anchor)
        for k in range(pick.shape[1]):
            inputs = torch.cat((self.ops[pick[:, k, 0]], self.ops[pick[:, k, 1]], flags[:, k, None].float()), 1)
            if self.arm == 'A':
                evidence = self.emb[gold]
            elif self.arm == 'C':
                evidence = inputs @ self.fixed
            else:
                evidence = self.stim(inputs)
            if ablate == 'no_stimulation':
                evidence = torch.zeros_like(evidence)
            if self.arm in ('E', 'F'):
                state = state + evidence if pick.shape[1] > 1 else evidence
                continue
            h = state if pick.shape[1] > 1 else anchor
            new = refine_state(self.core, h, capped(evidence, h, 1.0))
            if ablate == 'apra_removed':
                new = h
            elif ablate == 'apra_other_row':
                new = new.roll(1, 0)
            if ablate == 'state_exchanged' and k + 1 < pick.shape[1]:
                new = new.roll(1, 0)
            state = new
        delta = state - (neutral if self.arm not in ('E', 'F') else 0)
        if self.arm in ('A', 'B', 'E') or ablate == 'no_interpretation':
            latent = delta
        else:
            latent = self.interpret(rms(delta))
        return self.act(rms(latent)) * SCALE


def accuracy(model, task, gen, ablate=None, n=2048) -> float:
    pick, flags, y = sample(task, n, gen, held=True)
    with torch.no_grad():
        return float((model(pick, flags, y, ablate).argmax(-1) == y).float().mean())


def study(tower, task: str, arm: str, seed: int, steps: int) -> dict:
    model = Arm(tower, arm, seed)
    params = model.learned()
    gen = torch.Generator().manual_seed(seed * 17 + 1)
    started = time.time()
    if params:
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.01)
        for step in range(steps):
            pick, flags, y = sample(task, 256, gen, held=False)
            loss = F.cross_entropy(model(pick, flags, y), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    ev = torch.Generator().manual_seed(12345)
    out = {'held_out_accuracy': round(accuracy(model, task, ev), 4),
           'learned_parameters': sum(p.numel() for p in params), 'seconds': round(time.time() - started, 1)}
    if arm == 'D':
        out['causal'] = {a: round(accuracy(model, task, torch.Generator().manual_seed(12345), a), 4)
                         for a in ('apra_removed', 'apra_other_row', 'state_exchanged', 'no_stimulation',
                                   'no_interpretation') if a != 'state_exchanged' or task == 'repeated_refinement'}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--steps', type=int, default=1500)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    tower = UnifiedTower(TowerConfig(seed=a.seed, relational=RelationalConfig(dense_hidden=64)))
    tower.requires_grad_(False)
    core = tower.core.backbone
    frozen = hashlib.sha256(b''.join(v.numpy().tobytes() for v in core.state_dict().values())).hexdigest()
    report = {'seed': a.seed, 'steps': a.steps, 'operands': len(OPERANDS), 'held_out_pairs': 'randperm(256, seed 1)[:64] of 16a + b',
              'apra': {'state_width': core.embed.weight.shape[1],
                       'mlp_parameters': sum(x.numel() for x in core.apra.parameters()),
                       'query_parameters': sum(x.numel() for x in core.query.parameters()),
                       'gain': 4.0, 'cap': 0.125, 'recurrent': 'z_{k+1} = refine_state(core, z_k, e_k)'},
              'tasks': {}}
    for task in TASKS:
        report['tasks'][task] = {}
        for arm in 'ABCDEF':
            report['tasks'][task][arm] = study(tower, task, arm, a.seed, a.steps)
            print(task, arm, report['tasks'][task][arm]['held_out_accuracy'], flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + '\n')
    report['frozen_unchanged'] = frozen == hashlib.sha256(
        b''.join(v.numpy().tobytes() for v in core.state_dict().values())).hexdigest()
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
