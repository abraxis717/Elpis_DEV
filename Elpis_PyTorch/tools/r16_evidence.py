"""R16D: what an evidence interpreter can recover from the selected record, by representation. Each variant reads
the same frozen byte embeddings through its own byte adapter and predicts every distinction; identities are
predicted by pointing into the embedding table, so identities never seen in training can be scored.

  two_field     value bytes 24 and 25 (the R15 field)
  value_span    the complete value span, bytes 24..31
  record        all 32 record bytes
  learned_span  a summary of the record chooses, per field, which of the 32 positions to copy (ordered selection)
  schema        the exact fields, extracted by the known layout (diagnostic upper bound)

python -B tools/r16_evidence.py --out evidence/R16/EVIDENCE_REPRESENTATION.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from elpis_unified import TowerConfig, UnifiedTower                             # noqa: E402
from elpis_unified.native import tasks                                          # noqa: E402
from elpis_unified.relational import RelationalConfig                           # noqa: E402

KINDS = (tasks.T_END, tasks.T_REF, tasks.T_MOVED, tasks.T_NOTE, tasks.T_NOT, tasks.T_FLAG)
SEEN, UNSEEN = tuple(tasks.NAMES), tuple(tasks.UNSEEN)
FIELDS = ('source_1', 'source_2', 'relation', 'kind', 'dest_1', 'dest_2')
VARIANTS = ('two_field', 'value_span', 'record', 'learned_span', 'schema')       # schema: exact, not learned
BYTE, WIDTH = 16, 96


def records(g, n: int, names: tuple) -> tuple:
    """``(bytes [n, 32], targets [n, 6])``: identities of one or two bytes, a relation, a kind and a destination."""
    pick = lambda pool: torch.tensor(pool)[torch.randint(len(pool), (n,), generator=g)]                  # noqa: E731
    two = torch.rand(n, generator=g) < 0.5
    source = torch.stack((pick(names), torch.where(two, pick(names), 0)), 1)
    dest = torch.stack((pick(names), torch.where(torch.rand(n, generator=g) < 0.5, pick(names), 0)), 1)
    relation = pick((tasks.REL1, tasks.REL2))
    kind = torch.randint(len(KINDS), (n,), generator=g)
    out = torch.zeros(n, 32, dtype=torch.long)
    out[:, :8] = torch.tensor(list(tasks.fx.NAMESPACE))
    out[:, 8:16] = torch.where(two[:, None], torch.cat((source, torch.zeros(n, 6, dtype=torch.long)), 1),
                               source[:, :1].expand(-1, 8))
    out[:, 16:24] = relation[:, None]                                   # (absent fields are zero bytes)
    out[:, 24] = torch.tensor(KINDS)[kind]
    out[:, 25:27] = dest
    target = torch.stack((source[:, 0], source[:, 1], relation, kind, dest[:, 0], dest[:, 1]), 1)
    return out, target


class Reader(nn.Module):
    def __init__(self, variant: str, dim: int):
        super().__init__()
        self.variant = variant
        self.byte = nn.Linear(dim, BYTE, bias=False)
        width = {'two_field': 2 * BYTE, 'value_span': 8 * BYTE, 'record': 32 * BYTE,
                 'learned_span': 32 * BYTE}[variant]
        if variant == 'learned_span':                       # per field: which position to copy
            self.position = nn.Parameter(torch.randn(32, BYTE) * 0.3)
            self.query = nn.Linear(WIDTH, (len(FIELDS) - 1) * BYTE)
        self.trunk = nn.Sequential(nn.Linear(width, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU())
        self.kind = nn.Linear(WIDTH, len(KINDS))
        self.point = nn.ModuleDict({f: nn.Linear(WIDTH, dim) for f in FIELDS if f != 'kind'})

    def forward(self, emb: torch.Tensor, x: torch.Tensor) -> dict:
        code = self.byte(emb[x]) * (x > 0)[..., None]                                                   # [n, 32, b]
        if self.variant == 'two_field':
            seen = code[:, 24:26]
        elif self.variant == 'value_span':
            seen = code[:, 24:32]
        else:
            seen = code
        h = self.trunk(seen.flatten(1))
        out = {'kind': self.kind(h)}
        if self.variant == 'learned_span':                  # position logits; the byte there is the answer
            query = self.query(h).reshape(len(x), -1, BYTE)
            scores = torch.einsum('nfb,npb->nfp', query, code + self.position)
            for i, f in enumerate(f for f in FIELDS if f != 'kind'):
                out[f] = scores[:, i]
            return out
        unit = F.normalize(emb, dim=-1)
        for f, head in self.point.items():
            out[f] = F.normalize(head(h), dim=-1) @ unit.T * 20
        return out


def fit(variant: str, emb: torch.Tensor, steps: int, seed: int) -> Reader:
    torch.manual_seed(seed)
    model = Reader(variant, emb.shape[1])
    g = torch.Generator().manual_seed(seed)
    optim = torch.optim.AdamW(model.parameters(), lr=4e-3)
    for _ in range(steps):
        x, target = records(g, 256, SEEN)
        out = model(emb, x)
        loss = 0
        for i, f in enumerate(FIELDS):
            if variant == 'learned_span' and f != 'kind':   # any position holding the right byte
                holds = x == target[:, i:i + 1]
                loss = loss - torch.logsumexp(F.log_softmax(out[f], -1).masked_fill(~holds, float('-inf')), -1).mean()
            else:
                loss = loss + F.cross_entropy(out[f], target[:, i])
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model


@torch.no_grad()
def measure(model: Reader, emb: torch.Tensor, names: tuple, seed: int) -> dict:
    x, target = records(torch.Generator().manual_seed(seed), 4096, names)
    out = model(emb, x)
    value = lambda f: (x.gather(1, out[f].argmax(-1, keepdim=True))[:, 0]                             # noqa: E731
                       if model.variant == 'learned_span' and f != 'kind' else out[f].argmax(-1))
    right = torch.stack([value(f) == target[:, i] for i, f in enumerate(FIELDS)], 1)
    return {**{f: round(float(right[:, i].float().mean()), 4) for i, f in enumerate(FIELDS)},
            'all_fields': round(float(right.all(1).float().mean()), 4)}


def exact(names: tuple, seed: int) -> dict:
    """The schema-assisted diagnostic: every field read at its known place (no learning)."""
    x, target = records(torch.Generator().manual_seed(seed), 4096, names)
    kind = torch.tensor(KINDS)[None, :].eq(x[:, 24:25]).float().argmax(-1)
    got = torch.stack((x[:, 8], torch.where(x[:, 10] == 0, x[:, 9], 0), x[:, 16], kind, x[:, 25], x[:, 26]), 1)
    right = got == target
    return {**{f: round(float(right[:, i].float().mean()), 4) for i, f in enumerate(FIELDS)},
            'all_fields': round(float(right.all(1).float().mean()), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1500)
    args = parser.parse_args()
    torch.set_num_threads(1)
    emb = UnifiedTower(TowerConfig(seed=1, relational=RelationalConfig(dense_hidden=64))).core.backbone.embed.weight
    emb = emb.detach()
    report = {'fields': list(FIELDS), 'steps': args.steps, 'variants': {}}
    for k, variant in enumerate(VARIANTS):
        if variant == 'schema':
            report['variants'][variant] = {'seen': exact(SEEN, 101), 'unseen': exact(UNSEEN, 102), 'parameters': 0}
            continue
        model = fit(variant, emb, args.steps, 11 + k)
        report['variants'][variant] = {'seen': measure(model, emb, SEEN, 101), 'unseen': measure(model, emb, UNSEEN, 102),
                                       'parameters': sum(p.numel() for p in model.parameters())}
        print(variant, report['variants'][variant]['seen'], 'unseen', report['variants'][variant]['unseen']['all_fields'],
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
