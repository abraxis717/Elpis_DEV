"""R16E: addressing variants on the frozen ERSA delta recurrence, with an oracle controller, so that limits of the
operator and addressing are measured apart from limits of the learned controller.

A  modulo     column 2 + byte % 16 (R14 reference); a two-byte identity is addressed by its last byte
B  slots      16 identity tags, exact, least-recently-written replacement (tags of one or two bytes)
C  learned    a unit key in the 16 address columns from a learned code per byte (two bytes: codes added)
D  hybrid     exact slot per identity, a learned relation -> head route (one byte value per head chunk)
E  temporal   a learned unit key composed from the displaced pair with its own code per position (order kept)

C and E are trained here on a recall objective over random identity sets (bytes 65..200; 201..255 unseen).

The second mode measures a trained controller on test episodes (gate precision and recall, operand accuracy and
whether the recalled byte is the labelled one), so controller limits are reported apart from operator limits.

python -B tools/r16_memory.py --out evidence/R16/ASSOCIATIVE_ADDRESSING.json
python -B tools/r16_memory.py --controller CACHE --r13 DIR --arm ARM --out evidence/R16/MEMORY_CONTROLLER.json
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

from elpis_tower.components.ersa.kernel import delta_step, read_cells          # noqa: E402
from elpis_unified import TowerConfig, UnifiedTower                             # noqa: E402
from elpis_unified.native import memory                                         # noqa: E402
from elpis_unified.relational import RelationalConfig                           # noqa: E402

HEADS, VALUE, WIDTH, GAIN = memory.HEADS, memory.VALUE, memory.WIDTH, memory.GAIN
TRAIN_BYTES, UNSEEN_BYTES = (65, 201), (201, 256)


class Dense(nn.Module):
    """Learned unit keys in the address columns, composed from the identity's bytes."""

    def __init__(self, ordered: bool):
        super().__init__()
        self.ordered = ordered
        self.codes = nn.ModuleList([nn.Embedding(256, 16) for _ in range(2 if ordered else 1)])

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids [N, arity]`` -> ``[N, WIDTH]``."""
        if self.ordered:
            total = sum(self.codes[i % 2](ids[:, i]) for i in range(ids.shape[1]))
        else:
            total = sum(self.codes[0](ids[:, i]) for i in range(ids.shape[1]))
        return F.pad(F.normalize(total, dim=-1), (2, 0))


def one_key(column: torch.Tensor) -> torch.Tensor:
    return memory.one_hot(column)


class Store:
    """One variant's bank over a batch of independent sequences."""

    def __init__(self, variant: str, batch: int, embedding: torch.Tensor, model=None, route=None):
        self.variant, self.emb, self.model, self.route = variant, embedding, model, route
        self.state = torch.zeros(batch, HEADS, VALUE, WIDTH)
        self.tags = [dict() for _ in range(batch)]                  # identity -> slot
        self.order = [list() for _ in range(batch)]

    def keys(self, ids: torch.Tensor, write: bool) -> torch.Tensor:
        if self.variant == 'modulo':
            return one_key(2 + ids[:, -1] % 16)
        if self.variant in ('learned', 'temporal'):
            return self.model(ids)
        columns = []
        for row, identity in enumerate(ids.tolist()):
            name = tuple(identity[:1] if self.variant == 'hybrid' else identity)
            slot = self.tags[row].get(name)
            if slot is None and write:
                if len(self.tags[row]) >= 16:                        # least recently written
                    old = self.order[row].pop(0)
                    slot = self.tags[row].pop(old)
                else:
                    slot = next(s for s in range(16) if s not in self.tags[row].values())
                self.tags[row][name] = slot
            if write and slot is not None:
                if name in self.order[row]:
                    self.order[row].remove(name)
                self.order[row].append(name)
            columns.append(-1 if slot is None else 2 + slot)
        return one_key(torch.tensor(columns))

    def heads(self, ids: torch.Tensor) -> torch.Tensor:
        """``[B, HEADS]`` gates: all heads, or the relation's head for the hybrid."""
        if self.variant != 'hybrid' or ids.shape[1] < 2:
            return torch.ones(len(ids), HEADS)
        return F.one_hot(self.route[ids[:, 1]], HEADS).float()

    def step(self, ids, value=None, *, erase=False):
        """Write ``value`` (bytes ``[B]``), erase, or read (``value`` None and not erase) identity ``ids``."""
        write = value is not None
        key = self.keys(ids, write)[:, None, :].expand(-1, HEADS, -1)
        gate = self.heads(ids)
        if write or erase:
            chunks = (GAIN * self.emb[value if write else torch.zeros(len(ids), dtype=torch.long)])
            self.state = delta_step(self.state, key, chunks.reshape(-1, HEADS, VALUE),
                                    retain=torch.ones(len(ids), HEADS), erase=gate, write=gate * write)
            return None
        out = read_cells(self.state, key) * gate[..., None]
        return out.reshape(len(ids), -1) / GAIN

    def decode(self, read: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """The recalled byte (-1 when the read is empty)."""
        emb = self.emb
        if self.variant == 'hybrid' and ids.shape[1] >= 2:
            chunk = self.route[ids[:, 1]]
            sims = torch.stack([F.normalize(read[i].reshape(HEADS, VALUE)[chunk[i]], dim=0)
                                @ F.normalize(emb.reshape(256, HEADS, VALUE)[:, chunk[i]], dim=-1).T
                                for i in range(len(read))])
        else:
            sims = F.normalize(read, dim=-1) @ F.normalize(emb, dim=-1).T
        return torch.where(read.abs().sum(-1) > 1e-6, sims.argmax(-1), -1)


def identities(g, batch: int, count: int, arity: int, low: int, high: int, *, colliding=False) -> torch.Tensor:
    out = []
    for _ in range(batch):
        seen: set = set()
        base = int(torch.randint(0, 16, (), generator=g))
        while len(seen) < count:
            if colliding:                                             # distinct identities, same byte % 16
                last = low + (base - low) % 16 + 16 * int(torch.randint(0, (high - low) // 16, (), generator=g))
                item = tuple(int(torch.randint(low, high, (), generator=g)) for _ in range(arity - 1)) + (last,)
            else:
                item = tuple(int(torch.randint(low, high, (), generator=g)) for _ in range(arity))
            seen.add(item)
        out.append(list(seen))
    return torch.tensor(out)                                          # [batch, count, arity]


def train_dense(model: Dense, emb: torch.Tensor, arity: int, steps: int, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for step in range(steps):
        load = 1 + step % 16
        ids = identities(g, 24, load, arity, *TRAIN_BYTES)
        values = torch.randint(0, 256, (24, load), generator=g)
        store = Store('learned', 24, emb, model)
        for i in range(load):
            store.step(ids[:, i], values[:, i])
        reads = torch.stack([store.step(ids[:, i]) for i in range(load)], 1)
        logits = F.normalize(reads, dim=-1) @ F.normalize(emb, dim=-1).T * 20
        opt.zero_grad()
        F.cross_entropy(logits.reshape(-1, 256), values.reshape(-1)).backward()
        opt.step()


@torch.no_grad()
def measure(variant: str, emb: torch.Tensor, arity: int, model=None, route=None, seed: int = 9) -> dict:
    g = torch.Generator().manual_seed(seed)
    B = 64

    def store():
        return Store(variant, B, emb, model, route)

    def fill(s, ids, values):
        for i in range(ids.shape[1]):
            s.step(ids[:, i], values[:, i])

    def read(s, ids):
        return torch.stack([s.decode(s.step(ids[:, i]), ids[:, i]) for i in range(ids.shape[1])], 1)

    out: dict = {'recall_by_load': {}, 'saturation_by_load': {}}
    for load in (1, 2, 4, 8, 12, 16, 24):
        for name, (low, high), kw in (('seen', TRAIN_BYTES, {}), ('unseen', UNSEEN_BYTES, {}),
                                      ('colliding', TRAIN_BYTES, {'colliding': True})):
            if name == 'colliding' and load > 8:
                continue
            if load > (high - low) ** arity:
                continue
            ids = identities(g, B, load, arity, low, high, **kw)
            values = torch.randint(0, 256, (B, load), generator=g)
            s = store()
            fill(s, ids, values)
            got = read(s, ids)
            out['recall_by_load'].setdefault(name, {})[load] = round(float((got == values).float().mean()), 4)
            if name == 'seen':
                out['saturation_by_load'][load] = round(float(s.state.flatten(1).norm(dim=-1).mean()), 2)
    ids = identities(g, B, 8, arity, *TRAIN_BYTES)
    values = torch.randint(0, 256, (B, 8), generator=g)
    s = store()
    fill(s, ids, values)
    fresh = (values[:, 0] + 1) % 256
    s.step(ids[:, 0], fresh)                                          # replace one binding
    got = read(s, ids)
    out['replacement_correct'] = round(float((got[:, 0] == fresh).float().mean()), 4)
    out['unrelated_preserved_after_replacement'] = round(float((got[:, 1:] == values[:, 1:]).float().mean()), 4)
    for i in (1, 2):
        s.step(ids[:, i], erase=True)
    got = read(s, ids)
    out['erasure_recall'] = round(float((got[:, 1:3] != values[:, 1:3]).float().mean()), 4)
    out['unrelated_preserved_after_erasure'] = round(float((got[:, 3:] == values[:, 3:]).float().mean()), 4)
    retention = {}
    for horizon in (16, 64, 128, 512):
        ids = identities(g, B, 4, arity, *TRAIN_BYTES)
        values = torch.randint(0, 256, (B, 4), generator=g)
        s = store()
        fill(s, ids, values)
        others = identities(g, B, 4, arity, *TRAIN_BYTES)
        for t in range(horizon):                                      # other bindings rewritten along the way
            if t % 8 == 0:
                s.step(others[:, t // 8 % 4], torch.randint(0, 256, (B,), generator=g))
        retention[horizon] = round(float((read(s, ids) == values).float().mean()), 4)
    out['retention'] = retention
    out['metadata_bytes_per_drone'] = {'modulo': 0, 'slots': 16 * (8 + 8), 'learned': 0, 'temporal': 0,
                                       'hybrid': 16 * (8 + 8)}[variant]
    return out


FAMILIES = ('register_lookup', 'delayed', 'register', 'assoc', 'overwrite', 'erase', 'retain', 'held', 'pair')


@torch.no_grad()
def controller(args) -> None:
    """The trained memory interface on test episodes of every memory family."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import r16_experiments as experiments
    from elpis_unified.native import engine, tasks
    from elpis_unified.relational import faculties as ops
    report = {'arm': args.arm, 'bank_bytes_per_drone': HEADS * VALUE * WIDTH * 4, 'seeds': {}}
    for seed in (int(x) for x in args.seeds.split(',')):
        tower, _ = experiments.load(args.controller, args.arm, seed, args.r13)
        nat, emb = tower.relational.native, tower.core.backbone.embed.weight
        out: dict = {}
        for k, family in enumerate(FAMILIES):
            options = {'load': 4} if family in ('assoc', 'overwrite', 'erase') else {}
            ep = tasks.make(family, tasks.episode_seed(seed, 'test', 80_000 + k), 64, **options)
            B, T = ep.x.shape
            h = ops.orient(tower, ep.x, ep.signal)[0].reshape(B * T, -1)
            x3 = torch.stack((ep.x, F.pad(ep.x[:, :-1], (1, 0)), F.pad(ep.x[:, :-2], (2, 0))), -1).reshape(B * T, 3)
            logits = {n: v.reshape(B, T, *v.shape[1:]) for n, v in nat.memory_ops(emb, h, x3).items()}
            gold, care = ep.ops, ep.memory_care
            entry: dict = {}
            for gate in ('write', 'erase', 'read'):
                want, got = gold[gate] & care, (logits[gate] > 0) & care
                entry[gate] = {'precision': round(float((want & got).sum() / got.sum()), 4) if got.any() else None,
                               'recall': round(float((want & got).sum() / want.sum()), 4) if want.any() else None}
            for operand, gate in (('key', 'write'), ('value', 'write'), ('read_key', 'read')):
                where = gold[gate] & care
                entry[operand + '_accuracy'] = round(float((logits[operand].argmax(-1) == gold[operand])[where]
                                                           .float().mean()), 4) if where.any() else None
            for label, opt in (('served', engine.options()), ('labelled_controller', engine.options(oracle=('memory',)))):
                _, batch, info, _ = engine.prepare_episode(tower, ep, opt)
                recall = info['recall'].reshape(B, T)
                reads = gold['read'] & care
                entry[f'recall_is_answer_{label}'] = round(float((recall == ep.y)[reads & ep.mask].float().mean()), 4) \
                    if (reads & ep.mask).any() else None
            out[family] = entry
        report['seeds'][str(seed)] = out
        print(seed, 'controller measured', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--controller', type=Path, help='cache of trained native checkpoints')
    parser.add_argument('--r13', type=Path)
    parser.add_argument('--arm')
    parser.add_argument('--seeds', default='40001,7,123')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.controller:
        return controller(args)
    tower = UnifiedTower(TowerConfig(seed=1, relational=RelationalConfig(dense_hidden=64)))
    emb = tower.core.backbone.embed.weight.detach()
    route = torch.arange(256) % HEADS                                  # the relation's head (learned in training)
    report = {'operator': 'frozen delta_step / read_cells, private bank of 4 x 32 x 18',
              'variants': {}, 'trained_keys': {'steps': args.steps, 'bytes': list(TRAIN_BYTES)}}
    for arity, identity in ((1, 'one_byte'), (2, 'two_byte')):
        models = {}
        for name, ordered in (('learned', False), ('temporal', True)):
            if arity == 1 and name == 'temporal':
                continue
            torch.manual_seed(arity * 10 + ordered)
            models[name] = Dense(ordered)
            train_dense(models[name], emb, arity, args.steps, seed=arity)
        for variant in ('modulo', 'slots', 'learned', 'hybrid', 'temporal'):
            if variant == 'temporal' and arity == 1:
                continue
            report['variants'].setdefault(variant, {})[identity] = measure(
                variant, emb, arity, models.get(variant), route)
            print(identity, variant, report['variants'][variant][identity]['recall_by_load']['seen'], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
