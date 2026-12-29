"""Corpus training, generation and the staged curriculum of a scaled model (R21 §25-27).

Byte loss reaches every learned part through the next-byte distribution (``scale.env``). Discrete operation choices get
credit two ways: a fading architectural prior (read the resident context under the visible byte pair, then predict),
and REINFORCE on the byte loss for autonomous, sampled steps. Local routers learn through their selected weights."""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import torch

from ..dispatch import executor
from ..dispatch.banks import OWNERS
from ..dispatch.r20 import train as r20
from ..native.engine import Losses
from ..native import harp, memory as ersa
from . import checkpoint as ckpt
from . import optimizers
from .corpus import Stream, context_pages
from .env import CorpusEnv, CorpusPrior, copy_table
from .experts import balance_loss, layers_of, set_mode, track, usage_report
from .runtime import ScaleTrainer, autocast, on
from .substrate import ScaledController, modules_of, owner_of

AUX = {'operation': 1.0, 'operand': 1.0, 'status': 0.25, 'orient_key': 0.0, 'orient_value': 0.0, 'orient_read': 0.0}


class Credit:
    """The scaled controller, recording each event's operation logits; while sampling, Gumbel noise makes the
    executor's argmax a sample of their softmax."""

    def __init__(self, controller: ScaledController, sample: bool, generator: torch.Generator):
        self.controller, self.sample, self.generator, self.logits = controller, sample, generator, []

    def initial(self, n):
        return self.controller.initial(n)

    def destination(self, name, h, valid):
        return self.controller.destination(name, h, valid)

    def __call__(self, *args):
        state, logits, h, hvalid = self.controller(*args)
        self.logits.append(logits)
        if self.sample:
            u = torch.rand(logits.shape, generator=self.generator).clamp(1e-9, 1 - 1e-9)
            logits = logits - torch.log(-torch.log(u)).to(logits.dtype)
        return state, logits, h, hvalid


class Carried:
    """What a session carries from byte to byte besides orientation and the SI context: the ERSA delta memory, the
    last retained commitment and the persistent objective (as in the R20 session). ``reset`` starts a new document."""

    def __init__(self, streams: int):
        self.memory = ersa.Bank(streams)
        self.commit = torch.zeros(streams, dtype=torch.long)
        self.objective = None

    def options(self) -> dict:
        return {'memory': self.memory, 'commit': self.commit, 'objective': self.objective}

    def keep(self, env) -> None:
        self.commit = env.commit_after.detach()
        after = env.objective_after
        self.objective = None if after is None else {k: v.detach() for k, v in after.items()}

    def reset(self, rows: torch.Tensor) -> None:
        self.memory.state[rows] = 0
        self.memory.tags[rows] = -1
        self.memory.age[rows] = 0
        self.commit = self.commit.clone()
        self.commit[rows] = 0
        if self.objective is not None:
            has = self.objective['has'].clone()
            has[rows] = False
            self.objective = {**self.objective, 'has': has}

    def state(self) -> dict:
        return {'memory': [self.memory.state, self.memory.tags, self.memory.age, self.memory.clock],
                'commit': self.commit, 'objective': self.objective}

    def load(self, state: dict, device) -> None:
        cells, tags, age, clock = state['memory']
        self.memory.state, self.memory.tags, self.memory.age = cells.to(device), tags.to(device), age.to(device)
        self.memory.clock = clock
        self.commit = state['commit'].to(device)
        self.objective = None if state['objective'] is None else {k: v.to(device)
                                                                 for k, v in state['objective'].items()}


def reset_orientation(tower, state, rows: torch.Tensor) -> None:
    """Start the frozen recurrent state of ``rows`` afresh."""
    fresh = tower.new_state(state.batch)
    for old, new in zip(state.cells, fresh.cells):
        old[rows] = new[rows]
    for old, new in zip(state.tails, fresh.tails):
        if old is not None:
            old[rows] = new[rows]
    if getattr(state, 'history', None) is not None:
        state.history[rows] = fresh.history[rows]


PRECISIONS = ('fp32', 'bf16')          # no fp16: its gradients overflow even at a loss scale of 1


@dataclasses.dataclass
class CorpusOptions:
    lr: float = 3e-4
    weight_decay: float = 0.01
    budget: int = 4                     # events per byte
    prior_steps: int = 500              # the prior's share of steps falls linearly to prior_floor
    prior_floor: float = 0.0
    reinforce: float = 0.1
    event_cost: float = 0.02            # nats per event in the reinforced objective
    accumulation: int = 1
    precision: str = 'fp32'
    optimizer: str = 'adamw'            # adamw | adamw-host | adafactor
    checkpointing: bool = False


class CorpusTrainer:
    def __init__(self, model, stream: Stream, options: CorpusOptions = CorpusOptions(), *, log: Path | None = None):
        self.model, self.tower, self.stream, self.options, self.log = model, model.tower, stream, options, log
        self.modules = modules_of(self.tower)
        self.names = [n for n, _ in self.modules.named_parameters()]
        self.tower.requires_grad_(False)
        self.modules.requires_grad_(True)
        self.device = next(self.modules.parameters()).device
        self.opt = optimizers.make(options.optimizer, self.modules.parameters(), lr=options.lr,
                                   weight_decay=options.weight_decay, device=str(self.device))
        with on(self.device):
            self.table = copy_table(self.tower)
            self.state = self.tower.new_state(stream.batch)
            self.carried = Carried(stream.batch)
        self.cache = None
        self.gen = torch.Generator(self.device).manual_seed(model.seed)
        if options.precision not in PRECISIONS:
            raise ValueError(f'precision must be one of {PRECISIONS}, not {options.precision!r}')
        self.step, self.micro, self.baseline = 0, 0, None
        self.balance = self.tower.relational.r21.cfg.balance
        self.last_update: dict = {}
        with on(self.device):
            track(self.tower.relational.r21)                               # rows served per expert, cumulative

    def utilization(self) -> dict:
        """Over the run so far: experts never routed and the least even layer's normalized load entropy."""
        report = usage_report(self.tower.relational.r21)
        used = [r for r in report.values() if r['rows']]
        return {'experts_never_used': sum(r['unused'] for r in report.values()),
                'load_entropy_min': min((r['load_entropy'] for r in used if r['experts'] > 1), default=None),
                'largest_share_max': max((r['max_share'] for r in used if r['experts'] > 1), default=None)}

    def prior_rate(self) -> float:
        o = self.options
        if o.prior_steps <= 0:
            return o.prior_floor
        return max(o.prior_floor, 1.0 - self.step / o.prior_steps)

    def context(self, chunk, h: torch.Tensor):
        """The SI workspace for this chunk, carrying the cache; a new document sees nothing before it."""
        si = self.tower.relational.r21['si']
        if 'context' not in si:
            return None
        if self.cache is not None and chunk.reset.any():
            for k, v, valid in self.cache:
                valid[chunk.reset] = False
        emb = self.tower.core.backbone.embed.weight.detach()
        out, self.cache = si['context'](chunk.window, h, emb, self.cache)
        return out

    def forward(self, chunk, *, teach: bool, sample: bool) -> dict:
        o = self.options
        if chunk.reset.any():
            reset_orientation(self.tower, self.state, chunk.reset.nonzero()[:, 0])
            self.carried.reset(chunk.reset.nonzero()[:, 0])
        with torch.no_grad():
            h = self.tower.orient(chunk.x, self.state)
        for layer in layers_of(self.tower.relational.r21):
            layer.collect = []
        with autocast(o.precision, self.device.type):
            context = self.context(chunk, h)
            env = CorpusEnv(self.tower, chunk.x, chunk.pages, h=h, window=chunk.window, context=context,
                            budget=o.budget, table=self.table, include=chunk.mask,
                            sample=self.gen if sample else None, **self.carried.options())
            controller = Credit(ScaledController(self.tower, o.checkpointing), sample, self.gen)
            teacher = CorpusPrior(env) if teach else None
            losses, trace = Losses(), []
            executor.run(controller, env, teacher=teacher, force_ops=1.0 if teach else 0.0, losses=losses,
                         trace=trace, generator=self.gen)
        self.carried.keep(env)
        mask = chunk.mask.reshape(-1)
        nll = -env.byte_logprob.gather(1, chunk.y.reshape(-1, 1))[:, 0]
        out = {'byte': nll[mask].mean()}
        for name in losses.items:
            weight = AUX.get(name, 0.0)
            if weight and (teach or name == 'status'):
                out[name] = weight * losses.mean(name)
        if sample and o.reinforce > 0:
            cost = nll.detach() + o.event_cost * env.events.float()
            mean = cost[mask].mean()
            base = mean if self.baseline is None else self.baseline
            advantage = cost - base
            total, count = 0.0, 0
            for logits, event in zip(controller.logits, trace):
                legal, choice, rows = event['legal'], event['choice'], event['rows']
                logp = torch.log_softmax(logits.float().masked_fill(~legal, float('-inf')), -1)
                picked = logp.gather(1, choice[:, None])[:, 0]
                total = total + (advantage[rows] * picked).sum()
                count += len(rows)
            for rows, picked in env.chosen:                       # the sampled operands of those events
                total = total + (advantage[rows] * picked).sum()
            out['reinforce'] = o.reinforce * total / max(1, count)
            self.baseline = float(mean) if self.baseline is None else 0.95 * self.baseline + 0.05 * float(mean)
        balance = balance_loss(self.tower.relational.r21)
        if balance is not None and self.balance > 0:
            out['balance'] = balance * self.balance
        for layer in layers_of(self.tower.relational.r21):
            layer.collect = None
        out['_events'] = int(env.events[mask].sum())
        out['_bytes'] = int(mask.sum())
        out['_ops'] = torch.bincount(env.ops_log[env.ops_log >= 0], minlength=10).tolist()
        return out

    def train_step(self) -> dict:
        with on(self.device):
            return self._train_step()

    def _train_step(self) -> dict:
        if self.micro == 0:                             # an update starts clean: the structured trainer shares the
            self.opt.zero_grad(set_to_none=True)        # parameters and leaves its gradients on them
        teach = bool(torch.rand((), generator=self.gen) < self.prior_rate())
        chunk = self.stream.next()
        means = self.forward(chunk, teach=teach, sample=not teach)
        total = sum(v for k, v in means.items() if not k.startswith('_'))
        (total / self.options.accumulation).backward()
        self.micro += 1
        stepped = False
        if self.micro >= self.options.accumulation:
            self.update()
            self.micro, stepped = 0, True
        self.step += 1
        stats = {k: (round(float(v.detach()), 5) if torch.is_tensor(v) else v) for k, v in means.items()}
        stats.update(step=self.step, total=round(float(total.detach()), 5), taught=teach, updated=stepped)
        if stepped:
            stats.update(self.last_update)
            stats['utilization'] = self.utilization()
        if self.log is not None:
            with open(self.log, 'a') as handle:
                handle.write(json.dumps(stats) + '\n')
        return stats

    def update(self) -> None:
        by_owner = {o: [] for o in OWNERS}
        for name, p in self.modules.named_parameters():
            if p.grad is not None:
                by_owner[owner_of(name)].append(p)
        for params in by_owner.values():
            if params:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
        touched = [(n, p.numel()) for n, p in self.modules.named_parameters() if p.grad is not None]
        self.last_update = {'updated_parameters': sum(k for _, k in touched),
                            'expert_tensors_updated': sum('.experts.' in n for n, _ in touched)}
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def evaluate(self, stream: Stream, chunks: int = 4) -> dict:
        with on(self.device):
            return self._evaluate(stream, chunks)

    def _evaluate(self, stream: Stream, chunks: int) -> dict:
        state, cache, carried = self.state, self.cache, self.carried
        self.state, self.cache, self.carried = self.tower.new_state(stream.batch), None, Carried(stream.batch)
        total = count = 0.0
        for _ in range(chunks):
            means = self.forward(stream.next(), teach=False, sample=False)
            total += float(means['byte']) * means['_bytes']
            count += means['_bytes']
        self.state, self.cache, self.carried = state, cache, carried
        nll = total / max(1, count)
        return {'bytes': int(count), 'nll': round(nll, 5), 'bits_per_byte': round(nll / math.log(2), 4)}

    # ------------------------------------------------------------------ checkpoint
    def save(self, directory: Path, manifest: dict, keep: int = 3, extra: dict | None = None) -> Path:
        tensors = {f'model/{k}': v for k, v in self.modules.state_dict().items()}
        optim, groups = ckpt.flatten_optimizer(self.opt, self.names)
        tensors.update(optim)
        state = {'step': self.step, 'micro': self.micro, 'baseline': self.baseline, 'stream': self.stream.state(),
                 'generator': self.gen.get_state(), 'groups': groups,
                 'orientation': {'cells': self.state.cells, 'tails': self.state.tails,
                                 'history': getattr(self.state, 'history', None), 'position': self.state.position},
                 'context': None if self.cache is None else [list(c) for c in self.cache],
                 'carried': self.carried.state(), 'extra': extra}
        return ckpt.save(directory, tensors, {**manifest, 'progress': {'step': self.step}}, state=state, keep=keep)

    def load(self, directory: Path) -> dict | None:
        """Restore everything ``save`` wrote; returns the caller's ``extra`` state."""
        if self.micro or any(p.grad is not None for p in self.modules.parameters()):
            self.opt.zero_grad(set_to_none=True)
        model, optim = {}, {}
        for key, value in ckpt.tensors(directory):
            (model if key.startswith('model/') else optim)[key] = value
        self.modules.load_state_dict({k[len('model/'):]: v for k, v in model.items()})
        ckpt.restore_optimizer(self.opt, self.names, optim)
        state = ckpt.load_state(directory)
        for group, saved in zip(self.opt.param_groups, state['groups']):
            group.update({k: v for k, v in saved.items() if k != 'size'})
        self.step, self.micro, self.baseline = state['step'], state['micro'], state['baseline']
        self.stream.load_state(state['stream'])
        self.gen.set_state(state['generator'])
        o = state['orientation']
        move = lambda t: None if t is None else t.to(self.device)                        # noqa: E731
        with on(self.device):
            self.state = self.tower.new_state(self.stream.batch)
        self.state.cells, self.state.tails = [move(t) for t in o['cells']], [move(t) for t in o['tails']]
        self.state.position = o['position']
        if o['history'] is not None:
            self.state.history = move(o['history'])
        self.cache = None if state['context'] is None else [tuple(move(t) for t in c) for c in state['context']]
        with on(self.device):
            self.carried = Carried(self.stream.batch)
        self.carried.load(state['carried'], self.device)
        return state.get('extra')


@torch.no_grad()
def generate(model, prompt: bytes, count: int, *, temperature: float = 0.0, seed: int = 0, budget: int = 4,
             routing: str = 'reference', teacher=None, on_byte=None) -> bytes:
    """Autoregressive bytes after ``prompt``: resident context admitted once from the prompt; orientation, SI
    workspace and session state carried byte by byte. Measurement only: ``teacher(env)`` scripts the operations and
    ``on_byte()`` is called after every transaction."""
    with on(next(model.modules.parameters()).device):
        return _generate(model, prompt, count, temperature, seed, budget, routing, teacher, on_byte)


def _generate(model, prompt, count, temperature, seed, budget, routing, teacher, on_byte) -> bytes:
    tower = model.tower
    set_mode(tower.relational.r21, routing)
    table = copy_table(tower)
    state, carried, cache = tower.new_state(1), Carried(1), None
    tables = harp.tables_of(tower, context_pages(prompt)[None], None, None, 1)     # admitted once
    history = [0, 0, 0]
    data = list(prompt or b'\n')
    gen = torch.Generator(tower.core.backbone.embed.weight.device).manual_seed(seed)
    emb = tower.core.backbone.embed.weight.detach()
    si = tower.relational.r21['si']
    out = bytearray()
    logp = None
    for i in range(len(data) + count):
        if i >= len(data):
            probs = torch.softmax(logp / temperature, -1) if temperature > 0 else None
            byte = int(torch.multinomial(probs, 1, generator=gen)) if probs is not None else int(logp.argmax())
            out.append(byte or 0x1A)
            data.append(byte or 0x1A)
        x = torch.tensor([[data[i]]])
        window = torch.tensor([[*history, data[i]]]).view(1, 1, 4)
        history = [*history[1:], data[i]]
        h = tower.orient(x, state)
        context = None
        if 'context' in si:
            context, cache = si['context'](window, h, emb, cache)
        env = CorpusEnv(tower, x, tables.pages, tables=tables, h=h, window=window, context=context, budget=budget,
                        table=table, **carried.options())
        if teacher is None:
            executor.run(ScaledController(tower), env)
        else:
            executor.run(ScaledController(tower), env, teacher=teacher(env), force_ops=1.0)
        carried.keep(env)
        logp = env.byte_logprob[0]
        if on_byte is not None:
            on_byte()
    return bytes(out)


# ------------------------------------------------------------------ curriculum
def _families(*groups) -> tuple:
    return tuple(dict.fromkeys(f for group in groups for f in group))


_NAMED = _families(r20.INTERFACES, r20.BINDING, r20.COMPOSITION, r20.PERSISTENCE, r20.RECOVERY)
# Every family R20 trained, so that no capability its candidate has is missing here: its own groups, then the R13
# memory, direct and chain families no group names, then all of them for retention. The held-out register chains stay out.
STRUCTURED = {
    'interfaces': _families(r20.INTERFACES, ('register_lookup', 'local')),
    'pairs': _families(('tchain', 'equal', 'sum', 'relation', 'recx', 'register_lookup'),
                       (f for f in r20.ALL if f not in _NAMED)),
    'binding': _families(r20.BINDING, r20.COMPOSITION),
    'autonomy': _families(r20.RECOVERY, r20.PERSISTENCE, ('select', 'counted')),
    'all': r20.ALL,
}


@dataclasses.dataclass
class StageSpec:
    name: str
    kind: str                   # 'native' | 'structured' | 'corpus' | 'joint'
    steps: int
    lr: float
    eligible: tuple = OWNERS
    families: tuple = ()
    teacher: tuple = (1.0, 0.0)
    depth: int = 4
    budget: int = 4


def curriculum(scale: float = 1.0, lr: float = 3e-4, budget: int = 4) -> tuple:
    """Stages 0-7 (§27); ``scale`` multiplies every step count."""
    s = lambda n: max(1, int(n * scale))                                                    # noqa: E731
    return (StageSpec('s0_native', 'native', 0, 0.0),
            StageSpec('s1_interfaces', 'structured', s(2000), 3 * lr, families=STRUCTURED['interfaces'],
                      teacher=(1.0, 0.8), depth=2),
            StageSpec('s2_pairs', 'structured', s(2000), 3 * lr, families=STRUCTURED['pairs'], teacher=(0.9, 0.5),
                      depth=3),
            StageSpec('s3_binding', 'structured', s(2000), 3 * lr, families=STRUCTURED['binding'], teacher=(0.8, 0.3)),
            StageSpec('s4_autonomy', 'structured', s(2000), 3 * lr, families=STRUCTURED['autonomy'],
                      teacher=(0.5, 0.0), depth=16),                                  # only counted goes past four
            StageSpec('s5_corpus', 'corpus', s(20000), lr, teacher=(1.0, 0.0), budget=budget),
            StageSpec('s6_joint', 'joint', s(5000), lr / 3, families=STRUCTURED['all'], teacher=(0.0, 0.0), depth=16,
                      budget=budget),
            StageSpec('s7_efficiency', 'corpus', s(2000), lr / 10, teacher=(0.0, 0.0), budget=max(2, budget - 1)))


class Curriculum:
    """Run stages in order in one directory; each finished stage leaves a checkpoint and resumes are exact."""

    def __init__(self, model, stream: Stream, stages: tuple, out: Path, manifest: dict, *, options: CorpusOptions,
                 rows: int = 8, keep: int = 3, save_every: int = 500, report=print):
        self.model, self.stages, self.out, self.manifest = model, stages, Path(out), manifest
        self.out.mkdir(parents=True, exist_ok=True)
        self.options, self.rows, self.keep, self.save_every, self.report = options, rows, keep, save_every, report
        self.corpus = CorpusTrainer(model, stream, options, log=self.out / 'corpus.jsonl')
        self.structured = ScaleTrainer(model.tower, model.seed, lr=options.lr, rows=rows,
                                       log=self.out / 'structured.jsonl', precision=options.precision)
        self.structured.opt = self.corpus.opt                    # one optimizer for every stage
        self.progress = {'stage': 0, 'step': 0}

    def eligible(self, owners: tuple) -> None:
        for name, p in modules_of(self.model.tower).named_parameters():
            p.requires_grad_(owner_of(name) in owners)

    def checkpoint(self) -> Path:
        manifest = {**self.manifest, 'stage': self.stages[min(self.progress['stage'], len(self.stages) - 1)].name,
                    'curriculum': self.progress}
        path = self.corpus.save(self.out / 'checkpoints' / f'step-{self.corpus.step:09d}-s{self.progress["stage"]}',
                                manifest, keep=self.keep, extra={'structured': self.structured.resume_state()})
        (self.out / 'latest.json').write_text(json.dumps({'checkpoint': str(path.relative_to(self.out)),
                                                          **self.progress}) + '\n')
        return path

    def resume(self, path: Path | None = None) -> bool:
        latest = self.out / 'latest.json'
        if path is None:
            if not latest.exists():
                return False
            path = self.out / json.loads(latest.read_text())['checkpoint']
        saved = ckpt.read_manifest(path)
        then, now = saved.get('native_digest'), self.manifest.get('native_digest')
        if then and now and then != now:
            raise ValueError(f'{path} was trained with other frozen components; pass the same --native reference')
        self.structured.resume(self.corpus.load(path)['structured'])
        self.progress = saved['curriculum']
        return True

    def run(self, *, max_steps: int | None = None) -> dict:
        done = 0
        start = time.time()
        for index, stage in enumerate(self.stages):
            if index < self.progress['stage']:
                continue
            self.eligible(stage.eligible)
            for group in self.corpus.opt.param_groups:
                group['lr'] = stage.lr
            if stage.kind == 'native':
                self.report(f'[{stage.name}] frozen native components verified: digest {self.manifest.get("native_digest", "")[:16]}')
            while self.progress['step'] < stage.steps:
                if max_steps is not None and done >= max_steps:
                    self.checkpoint()
                    return self.progress
                self.step(stage, self.progress['step'])
                self.progress['step'] += 1
                done += 1
                if self.progress['step'] % self.save_every == 0:
                    self.checkpoint()
            self.progress = {'stage': index + 1, 'step': 0}
            self.checkpoint()
            self.report(f'[{stage.name}] done at corpus step {self.corpus.step}, {time.time() - start:.1f}s')
        return self.progress

    def step(self, stage: StageSpec, i: int) -> None:
        """One optimizer update: a structured batch, or ``accumulation`` corpus microbatches."""
        frac = i / max(1, stage.steps - 1)
        teacher = stage.teacher[0] + (stage.teacher[1] - stage.teacher[0]) * frac
        structured = stage.kind == 'structured' or (stage.kind == 'joint' and i % 2 == 1)
        if structured:
            family = stage.families[i % len(stage.families)]
            stats = self.structured.train_step(self.structured.batch(family, stage.depth), teacher,
                                               stage.lr / self.structured.lr)
            self.structured.step += 1
            with open(self.out / 'structured.jsonl', 'a') as handle:
                handle.write(json.dumps({'stage': stage.name, 'step': self.structured.step, 'family': family,
                                         'teacher': round(teacher, 4), **stats}) + '\n')
        else:
            self.corpus.options = dataclasses.replace(self.options, budget=stage.budget, prior_steps=0,
                                                      prior_floor=teacher)
            while not self.corpus.train_step()['updated']:
                pass
