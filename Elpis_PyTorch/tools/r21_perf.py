"""R21 latency and active-parameter measurement of autoregressive generation on one CPU thread.

    python -B tools/r21_perf.py --out FILE [--bytes 120] [--models dev,5M,elpis-200m]

Operations are scripted so models are compared on the same event sequence: ``act`` (direct), ``observe_act``
(one retrieval) and ``multi`` (recall, two retrievals, two refinements, answer). Per byte: wall time (p50/p95/p99),
time in each learned and frozen module group, parameters actually executed (forward hooks, plus the direct parameters
of their containers), expert modules executed (dormant experts must not run), and matmul FLOPs."""
from __future__ import annotations

import argparse
import collections
import json
import platform
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from elpis_unified.dispatch import banks as banks19
from elpis_unified.scale import factory, training
from elpis_unified.scale.experts import Expert, set_mode

SCRIPTS = {'act': ('act',), 'observe_act': ('observe', 'act'), 'two_reads': ('observe', 'observe', 'act'),
           'multi': ('recall', 'observe', 'observe', 'refine', 'refine', 'act'), 'depth_16': ('observe',) * 16 + ('act',)}
PROMPT = b'Elpis keeps one model: SI chooses the operation and the frozen components compute. '


HIT_KEY = None               # a resident key, so scripted reads never miss (three misses would end retrieval early)


class Scripted:
    """A teacher that asks for the script's operation at each event (illegal steps fall back to the model's); reads
    are made to hit a resident key so that every scripted read executes."""

    def __init__(self, env, script: tuple):
        self.env, self.script = env, [env.ops.index(o) for o in script]
        env._native_key = lambda rows, key, targets: HIT_KEY.expand(len(rows), -1)

    def next_op(self, rows, env):
        k = env.events[rows].clamp_max(len(self.script) - 1)
        return torch.tensor(self.script)[k]

    def category(self, rows, gold):
        return gold

    def arguments(self, op, picked, match, env):
        return None

    def advance(self, rows, choice, env):
        pass


GROUPS = (('orientation', 'core.backbone.blocks'), ('apra_frozen', 'core.backbone.apra'),
          ('si_controller', 'r20.si.controller'), ('si_specialists', 'r21.si.specialists'),
          ('si_context', 'r21.si.context'), ('observe_bank', 'r21.observe'), ('orient_bank', 'r21.orient'),
          ('decide_bank', 'r21.decide'), ('act_bank', 'r21.act'))


class Probe:
    """Forward hooks over the whole model: which modules ran, and time inside the named groups."""

    def __init__(self, model):
        tower = model.tower
        self.roots = {'core': tower.core, 'r20': tower.relational.r20, 'r21': tower.relational.r21}
        self.names = {m: f'{root}.{n}' if n else root for root, module in self.roots.items()
                      for n, m in module.named_modules()}
        self.ran, self.seconds, self.started, self.handles = set(), collections.Counter(), {}, []
        for module, name in self.names.items():
            self.handles.append(module.register_forward_pre_hook(self.pre))
            self.handles.append(module.register_forward_hook(self.post))

    def pre(self, module, args):
        name = self.names[module]
        for group, prefix in GROUPS:
            if name == prefix:
                self.started[group] = time.perf_counter()

    def post(self, module, args, output):
        name = self.names[module]
        self.ran.add(name)
        for group, prefix in GROUPS:
            if name == prefix:
                self.seconds[group] += time.perf_counter() - self.started.pop(group)

    def executed(self) -> dict:
        """Parameters of every module that ran and of their containers, trainable and frozen separately."""
        names = set()
        for name in self.ran:
            parts = name.split('.')
            names.update('.'.join(parts[:i]) for i in range(1, len(parts) + 1))
        seen, out = set(), {'trainable': 0, 'frozen': 0}
        modules = {v: k for k, v in self.names.items()}
        for name in names:
            module = modules.get(name)
            if module is None:
                continue
            for p in module.parameters(recurse=False):
                if id(p) not in seen:
                    seen.add(id(p))
                    out['frozen' if name.startswith('core') else 'trainable'] += p.numel()
        return out

    def close(self):
        for h in self.handles:
            h.remove()


def percentiles(values: list) -> dict:
    v = sorted(values)
    pick = lambda q: v[min(len(v) - 1, int(q * len(v)))]                                      # noqa: E731
    return {'p50_us': round(1e6 * pick(0.5)), 'p95_us': round(1e6 * pick(0.95)), 'p99_us': round(1e6 * pick(0.99))}


def measure(model, script: str, count: int, routing: str) -> dict:
    set_mode(model.tower.relational.r21, routing)
    teacher = lambda env: Scripted(env, SCRIPTS[script])                                      # noqa: E731
    stamps = [time.perf_counter()]
    training.generate(model, PROMPT, count, budget=len(SCRIPTS[script]), routing=routing, teacher=teacher,
                      on_byte=lambda: stamps.append(time.perf_counter()))
    per_byte = [b - a for a, b in zip(stamps, stamps[1:])][len(PROMPT) + 5:]
    return percentiles(per_byte)


def profile(model, script: str) -> dict:
    """Module-level accounting over a few bytes with hooks installed (not timed against the latency figures)."""
    probe = Probe(model)
    teacher = lambda env: Scripted(env, SCRIPTS[script])                                      # noqa: E731
    per_byte = []

    def on_byte():
        experts = [n for n in probe.ran if isinstance(dict_modules.get(n), Expert)]
        per_byte.append({'executed': probe.executed(), 'experts_run': len(experts), 'seconds': dict(probe.seconds)})
        probe.ran.clear()
        probe.seconds.clear()
    dict_modules = {v: k for k, v in probe.names.items()}
    stamps = [time.perf_counter()]
    training.generate(model, PROMPT, 8, budget=len(SCRIPTS[script]), teacher=teacher, on_byte=on_byte)
    total = time.perf_counter() - stamps[0]
    probe.close()
    tail = per_byte[len(PROMPT):]
    seconds = collections.Counter()
    for row in tail:
        seconds.update(row['seconds'])
    with FlopCounterMode(display=False) as flops:
        training.generate(model, PROMPT, 4, budget=len(SCRIPTS[script]), teacher=teacher)
    experts_total = sum(1 for m in model.modules.modules() if isinstance(m, Expert))
    return {'executed_trainable_per_byte': max(r['executed']['trainable'] for r in tail),
            'executed_frozen_per_byte': max(r['executed']['frozen'] for r in tail),
            'experts_run_per_byte': max(r['experts_run'] for r in tail), 'experts_total': experts_total,
            'module_group_us_per_byte': {k: round(1e6 * v / len(tail)) for k, v in sorted(seconds.items())},
            'matmul_flops_per_byte': int(flops.get_total_flops() / (len(PROMPT) + 4)),
            'hooked_total_us_per_byte': round(1e6 * total / (len(per_byte) or 1))}


def memory_of(model, script: str) -> dict:
    """One byte of one stream: peak bytes the executor allocates, the per-row transaction tensors, events and reads."""
    from torch.profiler import ProfilerActivity, profile
    held, runs = {}, []

    calls = [0]

    def teacher(env):
        calls[0] += 1
        held['env'] = env
        if calls[0] == len(PROMPT):                       # the last prompt byte, once the pages can be hit
            run = profile(activities=[ProfilerActivity.CPU], profile_memory=True)
            run.__enter__()
            runs.append(run)
        return Scripted(env, SCRIPTS[script])
    training.generate(model, PROMPT, 0, budget=len(SCRIPTS[script]), teacher=teacher,
                      on_byte=lambda: runs and calls[0] == len(PROMPT) and runs[-1].__exit__(None, None, None))
    env = held['env']
    workspace = sum(v.numel() * v.element_size() for k, v in vars(env).items()
                    if torch.is_tensor(v) and k not in ('emb', 'table_copy') and v.dim() and v.shape[0] in (env.n, env.B))
    total = peak = 0
    for event in runs[-1].profiler.kineto_results.events():
        if event.name() == '[memory]':
            total += event.nbytes()
            peak = max(peak, total)
    return {'transaction_tensor_bytes': workspace, 'peak_temporary_bytes': peak,
            'events_per_byte': int(env.events[0]), 'reads_per_byte': int(env.reads[0])}


def throughput(model, script: str = 'observe_act', streams: tuple = (1, 8, 32), length: int = 16) -> dict:
    """Bytes per second of batched autonomous inference (document streams as rows of one call)."""
    import tempfile
    from elpis_unified.scale import corpus
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'a.txt').write_bytes(PROMPT * 200)
        data = corpus.Corpus(tmp, validation_fraction=0.0)
        for b in streams:
            trainer = training.CorpusTrainer(model, corpus.Stream(data, b, length, 7),
                                             training.CorpusOptions(budget=4))
            trainer.evaluate(corpus.Stream(data, b, length, 8), chunks=1)
            stream = corpus.Stream(data, b, length, 9)
            started = time.perf_counter()
            done = trainer.evaluate(stream, chunks=2)['bytes']
            out[str(b)] = round(done / (time.perf_counter() - started), 1)
    return out


def main(argv=None) -> int:
    global HIT_KEY
    from elpis_unified.scale.corpus import context_pages
    HIT_KEY = context_pages(PROMPT)[0, 8:24].long()[None]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bytes', type=int, default=80)
    p.add_argument('--models', default='dev,5M,elpis-200m')
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    report = {'platform': platform.platform(), 'torch': torch.__version__, 'threads': 1, 'bytes': a.bytes,
              'note': 'untrained weights; operations scripted; CPU only', 'models': {}}
    for name in a.models.split(','):
        kw = {'preset': 'elpis-dev'} if name == 'dev' else {'preset': name} if name.startswith('elpis-') \
            else {'target_parameters': name}
        model = factory.build_elpis(**kw)
        record = {'total_parameters': model.trainable() + 903_157, 'scripts': {}}
        for script in SCRIPTS:
            entry = {'reference': measure(model, script, a.bytes, 'reference'),
                     'packed': measure(model, script, a.bytes, 'packed')}
            set_mode(model.tower.relational.r21, 'reference')
            entry.update(profile(model, script))
            entry.update(memory_of(model, script))
            record['scripts'][script] = entry
            print(name, script, entry['reference'], entry['experts_run_per_byte'], flush=True)
        record['batched_bytes_per_second'] = throughput(model)
        print(name, 'throughput', record['batched_bytes_per_second'], flush=True)
        report['models'][name] = record
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + '\n')
        del model
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
