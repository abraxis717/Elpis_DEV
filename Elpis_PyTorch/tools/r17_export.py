"""R17 export report for one trained arm: ONNX round trip of the trained routers driven by the host event loop,
reduced-precision and quantized projection drift through depth 16, and the GGUF layout (names, shapes, metadata and
the operators a runtime would still have to implement).

python -B tools/r17_export.py NAME SEED --cache DIR --r13 DIR --out evidence/R17/EXPORT_REPORT.json [--onnx DIR]

The routers are exported as bounded tensor steps (fixed batch, explicit state, rows and masks); HARP ranking, the
ERSA recurrence, APRA refinement, operand slots and the event loop stay in the host.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r17_experiments as experiments                                           # noqa: E402
from elpis_unified.native import engine, r17, tasks                             # noqa: E402

BATCH = 16


class ComposeStep(nn.Module):
    def __init__(self, nat, emb):
        super().__init__()
        self.nat, self.emb = nat, emb

    def forward(self, r, h0, attr, status, slots_hot, reads_hot, content, mask, z, z_valid, present, X, valid,
                recency):
        nat, cfg = self.nat, getattr(self.nat, 'r17', None)
        if cfg is None:
            return nat.compose(self.emb, r, h0, attr, status, slots_hot, reads_hot, content, mask)
        rows = None
        if cfg.uses_rows:
            rows = r17.Rows(nat, cfg, self.emb, BATCH)
            rows.X, rows.valid, rows.recency = X, valid, recency
        return r17.compose(nat, cfg, self.emb, r, h0, attr, status, slots_hot, reads_hot, content, mask, z=z,
                           z_valid=z_valid, present=present, rows=rows, at=torch.arange(BATCH))


class DecideStep(nn.Module):
    def __init__(self, nat, emb):
        super().__init__()
        self.nat, self.emb = nat, emb

    def forward(self, window, r, h0, attr, z, status, has, reads_hot, slots_hot, seen, revised_hot, recalled,
                z_before, legal, X, valid, recency):
        nat, cfg = self.nat, getattr(self.nat, 'r17', None)
        args = (self.emb, window, r, h0, attr, z, status, has, reads_hot, slots_hot, seen, revised_hot, recalled)
        if cfg is None:
            return nat.next_operation(*args)
        rows = None
        if cfg.uses_rows:
            rows = r17.Rows(nat, cfg, self.emb, BATCH)
            rows.X, rows.valid, rows.recency = X, valid, recency
        return r17.decide(nat, cfg, *args, z_before=z_before, legal=legal, rows=rows, at=torch.arange(BATCH))


def example(nat, generator) -> dict:
    w, S, C = nat.config.width, nat.config.slots, nat.config.candidates
    g = generator
    real = lambda *s: torch.randn(*s, generator=g)                                              # noqa: E731
    mask = torch.rand(BATCH, C, generator=g) < 0.8
    return {'window': torch.randint(0, 256, (BATCH, 4), generator=g), 'r': real(BATCH, w), 'h0': real(BATCH, 128),
            'attr': real(BATCH, w), 'z': real(BATCH, 128), 'z_before': real(BATCH, 128),
            'status': torch.softmax(real(BATCH, 7), -1), 'has': torch.ones(BATCH),
            'reads_hot': torch.eye(17)[torch.randint(0, 17, (BATCH,), generator=g)],
            'slots_hot': torch.eye(S + 1)[torch.randint(0, S + 1, (BATCH,), generator=g)],
            'seen': torch.zeros(BATCH), 'revised_hot': torch.eye(3)[torch.zeros(BATCH, dtype=torch.long)],
            'recalled': torch.zeros(BATCH), 'legal': torch.ones(BATCH, 6, dtype=torch.bool),
            'content': torch.randint(0, 256, (BATCH, C, 8), generator=g), 'mask': mask,
            'z_valid': torch.ones(BATCH, dtype=torch.bool), 'present': torch.zeros(BATCH),
            'X': real(BATCH, r17.K, w), 'valid': torch.rand(BATCH, r17.K, generator=g) < 0.7,
            'recency': torch.arange(r17.K).expand(BATCH, r17.K)}


def stable_log_sigmoid(g, x):
    """Export rule for log-sigmoid: the default ``log(sigmoid(x))`` returns -inf for very negative logits."""
    one = g.op('Constant', value_t=torch.tensor(1.0))
    zero = g.op('Constant', value_t=torch.tensor(0.0))
    tail = g.op('Log', g.op('Add', one, g.op('Exp', g.op('Neg', g.op('Abs', x)))))
    return g.op('Sub', g.op('Min', x, zero), tail)


def names_of(module) -> list:
    code = module.forward.__code__
    return list(code.co_varnames[1:code.co_argcount])


def round_trip(tower, out_dir: Path) -> dict:
    import numpy as np
    import onnxruntime
    nat, emb = tower.relational.native, tower.core.backbone.embed.weight.detach()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    torch.onnx.register_custom_op_symbolic('aten::log_sigmoid', stable_log_sigmoid, 18)
    for label, step in (('compose', ComposeStep(nat, emb)), ('decide', DecideStep(nat, emb))):
        inputs = example(nat, torch.Generator().manual_seed(3))
        names = names_of(step)
        path = out_dir / f'{label}.onnx'
        with torch.no_grad():
            torch.onnx.export(step, tuple(inputs[n] for n in names), str(path), input_names=names,
                              output_names=['logits'], opset_version=18, dynamo=False)
        session = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        used = {i.name for i in session.get_inputs()}
        worst, agree, total = 0.0, 0, 0
        for seed in range(5):
            inputs = example(nat, torch.Generator().manual_seed(100 + seed))
            with torch.no_grad():
                want = step(*(inputs[n] for n in names)).numpy()
            got = session.run(None, {n: inputs[n].numpy() for n in names if n in used})[0]
            finite = np.isfinite(want) & (want > -1e8)
            worst = max(worst, float(np.abs(want - got)[finite].max()))
            agree += int((want.argmax(-1) == got.argmax(-1)).sum())
            total += want.argmax(-1).size
        report[label] = {'file_bytes': path.stat().st_size, 'inputs_used': sorted(used), 'max_abs_error': worst,
                         'argmax_agreement': agree / total, 'batch': BATCH}
    report['host_event_loop'] = host_loop(tower, out_dir)
    return report


def host_loop(tower, out_dir: Path) -> dict:
    """The engine's own event loop with the two routers served by ONNX Runtime, on depth-16 chains."""
    import onnxruntime
    nat = tower.relational.native
    cfg = getattr(nat, 'r17', None)
    if cfg is not None:
        return {'status': 'NOT RUN', 'reason': 'the host loop wrapper covers the parent routers; adapter arms are '
                'checked at step level above'}
    sessions = {k: onnxruntime.InferenceSession(str(out_dir / f'{k}.onnx'), providers=['CPUExecutionProvider'])
                for k in ('compose', 'decide')}
    ep = tasks.make('tchain', 4444, BATCH, depths=(16,), questions=1)
    with torch.no_grad():
        want = engine.run_episode(tower, ep, engine.options())['action']

    def pad(v):
        return torch.cat((v, v[:1].repeat(BATCH - len(v), *[1] * (v.dim() - 1)))) if len(v) < BATCH else v

    def via(label, names, values):
        n = len(values[1])
        feed = {}
        used = {i.name for i in sessions[label].get_inputs()}
        for name, value in zip(names, values[1:]):
            if name in used:
                feed[name] = pad(value).numpy()
        return torch.from_numpy(sessions[label].run(None, feed)[0])[:n]

    nat.compose = lambda *a: via('compose', ['r', 'h0', 'attr', 'status', 'slots_hot', 'reads_hot', 'content',
                                             'mask'], a)
    nat.next_operation = lambda *a: via('decide', ['window', 'r', 'h0', 'attr', 'z', 'status', 'has', 'reads_hot',
                                                   'slots_hot', 'seen', 'revised_hot', 'recalled'], a)
    try:
        with torch.no_grad():
            got = engine.run_episode(tower, ep, engine.options())['action']
    finally:
        del nat.compose, nat.next_operation                # back to the class methods
    return {'rows': len(want['ops']), 'same_operations': bool(torch.equal(want['ops'], got['ops'])),
            'same_bytes': bool(torch.equal(want['logits'].argmax(-1), got['logits'].argmax(-1)))}


def quantized(tower, kind: str):
    """A copy whose native weights are rounded to bf16 or int8 per output channel (quantize-dequantize)."""
    other = copy.deepcopy(tower)
    with torch.no_grad():
        for name, p in other.relational.native.named_parameters():
            if kind == 'bf16':
                p.copy_(p.to(torch.bfloat16).to(p.dtype))
            elif p.dim() == 2 and name.endswith('.weight'):
                scale = p.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
                p.copy_((p / scale).round().clamp(-127, 127) * scale)
    return other


def drift(tower) -> dict:
    report = {}
    eps = {'tchain_d16': tasks.make('tchain', 5150, 64, depths=(16,), questions=1),
           'movedq': tasks.make('movedq', 5151, 64, questions=1),
           'equal': tasks.make('equal', 5152, 64, questions=1)}
    for kind in ('bf16', 'int8'):
        other = quantized(tower, kind)
        rows = {}
        for name, ep in eps.items():
            traces = []
            for model in (tower, other):
                trace: list = []
                with torch.no_grad():
                    out = engine.run_episode(model, ep, engine.options(trace=trace))
                traces.append((out['action'], trace))
            (a, ta), (b, tb) = traces
            by_read: dict = {}
            for ea, eb in zip(ta, tb):
                if len(ea['rows']) != len(eb['rows']) or not torch.equal(ea['rows'], eb['rows']):
                    break
                for k, x, y in zip(ea['reads'].tolist(), ea['choice'].tolist(), eb['choice'].tolist()):
                    n, same = by_read.get(k, (0, 0))
                    by_read[k] = (n + 1, same + int(x == y))
            rows[name] = {'same_bytes': float((a['logits'].argmax(-1) == b['logits'].argmax(-1)).float().mean()),
                          'final_hypothesis_cosine': float(torch.nn.functional.cosine_similarity(a['z'], b['z'],
                                                                                                 -1).mean()),
                          'operation_agreement_by_read': {str(k): round(same / n, 4)
                                                          for k, (n, same) in sorted(by_read.items())}}
        report[kind] = rows
    return report


def gguf_layout(tower) -> dict:
    nat = tower.relational.native
    cfg = getattr(nat, 'r17', None)
    tensors = [{'name': f'elpis.native.{n}', 'shape': list(p.shape), 'type': 'F32'}
               for n, p in nat.named_parameters()]
    return {'metadata': {'general.architecture': 'elpis-native', 'elpis.native.config': nat.config.to_dict(),
                         'elpis.native.r17': None if cfg is None else cfg.to_dict()},
            'layout': 'linear weights are [out, in] row-major as in PyTorch; embeddings [vocab, dim]',
            'tensors': tensors, 'tensor_count': len(tensors),
            'frozen_tower': 'the frozen faculties and the R13 substrate are needed too and are not listed here',
            'custom_execution_required': ['ERSA delta recurrence and explicit bank (identity slots, LRU directory)',
                                          'HARP page-key encoding, cue admission, ranking and exact-byte tie break',
                                          'APRA refine_state (frozen) with the adapter fusion and residual gates',
                                          'operand slots, revision of h0 and request recomputation',
                                          'event loop with legality masks and hard bounds',
                                          'event rows and the reader, if an R17 reader arm is exported'],
            'static_query_fold': 'a static reader query folds into q0*gain against gain-free RMS keys; a dynamic '
                                 'query needs the gain folded into q0 and into Bq (q0*g, diag(g) Bq), and typed key '
                                 'offsets need the unfolded query for their dot product',
            'executable': 'no: a file format alone confers no execution support'}


def fold_check(tower) -> dict:
    """The dynamic-query fold stated above, checked numerically on the reader if present."""
    nat = tower.relational.native
    cfg = getattr(nat, 'r17', None)
    if cfg is None or cfg.mix != 'conditional' or cfg.attention != 'none':
        return {'status': 'NOT APPLICABLE'}
    torch.manual_seed(0)
    reader = nat.reader[cfg.consumers[0]]
    u, X = torch.randn(32, nat.config.width), torch.randn(32, r17.K, nat.config.width)
    with torch.no_grad():
        q = reader.q0 + reader.Bq(reader.Aq(u))
        exact = torch.einsum('nd,nkd->nk', q, r17.rms(X) * reader.gain)
        folded_q0 = reader.q0 * reader.gain
        folded_bq = reader.gain[:, None] * reader.Bq.weight
        folded = torch.einsum('nd,nkd->nk', folded_q0 + reader.Aq(u) @ folded_bq.T, r17.rms(X))
    return {'max_abs_score_error': float((exact - folded).abs().max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name')
    parser.add_argument('seed', type=int)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--onnx', type=Path, default=Path('/tmp/r17_onnx'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    tower, info = experiments.load(args.cache, args.name, args.seed, args.r13)
    report = {'arm': args.name, 'seed': args.seed, **info}
    for key, fn in (('onnx', lambda: round_trip(tower, args.onnx)), ('quantization_drift', lambda: drift(tower)),
                    ('gguf', lambda: gguf_layout(tower)), ('static_query_fold', lambda: fold_check(tower))):
        try:
            report[key] = fn()
        except Exception as exc:                     # an export that fails is a result, not a crash
            report[key] = {'status': 'FAIL', 'error': f'{type(exc).__name__}: {exc}'[:2000]}
        print(key, json.dumps(report[key])[:400], flush=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
