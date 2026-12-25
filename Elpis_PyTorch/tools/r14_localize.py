#!/usr/bin/env python3
"""R14E: where second-hop integration fails, on trained R13 relational weights (evaluation only).

    python -B tools/r14_localize.py --cache R13_CACHE --out evidence/R14/second_hop_localization.json

For each model and seed, two-hop positions of held-out episodes are run with learned routing and pages and with
oracle routing and pages. Stage by stage: page retrieval (top-1), linear decodability of the second page's value
from the evidence handed to APRA, the APRA correction and latent, the second-hop message and the integrated
latent (probes fit on separate episodes), Decode accuracy before and after integration, and paired
substitutions: only the second page's value changes, and a position counts as following it when it answers the
new value. Further: the same positions among 48 additional resident pages (distractors); with a second page of the
same key and another value (contradiction); and with the integrated latent replaced by an oracle copy of the answer
(diagnostic integration: can the frozen readout express it). Nothing is trained into the model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402

SEEDS = (40001, 7, 123)
MODELS = {
    'selected_compact': {'weights': 'compact_cost_0.05-{seed}.pt', 'family': 'chain', 'runner': 'forward'},
    'composition_learned': {'weights': 'compose_learned-{seed}.pt', 'family': 'operand_lookup', 'runner': 'evolution'},
    # the R14E successor selected on seed 1 (the hop2 study's three seeds; weights from the R14 cache)
    'successor_content': {'weights': 'hop2_content-random-{seed}.pt', 'family': 'chain', 'runner': 'forward',
                          'r14': ('hop2', 'hop2_content')},
}
R13_MODELS = ('selected_compact', 'composition_learned')


def ridge(x, y, xv, yv, classes: int = 16, lam: float = 1e-2) -> float:
    import torch
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    design = lambda a: torch.cat(((a - mean) / std, torch.ones(len(a), 1)), 1).double()      # noqa: E731
    a, b = design(x), torch.nn.functional.one_hot(y, classes).double()
    w = torch.linalg.solve(a.T @ a + lam * len(a) * torch.eye(a.shape[1], dtype=torch.float64), a.T @ b)
    return float(((design(xv) @ w).argmax(1) == yv).float().mean())


def config_of(model: str, seed: int) -> dict:
    """The configuration the weights were trained under."""
    if 'r14' in MODELS[model]:
        study, label = MODELS[model]['r14']
        report = json.loads((ROOT / 'evidence' / 'R14' / 'runs' / f'{study}.json').read_text())
        for run in report['runs']:
            if run['config']['label'] == label and run['config']['seed'] == seed:
                return run['config']
        raise KeyError((study, label, seed))
    if model == 'selected_compact':
        return {'arm': 'relational', 'seed': seed, 'condition': 'random', 'relational': {'dense_hidden': 64}}
    report = json.loads((ROOT / 'evidence' / 'R13' / 'runs' / 'composition.json').read_text())
    for run in report['runs']:
        if run['config']['name'] == f'compose_learned/random/seed{seed}':
            return run['config']
    raise KeyError(model)


def substitute(ep, g):
    """The same episode with the value of every second page used by a two-hop position changed (and the answers
    that page provides changed with it)."""
    import dataclasses

    import torch
    pages, y = ep.pages.clone(), ep.y.clone()
    changed: dict = {}
    values = list(range(97, 113))
    for r, t in (ep.mask & (ep.hops == 2)).nonzero().tolist():
        page = int(ep.gold[r, t, 1])
        if (r, page) not in changed:
            old = int(pages[r, page, 24])
            new = values[(values.index(old) + 1 + int(torch.randint(0, 15, (), generator=g))) % 16]
            width = int((pages[r, page, 24:] != 0).sum())
            pages[r, page, 24:24 + width] = new
            changed[(r, page)] = new
    for r, t in ep.mask.nonzero().tolist():
        hops = int(ep.hops[r, t])
        if hops and (r, int(ep.gold[r, t, hops - 1])) in changed:
            y[r, t] = changed[(r, int(ep.gold[r, t, hops - 1]))]
    return dataclasses.replace(ep, pages=pages, y=y)


def contradict(ep, g):
    """In each row, an unused resident page becomes a copy of the most used second page with another value."""
    import collections
    import dataclasses

    import torch
    pages = ep.pages.clone()
    values = list(range(97, 113))
    rows: dict = {}
    for r, t in (ep.mask & (ep.hops == 2)).nonzero().tolist():
        rows.setdefault(r, collections.Counter())[int(ep.gold[r, t, 1])] += 1
    changed: dict = {}
    for r, counts in rows.items():
        page = counts.most_common(1)[0][0]
        used = {int(p) for t in range(ep.x.shape[1]) if ep.mask[r, t] for p in ep.gold[r, t] if int(p) >= 0}
        free = [p for p in range(ep.pages.shape[1]) if p not in used]
        if not free:
            continue
        other = free[int(torch.randint(0, len(free), (), generator=g))]
        old = int(pages[r, page, 24])
        new = values[(values.index(old) + 1 + int(torch.randint(0, 15, (), generator=g))) % 16]
        width = int((pages[r, page, 24:] != 0).sum())
        pages[r, other] = pages[r, page]
        pages[r, other, 24:24 + width] = new
        changed[r] = (page, new)
    return dataclasses.replace(ep, pages=pages), changed


def contradiction_outcome(tower, runner, episodes, seed: int) -> dict:
    """Answers at two-hop positions that use the contradicted page: the original value, the other value, neither."""
    import torch

    from elpis_unified.relational import forward
    g = torch.Generator().manual_seed(seed + 5)
    counts = {'original': 0, 'contradicting': 0, 'neither': 0}
    for ep in episodes:
        doubled, changed = contradict(ep, g)
        with torch.no_grad():
            trace = runner.run(tower, doubled, routes=forward.Routes(), decisions='hard')
            logits = runner.plan_logits(tower, trace)
        answer = torch.gather(logits, 0, trace.plan()[None, :, :, None].expand(1, *logits.shape[1:]))[0].argmax(-1)
        for r, t in (ep.mask & (ep.hops == 2)).nonzero().tolist():
            if r in changed and int(ep.gold[r, t, 1]) == changed[r][0]:
                got = int(answer[r, t])
                counts['original' if got == int(ep.y[r, t]) else 'contradicting' if got == changed[r][1]
                       else 'neither'] += 1
    total = max(1, sum(counts.values()))
    return {'positions': sum(counts.values()), **{k: v / total for k, v in counts.items()}}


def analyse(tower, model: str, spec: dict, seed: int) -> dict:
    import torch

    from elpis_unified.relational import evolution, faculties as ops, fixtures13, forward
    sub = tower.relational
    cfg = sub.config
    runner = forward if spec['runner'] == 'forward' else evolution
    embed = tower.core.backbone.embed.weight
    codes = ops.byte_codes(tower)

    def execute(ep, oracle: bool):
        routes = forward.Routes('oracle') if oracle else forward.Routes()
        with torch.no_grad():
            return runner.run(tower, ep, routes=routes, decisions='hard', oracle_pages=oracle)

    def features(ep, trace):
        """Per two-hop position: the stages of the second hop."""
        with torch.no_grad():
            at = ep.mask & (ep.hops == 2)
            index2 = trace.index[..., 1]
            values = ep.pages[:, :, cfg.cursor].long()
            code2 = codes[torch.gather(values, 1, index2.clamp_min(0))] * (index2 >= 0)[..., None]
            e2 = ops.capped(sub.emit('observe.evidence', code=code2, h=trace.h), trace.h, cfg.evidence_cap)
            z1, z2 = trace.z[1], trace.z[2]
            d2 = z2 - ops.neutral(tower, z1)
            message2 = trace.messages[2].split(cfg.width, -1)[1]
            logits = runner.plan_logits(tower, trace)
            delta = ops.capped(sub.integrate(z2, trace.messages[2]), z2, cfg.integrate_cap)
            final = z2 + delta
            target_value = torch.gather(values, 1, ep.gold[..., 1].clamp_min(0))
            page1_value = torch.gather(values, 1, ep.gold[..., 0].clamp_min(0))
            alphabet = torch.arange(97, 113)
            answer = (ep.y[..., None] == alphabet).int().argmax(-1)
            pointer = page1_value                                   # the target identity's first byte
            return {'evidence': e2[at], 'correction': d2[at], 'latent': z2[at], 'message': message2[at],
                    'final': final[at], 'z1': z1[at], 'answer': answer[at],
                    'pointer': pointer[at], 'page2_value': target_value[at],
                    'retrieved2': (index2 == ep.gold[..., 1])[at], 'retrieved1': (trace.index[..., 0] == ep.gold[..., 0])[at],
                    'correct_plan2': (logits[2].argmax(-1) == ep.y)[at],
                    'correct_latent_only': (ops.decode(tower, z2).argmax(-1) == ep.y)[at],
                    'selected_correct': (torch.gather(logits, 0, trace.plan()[None, :, :, None].expand(
                        1, *logits.shape[1:]))[0].argmax(-1) == ep.y)[at],
                    'plan2': (trace.plan() == 2)[at],
                    'correction_ratio': (d2.norm(dim=-1) / z2.norm(dim=-1).clamp_min(1e-9))[at],
                    'answer_logit': logits[2][at],
                    'oracle_integration': (ops.decode(tower, z2 + torch.nn.functional.normalize(embed[ep.y], dim=-1)
                                                      * z2.norm(dim=-1, keepdim=True)).argmax(-1) == ep.y)[at],
                    'd1_value_probe': (z1 - ops.neutral(tower, trace.h))[at]}

    def collect(episodes, oracle):
        parts = [features(ep, execute(ep, oracle)) for ep in episodes]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    family = spec['family']
    options = {} if family == 'chain' else {'chain_share': 1.0}
    train = [fixtures13.FAMILIES[family](seed * 1_000_000 + 900_000 + i, **options) for i in range(24)]
    test = fixtures13.heldout(family, seed, 8, **options)
    g = torch.Generator().manual_seed(seed)
    swapped = [substitute(ep, g) for ep in test]
    out: dict = {}
    for oracle in (False, True):
        fit, held, other = collect(train, oracle), collect(test, oracle), collect(swapped, oracle)
        probes = {}
        for stage in ('evidence', 'correction', 'latent', 'message', 'final'):
            probes[stage] = ridge(fit[stage].float(), fit['answer'], held[stage].float(), held['answer'])
        pointer_classes = sorted(set(fit['pointer'].tolist()) | set(held['pointer'].tolist()))
        lookup = {b: i for i, b in enumerate(pointer_classes)}
        relabel = lambda t: torch.tensor([lookup[b] for b in t.tolist()])            # noqa: E731
        probes['first_correction_pointer'] = ridge(fit['d1_value_probe'], relabel(fit['pointer']),
                                                   held['d1_value_probe'], relabel(held['pointer']),
                                                   len(pointer_classes))
        base = held['selected_correct']
        follow = other['selected_correct']
        kl = torch.nn.functional.kl_div(torch.log_softmax(other['answer_logit'], -1),
                                        torch.log_softmax(held['answer_logit'], -1), log_target=True,
                                        reduction='none').sum(-1)
        label = 'oracle' if oracle else 'learned'
        out[label] = {
            'positions': len(base),
            'two_hop_accuracy': float(base.float().mean()),
            'plan2_used': float(held['plan2'].float().mean()),
            'plan2_accuracy': float(held['correct_plan2'].float().mean()),
            'decode_of_refined_latent_without_integration': float(held['correct_latent_only'].float().mean()),
            'page1_top1': float(held['retrieved1'].float().mean()),
            'page2_top1': float(held['retrieved2'].float().mean()),
            'probe_answer_from': probes,
            'correction_to_latent_norm': float(held['correction_ratio'].mean()),
            'oracle_integration_accuracy': float(held['oracle_integration'].float().mean()),
            'substitution': {
                'substituted_accuracy': float(follow.float().mean()),
                'follow_rate_of_originally_correct': float(follow[base].float().mean()) if base.any() else None,
                'correction_change': float(((other['correction'] - held['correction']).norm(dim=-1)
                                            / held['correction'].norm(dim=-1).clamp_min(1e-9)).mean()),
                'latent_change': float(((other['latent'] - held['latent']).norm(dim=-1)
                                        / held['latent'].norm(dim=-1).clamp_min(1e-9)).mean()),
                'message_change': float(((other['message'] - held['message']).norm(dim=-1)
                                         / held['message'].norm(dim=-1).clamp_min(1e-9)).mean()),
                'distribution_kl': float(kl.mean()),
                'argmax_changed': float((other['answer_logit'].argmax(-1) != held['answer_logit'].argmax(-1))
                                        .float().mean())}}
    far = fixtures13.heldout(family, seed, 4, **options, distractors=48)
    out['distractors_48'] = {}
    for oracle in (False, True):
        held = collect(far, oracle)
        out['distractors_48']['oracle' if oracle else 'learned'] = {
            'two_hop_accuracy': float(held['selected_correct'].float().mean()),
            'page2_top1': float(held['retrieved2'].float().mean())}
    out['contradiction'] = contradiction_outcome(tower, runner, test, seed)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'second_hop_localization.json'))
    parser.add_argument('--r14-cache', default=None)
    parser.add_argument('--models', default=','.join(R13_MODELS))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import torch
    from harness import environment, git_head, sha256_file
    torch.set_num_threads(1)
    cache = Path(args.cache)
    out = Path(args.out)
    previous = json.loads(out.read_text()) if out.is_file() else {'models': {}}
    report = {'schema': 'elpis-r14-second-hop-localization/1', 'environment': environment(), 'git': git_head(),
              'note': 'evaluation only; weights from the R13 and R14 runs (not published), identified by their '
                      'digests', 'models': previous['models']}
    for model in args.models.split(','):
        spec = MODELS[model]
        entry = report['models'][model] = {}
        directory = Path(args.r14_cache) if 'r14' in spec else cache
        for seed in SEEDS:
            path = directory / spec['weights'].format(seed=seed)
            tower = r12.build_tower(config_of(model, seed), directory)
            tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            tower.seal_inference()
            entry[str(seed)] = {'weights_sha256': sha256_file(path), **analyse(tower, model, spec, seed)}
            print(model, seed, json.dumps({k: {'acc': round(v['two_hop_accuracy'], 3),
                                              'follow': v['substitution']['follow_rate_of_originally_correct'],
                                              'probes': {a: round(b, 2) for a, b in v['probe_answer_from'].items()},
                                              'p2': round(v['page2_top1'], 2),
                                              'latent_only': round(v['decode_of_refined_latent_without_integration'], 2)}
                                          for k, v in entry[str(seed)].items() if k in ('learned', 'oracle')}),
                  flush=True)
            print(model, seed, json.dumps({k: entry[str(seed)][k] for k in ('distractors_48', 'contradiction')}),
                  flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
