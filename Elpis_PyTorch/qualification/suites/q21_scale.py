"""R21 mechanics: parameter planning and exact counts (built, meta, analytical), presets and their active budgets,
ownership, identity at start, conditional isolation under warmed AdamW, packed and dense parity, capacity limits,
activation checkpointing and host-state AdamW parity, the memory estimate against measured activations, the byte
corpus, exact checkpoint resume, frozen integrity, legacy decisions unreachable, growth, the command line; learning:
overfits of the byte and structured objectives. Nothing needs a trained checkpoint or an external file."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402


def write_corpus(directory: Path) -> Path:
    """A real local corpus: this tree's own documentation."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('CLAUDE.md', 'CI.md', 'RELATIONAL_GROUNDING_R20.md', 'SI_CONTROL_R19.md'):
        (directory / name).write_bytes((ROOT / name).read_bytes())
    return directory


def build(torch, **kw):
    from elpis_unified.scale import factory
    return factory.build_elpis(**(kw or {'target_parameters': '5M'}))


def trainer(torch, model, corpus, **options):
    from elpis_unified.scale import corpus as data
    from elpis_unified.scale import training
    options = {'lr': 1e-3, 'budget': 3, 'prior_steps': 4} | options
    return training.CorpusTrainer(model, data.Stream(corpus, 4, 24, 7), training.CorpusOptions(**options))


def planning(suite, torch):
    from elpis_unified.scale import accounting as acc
    from elpis_unified.scale import factory
    from elpis_unified.scale import planner as P
    from elpis_unified.scale.presets import SIZES, preset
    tower = factory.build_tower(7)
    suite.check(factory.frozen_parameters(tower) == acc.FROZEN_PARAMETERS == 903_157,
                'the built frozen tower has exactly the frozen parameters the accounting assumes',
                built=factory.frozen_parameters(tower), assumed=acc.FROZEN_PARAMETERS)
    for target in ('2M', '5M', '10M'):
        plan = P.plan_architecture(P.parse_count(target))
        built = factory.build_elpis(config=plan.config)
        meta = factory.build_elpis(config=plan.config, device='meta')
        analytical = acc.count(plan.config)['trainable']
        suite.check(built.trainable() == meta.trainable() == analytical and abs(plan.error) <= 0.005
                    and analytical + acc.FROZEN_PARAMETERS == plan.counts['total'],
                    f'{target}: built, meta and analytical counts agree and the total is within 0.5%',
                    built=built.trainable(), meta=meta.trainable(), analytical=analytical, error=plan.error)
    for name, size in SIZES.items():
        plan = preset(name)
        meta = factory.build_elpis(config=plan.config, device='meta')
        active = max(a['per_event'] for a in plan.active.values())
        budget = dict((int(t), int(a)) for t, a in P.ACTIVE_TARGETS)[size]
        suite.metric(f'plan_{name}', plan.summary())
        routed = {getattr(plan.config, o).active for o in ('si', 'observe', 'orient', 'decide', 'act')}
        suite.check(meta.trainable() == plan.counts['trainable'] and abs(plan.error) <= 0.005 and active <= budget
                    and routed == {P.DEFAULT_EXPERTS},
                    f'{name}: meta count equals the plan, total within 0.5%, active per event within {budget:,}, '
                    'two experts per event', active=active, error=plan.error)
    arbitrary = P.plan_architecture(P.parse_count('750M'), experts_per_event={'observe': 2, 'decide': 1})
    suite.check(abs(arbitrary.error) <= 0.01 and arbitrary.config.observe.active == 2,
                'an arbitrary target with per-faculty expert counts plans within 1%', error=arbitrary.error)
    custom = {'si': 0.2, 'observe': 0.4, 'orient': 0.1, 'decide': 0.2, 'act': 0.1}
    plan = P.plan_architecture(P.parse_count('200M'), allocation_policy=custom)
    owned = plan.counts['substrate']
    share = owned['observe'] / sum(owned.values())
    suite.check(share > 0.33 and owned['observe'] > owned['decide'] > owned['orient'],
                'a user allocation changes the banks as requested without source edits', observe_share=round(share, 3))
    suite.expect_raise(lambda: P.plan_architecture(1_000_000), P.PlanError,
                       'an infeasible target is refused with the arithmetic', match='interface')


def ownership_and_identity(suite, torch):
    from elpis_unified.dispatch.r20 import evaluate as ev20
    from elpis_unified.dispatch.r20 import train as t20
    from elpis_unified.scale import runtime
    from elpis_unified.scale.substrate import ownership
    model = build(torch)
    counts = ownership(model.tower)
    rows = model.inventory()
    suite.check(sum(counts.values()) == model.trainable() == sum(r['numel'] for r in rows)
                and all(r['class'] in ('PERSISTENTLY_ELIGIBLE', 'CONDITIONALLY_ELIGIBLE') for r in rows)
                and not any(p.requires_grad for n, p in model.tower.named_parameters()
                            if not n.startswith(('relational.r20.', 'relational.r21.'))),
                'every trainable parameter has one owner and class; the frozen tower requires no gradient',
                by_owner=counts)
    dev = build(torch, preset='elpis-dev')
    same = True
    for family in ('tchain', 'register_lookup', 'equal'):
        ep = t20.episode_of(family, 7, 4, 3, 5, torch.Generator().manual_seed(1))
        a, b = ev20.run(dev.tower, ep), runtime.run(dev.tower, ep)
        same &= torch.equal(a.answer, b.answer) and torch.equal(a.logits, b.logits) and torch.equal(a.events, b.events)
    suite.check(same, 'at initialization the dense development substrate computes exactly its R20 interface')


def rows_independent(suite, torch):
    """With every substrate output switched on, a row's result does not depend on what else is in its batch: experts
    are dispatched across rows and the context stack keeps one history per row."""
    from elpis_unified.dispatch.r20 import train as t20
    from elpis_unified.scale import runtime
    from elpis_unified.scale.substrate import DIM
    model = build(torch)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in model.tower.relational.r21.parameters():
            p.add_(0.05 * torch.randn_like(p))                       # the zero-initialized outputs now contribute
    ep, other = (t20.episode_of('tchain', 7, 3, 3, step, torch.Generator().manual_seed(1)) for step in (6, 7))
    mixed = dataclasses.replace(ep, **{f: torch.cat((getattr(other, f)[:1], getattr(ep, f)[1:]))
                                       for f in ('x', 'pages', 'mask', 'y')})
    a, b = runtime.run(model.tower, ep), runtime.run(model.tower, mixed)
    T = ep.x.shape[1]
    suite.check(torch.equal(a.answer[T:], b.answer[T:]) and torch.equal(a.ops_log[T:], b.ops_log[T:])
                and bool((a.logits[T:] - b.logits[T:]).abs().max() < 1e-4),
                'changing one session never changes another session\'s operations, answers or logits through the sparse '
                'banks')
    context = model.tower.relational.r21['si']['context']
    window, h = torch.randint(0, 256, (3, 9, 4)), torch.randn(3, 9, DIM)
    emb = model.tower.core.backbone.embed.weight.detach()
    with torch.no_grad():
        together, _ = context(window, h, emb, None)
        alone = torch.cat([context(window[r:r + 1], h[r:r + 1], emb, None)[0] for r in range(3)])
    suite.check(bool((together - alone).abs().max() < 1e-4), 'the context stack gives each row only its own bytes',
                difference=float((together - alone).abs().max()))


def experts(suite, torch):
    from elpis_unified.scale import experts as X
    torch.manual_seed(0)
    for k, E, n in ((1, 6, 17), (2, 6, 17), (6, 6, 9), (1, 5, 1)):
        layer = X.ExpertLayer(32, E, 48, k)
        for p in layer.parameters():
            if p.dim() > 1:
                torch.nn.init.normal_(p, std=0.3)
        x = torch.randn(n, 32)
        reference = layer(x)
        layer.mode = 'packed'
        packed = layer(x)
        layer.mode = 'reference'
        ok = bool((reference - packed).abs().max() < 1e-5)
        if k == E:
            ok &= bool((reference - layer.dense(x)).abs().max() < 1e-5)
        suite.check(ok, f'packed routing equals the reference path (top-{k} of {E}, {n} rows)'
                    + (' and the dense comparator' if k == E else ''))
    layer = X.ExpertLayer(32, 6, 48, 2)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:2, 0] = 1e-3                                    # nearly uniform, yet all rows pick 0, 1
    layer.collect = []
    layer(torch.rand(16, 32) + 1.0)
    X.balance_loss(layer).backward()
    push = layer.router.weight.grad[:, 0]
    suite.check(bool((push[:2] > 0.1).all() and (push[2:] < -0.05).all()),     # a KL from uniform: about 1e-4
                'the balance term lowers the experts every row picks, even while the probabilities are uniform',
                gradient=push.tolist())
    scores = torch.tensor([[3.0, 2.0, 1.0, 0.0]] * 8)
    load = torch.bincount(X.capacity_top_k(scores, 1, 1.0).reshape(-1), minlength=4)
    suite.check(load.tolist() == [2, 2, 2, 2], 'a capacity limit spreads rows over experts deterministically',
                load=load.tolist())


def isolation_and_credit(suite, torch, corpus):
    model = build(torch)
    tr = trainer(torch, model, corpus, accumulation=1)
    for _ in range(5):
        tr.train_step()
    params = dict(model.modules.named_parameters())
    before = {n: p.detach().clone() for n, p in params.items()}
    moments = {n: {k: v.clone() for k, v in tr.opt.state.get(p, {}).items()} for n, p in params.items()}
    tr.options = dataclasses.replace(tr.options, accumulation=2)
    tr.train_step()
    tr.train_step()
    idle = [n for n, p in params.items() if p.grad is None and torch.equal(before[n], p.detach())
            and all(torch.equal(v, tr.opt.state.get(p, {}).get(k)) for k, v in moments[n].items())]
    used = [n for n, p in params.items() if not torch.equal(before[n], p.detach())]
    warmed = [n for n in idle if moments[n]]
    suite.check(len(idle) + len(used) == len(params) and len(warmed) > 0
                and any('.experts.' in n for n in warmed),
                'after warm-up, a two-microbatch update leaves unrouted experts and faculties exactly unchanged '
                '(values, moments, step counts)', idle=len(idle), used=len(used), warmed_idle=len(warmed))
    tr.options = dataclasses.replace(tr.options, accumulation=1)
    tr.opt.zero_grad(set_to_none=True)
    with torch.device(tr.device):
        means = tr.forward(tr.stream.next(), teach=False, sample=True)
    means['reinforce'].backward(retain_graph=True)
    credited = {n for n, p in params.items() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    suite.check(any(n.startswith('r20.si.controller.op_head') for n in credited)
                and any(n.startswith('r20.observe.') for n in credited)
                and any(n.startswith('r21.observe.') and '.experts.' in n for n in credited),
                'the byte loss reaches earlier operation and operand choices, including routed observe experts')
    tr.opt.zero_grad(set_to_none=True)
    means['byte'].backward()
    direct = {n for n, p in params.items() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    suite.check(any(n.startswith('r21.act.') and '.experts.' in n for n in direct)
                and any(n.startswith('r21.si.context.') for n in direct),
                'the byte loss differentiates through the pointer mixture into act experts and the context stack')
    return model


def parity(suite, torch, corpus):
    from elpis_unified.scale import optimizers, training
    model = build(torch)
    tr = trainer(torch, model, corpus, prior_steps=1000)
    for _ in range(3):
        tr.train_step()
    state = tr.stream.state()
    grads = []
    for checkpointing in (False, True):
        tr.options = dataclasses.replace(tr.options, checkpointing=checkpointing)
        tr.stream.load_state(json.loads(json.dumps(state)))
        tr.gen.manual_seed(1)
        orientation = tr.tower.new_state(tr.stream.batch)
        saved_state, saved_cache, tr.state, tr.cache = tr.state, tr.cache, orientation, None
        tr.opt.zero_grad(set_to_none=True)
        means = tr.forward(tr.stream.next(), teach=True, sample=False)
        sum(v for k, v in means.items() if not k.startswith('_')).backward()
        grads.append({n: p.grad.clone() for n, p in model.modules.named_parameters() if p.grad is not None})
        tr.state, tr.cache = saved_state, saved_cache
    a, b = grads
    worst = max(float((a[n] - b[n]).abs().max() / a[n].abs().max().clamp_min(1e-12)) for n in a)
    suite.check(set(a) == set(b) and worst < 1e-5, 'activation checkpointing gives the same gradients', worst=worst)
    values = [torch.randn(7, 5), torch.randn(9)]
    ours = [torch.nn.Parameter(v.clone()) for v in values]
    theirs = [torch.nn.Parameter(v.clone()) for v in values]
    mine = optimizers.HostAdamW(ours, lr=1e-2, betas=(0.9, 0.98), weight_decay=0.05)
    ref = torch.optim.AdamW(theirs, lr=1e-2, betas=(0.9, 0.98), weight_decay=0.05, foreach=False)
    for step in range(4):
        for p, q in zip(ours, theirs):
            g = torch.randn_like(p)
            p.grad, q.grad = g.clone(), g.clone()
        mine.step()
        ref.step()
    suite.check(all(bool((p - q).abs().max() < 1e-6) for p, q in zip(ours, theirs)),
                'host-state AdamW takes the same steps as torch AdamW')
    first = training.generate(model, b'The SI controller ', 12, budget=3)
    second = training.generate(model, b'The SI controller ', 12, budget=3, routing='packed')
    suite.check(first == second, 'packed routing generates the same bytes as the reference path',
                reference=first.hex(), packed=second.hex())


def memory_estimate(suite, torch, corpus):
    from elpis_unified.scale import memory
    model = build(torch)
    tr = trainer(torch, model, corpus, prior_steps=0, budget=4)
    params = {p.data_ptr() for p in model.tower.parameters()}
    seen, total = set(), [0]

    def pack(t):
        if t.data_ptr() not in params and (t.data_ptr(), t.numel()) not in seen:
            seen.add((t.data_ptr(), t.numel()))
            total[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        means = tr.forward(tr.stream.next(), teach=False, sample=True)
    ratio = total[0] / (4 * memory.event_floats(model.config) * means['_events'])
    suite.metric('activation_estimate_ratio', round(ratio, 3))
    suite.check(0.6 <= ratio <= 1.3, 'measured activations per event match the memory planner', ratio=round(ratio, 3))
    e = memory.estimate(model.config, streams=4, length=24, budget=3, device='cuda:0')
    host = memory.estimate(model.config, streams=4, length=24, budget=3, optimizer='adamw-host', device='cuda:0')
    suite.check(e['gib']['optimizer_device'] > 0 and host['gib']['optimizer_device'] == 0
                and host['gib']['optimizer_host'] == e['gib']['optimizer_device']
                and memory.feasibility(e, device='cuda:0', capacity_gib=0.5, host_gib=64)['feasible'] is False,
                'optimizer residency moves the moments and an oversized request is refused')


def corpus_data(suite, torch, corpus, directory):
    from elpis_unified.scale import corpus as data
    stream = data.Stream(corpus, 3, 16, 7)
    chunks = [stream.next() for _ in range(3)]
    shifted = all(bool((c.y[:, :-1][c.mask[:, 1:]] == c.x[:, 1:][c.mask[:, 1:]]).all()) for c in chunks)
    windows = all(bool((c.window[..., 3][c.mask] == c.x[c.mask]).all()) for c in chunks)
    suite.check(shifted and windows and all(bool(c.mask.any()) for c in chunks),
                'targets are the next byte of the same document and windows end at the current byte')
    record = data.context_pages(b'abcabd')[0].tolist()
    suite.check(record[8:16] == [ord('a')] * 8 and record[16:24] == [ord('b')] * 8 and record[25] == ord('d'),
                'resident pages key byte pairs to what followed them, from preceding bytes only', record=record[8:32])
    val, train = corpus.split(True), corpus.split(False)
    manifest = corpus.manifest()
    suite.check(not set(val) & set(train) and [d.path for d in data.Corpus(directory).split(True)] ==
                [d.path for d in val] and all(len(f['sha256']) == 64 for f in manifest['files']),
                'validation documents are disjoint and deterministic; every file is recorded with its digest')
    blob = directory.parent / 'nul'
    blob.mkdir(exist_ok=True)
    (blob / 'a.txt').write_bytes(b'x\x00y')
    suite.check(data.Corpus(blob).read(data.Corpus(blob).documents[0]) == b'x\x1ay',
                'NUL, the absent marker, is substituted')


def checkpoints(suite, torch, corpus, work):
    from elpis_unified.scale import checkpoint as ckpt
    from elpis_unified.scale import factory, growth
    model = build(torch)
    frozen = factory.native_digest(model.tower)
    tr = trainer(torch, model, corpus)
    for _ in range(3):
        tr.train_step()
    path = tr.save(work / 'step-000000003', model.manifest())
    ahead = [tr.train_step()['total'] for _ in range(3)]
    other = build(torch)
    tr2 = trainer(torch, other, corpus)
    tr2.load(path)
    again = [tr2.train_step()['total'] for _ in range(3)]
    same = all(torch.equal(x, y) for x, y in zip(model.modules.state_dict().values(),
                                                  other.modules.state_dict().values()))
    suite.check(ahead == again and same, 'resume from a checkpoint reproduces losses and weights exactly',
                ahead=ahead, again=again)
    from elpis_unified.scale import training
    training.generate(model, b'The ', 6, budget=3)
    suite.check(factory.native_digest(model.tower) == frozen,
                'training, resume and generation leave every frozen native value unchanged')
    manifest = ckpt.read_manifest(path)
    shard = path / manifest['shards'][0]['file']
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 1
    shard.write_bytes(bytes(data))
    suite.expect_raise(lambda: dict(ckpt.tensors(path)), ValueError, 'a corrupted shard is refused', match='digest')
    tr.save(work / 'grow', model.manifest())
    cfg = model.config
    wider = dataclasses.replace(cfg, observe=dataclasses.replace(cfg.observe, experts=cfg.observe.experts + 3))
    grown = factory.build_elpis(config=wider)
    report = growth.warm_start(grown, work / 'grow')
    expected = 3 * sum(p.numel() for p in grown.modules['r21']['observe'].layers[0].experts[0].parameters())
    suite.check(report['summary']['reused'] > 0 and report['summary']['incompatible'] == 0
                and report['summary']['new'] == expected and report['categories']['expanded']['tensors'] == 1
                and 'r21.observe.layers.0' in report['routing'],
                'growth keeps every existing weight, adds the new experts fresh and reports routing changes',
                summary=report['summary'], routing=report['routing'].get('r21.observe.layers.0'))


def sessions(suite, torch, corpus):
    model = build(torch)
    tr = trainer(torch, model, corpus)
    tr.train_step()
    tr.train_step()
    carried = tr.carried
    advanced = carried.memory.clock == 2 * tr.stream.length
    carried.memory.state[:] = 1.0
    carried.memory.tags[:] = 5
    carried.commit = torch.ones_like(carried.commit)
    carried.reset(torch.tensor([1]))
    suite.check(advanced and bool((carried.memory.state[1] == 0).all()) and bool((carried.memory.tags[1] == -1).all())
                and int(carried.commit[1]) == 0 and bool((carried.memory.state[0] == 1).all())
                and int(carried.commit[0]) == 1,
                'the ERSA memory, commitment and objective carry across chunks and reset only for new documents',
                clock=carried.memory.clock)


def lookahead(suite, torch):
    from elpis_unified.dispatch.r20 import attach, evaluate, train
    from elpis_unified.dispatch.r20.config import R20Config
    from elpis_unified.scale import factory
    towers = []
    for on in (False, True):
        tower = factory.build_tower(7)
        attach(tower, R20Config(lookahead=on))
        towers.append(tower)
    plain, ahead = (t.relational.r20.state_dict() for t in towers)
    ep = train.episode_of('spell', 7, 6, 3, 2, torch.Generator().manual_seed(2))
    a, b = evaluate.run(towers[0], ep), evaluate.run(towers[1], ep)
    env = evaluate.run(towers[1], ep, mode='supplied_both')
    rows = torch.arange(env.n)
    letters = env.obj_has & (env.obj_prog == 1)
    suite.check(set(ahead) - set(plain) == {'act.ahead.weight'}
                and all(torch.equal(plain[k], ahead[k]) for k in plain)
                and torch.equal(a.answer, b.answer)
                and bool((env._remaining(rows)[letters] == env.obj_rec[letters, 3]).all()),
                'the keep-decision lookahead is opt-in, starts neutral and reads the byte that would remain',
                resumed_rows=int(letters.sum()))


def legacy_unreachable(suite, torch, corpus):
    from elpis_unified.native import engine, r17
    from elpis_unified.relational import memory_training
    from elpis_unified.scale import training
    from elpis_unified.si import core as si_core
    model = build(torch)
    tr = trainer(torch, model, corpus)

    class Legacy(RuntimeError):
        pass

    def refuse(*a, **kw):
        raise Legacy('legacy decision called')
    targets = [(engine, n) for n in ('perceive', 'act', 'run_episode', 'prepare_episode')] \
        + [(r17, 'decide'), (r17, 'compose'), (r17, 'point'), (si_core.SIContext, 'control'),
           (memory_training, '_execute')]
    saved = []
    try:
        for owner, name in targets:
            saved.append((owner, name, owner.__dict__[name]))
            setattr(owner, name, refuse)
        tr.train_step()
        out = training.generate(model, b'The ', 6, budget=3)
    finally:
        for owner, name, value in saved:
            setattr(owner, name, value)
    suite.check(len(out) == 6, 'corpus training and generation call no legacy decision policy')


def curriculum_continuity(suite, torch, work):
    """Structured and corpus updates share one optimizer: stages keep their rate, no gradient is applied twice, and a
    run stopped inside the joint stage continues to the same weights."""
    from elpis_unified.scale import corpus as data
    from elpis_unified.scale import factory, training
    stages = (training.StageSpec('pairs', 'structured', 2, 2e-3, families=training.STRUCTURED['pairs']),
              training.StageSpec('joint', 'joint', 6, 5e-4, families=training.STRUCTURED['pairs']))

    def start(name):
        model = build(torch, preset='elpis-dev')
        stream = data.Stream(data.Corpus(work / 'corpus'), 2, 16, 7)
        return training.Curriculum(model, stream, stages, work / name,
                                   {'native_digest': factory.native_digest(model.tower)},
                                   options=training.CorpusOptions(lr=1e-3, budget=3, accumulation=2), rows=2,
                                   report=lambda *_: None)

    whole = start('whole')
    whole.run()
    first = start('split')
    first.run(max_steps=5)                                        # inside the joint stage, after a structured step
    second = start('split')
    resumed = second.resume()
    second.run()
    weights = lambda c: c.corpus.modules.state_dict()                                        # noqa: E731
    differ = [k for k, v in weights(whole).items() if not torch.equal(v, weights(second)[k])]
    suite.check(resumed and not differ and second.structured.step == whole.structured.step,
                'a curriculum stopped inside the joint stage resumes to the same weights', differing=differ[:4])
    logged = [json.loads(line)['stage'] for line in (work / 'whole' / 'structured.jsonl').read_text().splitlines()]
    suite.check(logged == ['pairs'] * 2 + ['joint'] * 3, 'every structured step is logged', logged=logged)
    suite.check([g['lr'] for g in whole.corpus.opt.param_groups] == [5e-4] and whole.corpus.micro == 0,
                'every update of a stage uses the stage\'s learning rate and completes its accumulation',
                lr=[g['lr'] for g in whole.corpus.opt.param_groups])

    other = start('split')
    other.manifest['native_digest'] = '0' * 64
    suite.expect_raise(other.resume, ValueError, 'a checkpoint is refused over other frozen components',
                       match='frozen')

    a, b = start('clean'), start('stale')
    for c in (a, b):
        c.structured.train_step(c.structured.batch('tchain', 2), 1.0)
    a.corpus.opt.zero_grad(set_to_none=True)
    for c in (a, b):
        while not c.corpus.train_step()['updated']:
            pass
    differ = [k for k, v in weights(a).items() if not torch.equal(v, weights(b)[k])]
    suite.check(not differ, 'a corpus update applies none of the preceding structured step\'s gradients',
                differing=differ[:4])


def half_precision(suite, torch, corpus):
    """bf16, the default on the target card: corpus and structured updates give finite losses and move the weights."""
    model = build(torch, preset='elpis-dev')
    tr = trainer(torch, model, corpus, precision='bf16')
    before = [p.detach().clone() for p in tr.modules.parameters()]
    corpus_total = tr.train_step()['total']
    from elpis_unified.scale import runtime
    structured = runtime.ScaleTrainer(model.tower, 7, rows=2, precision='bf16')
    structured_total = structured.train_step(structured.batch('tchain', 2), 1.0)['total']
    moved = sum(int(not torch.equal(a, b)) for a, b in zip(before, tr.modules.parameters()))
    finite = all(bool(torch.isfinite(p).all()) for p in tr.modules.parameters())
    suite.check(finite and moved > 0 and corpus_total < 1e3 and structured_total < 1e3,
                'bf16 corpus and structured updates are finite and change the weights', moved=moved)
    suite.expect_raise(lambda: trainer(torch, model, corpus, precision='fp16'), ValueError,
                       'fp16 is refused rather than trained with overflowing gradients', match='precision')


def curriculum_families(suite, torch):
    """Every family R20 trained is in the curriculum and takes a structured step through the substrate."""
    from elpis_unified.dispatch.r20 import train as t20
    from elpis_unified.scale import runtime, training
    staged = {f for name, stage in training.STRUCTURED.items() if name != 'all' for f in stage}
    missing = sorted(set(t20.ALL) - staged)
    held = sorted(staged & {'register_chase', 'register_chain'})
    model = build(torch, preset='elpis-dev')
    trainer_ = runtime.ScaleTrainer(model.tower, 7, rows=2)
    failed = []
    for family in sorted(staged):
        try:
            trainer_.train_step(trainer_.batch(family, 16 if family == 'counted' else 3), 0.5)
        except Exception as error:                                                          # noqa: BLE001
            failed.append(f'{family}: {type(error).__name__}: {error}'[:120])
        trainer_.step += 1
    suite.check(not missing and not held and not failed,
                f'all {len(staged)} curriculum families cover R20\'s training families and train; the held-out '
                'register chains stay out', missing=missing, held=held, failed=failed[:3])


def command_line(suite, torch, work):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src',
                                                                             'OODA/Hermes/src')),
               PYTHONDONTWRITEBYTECODE='1')

    def cli(*args):
        return subprocess.run([sys.executable, '-B', '-m', 'elpis_unified.scale.train', *args], env=env,
                              capture_output=True, text=True, timeout=600)
    p = cli('--preset', 'elpis-200m', '--plan-only', '--hardware', 'ouroboros')
    plan = json.loads(p.stdout)
    suite.check(p.returncode == 0 and plan['training']['feasibility']['feasible']
                and plan['parameters']['total'] > 199_000_000,
                'plan-only resolves the 200M preset against the Ouroboros profile without allocating it')
    p = cli('--preset', 'elpis-4b', '--dry-run', '--hardware', 'ouroboros', '--dataset', str(work / 'corpus'),
            '--output-dir', str(work / 'dry'))
    suite.check(p.returncode == 2 and 'infeasible' in p.stderr,
                'an infeasible 4B request on one 24 GiB card stops with the reason before any large allocation',
                code=p.returncode)
    p = cli('--target-params', '1M', '--plan-only')
    suite.check(p.returncode == 1 and 'error:' in p.stderr, 'an impossible target exits with an error', code=p.returncode)
    out = work / 'run'
    common = ('--preset', 'elpis-dev', '--device', 'cpu', '--dataset', str(work / 'corpus'), '--output-dir', str(out),
              '--native', 'none', '--steps-scale', '0.001', '--microbatch', '2', '--length', '16')
    first = cli(*common, '--max-steps', '9')
    second = cli(*common, '--resume')
    report = json.loads((out / 'report.json').read_text()) if (out / 'report.json').exists() else {}
    suite.check(first.returncode == 0 and second.returncode == 0 and report.get('progress', {}).get('stage') == 8
                and report.get('validation', {}).get('bytes', 0) > 0,
                'the whole curriculum runs, stops, resumes and reports validation bytes',
                first=first.stderr[-300:], second=second.stderr[-300:])


def learning(suite, torch, work):
    from elpis_unified.scale import corpus as data
    from elpis_unified.scale import runtime, training
    tiny = work / 'tiny'
    tiny.mkdir(exist_ok=True)
    (tiny / 'a.txt').write_bytes(b'the cat sat on the mat. the cat sat on the mat. ' * 4)
    corpus = data.Corpus(tiny, validation_fraction=0.0)
    model = build(torch)
    tr = training.CorpusTrainer(model, data.Stream(corpus, 4, 32, 7),
                                training.CorpusOptions(lr=3e-3, budget=3, prior_steps=30))
    losses = [tr.train_step()['byte'] for _ in range(60)]
    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    suite.metric('byte_overfit', {'first': round(first, 4), 'last': round(last, 4)})
    suite.check(last < 0.5 * first, 'the byte objective is learned on a repeated text', first=first, last=last)
    dev = build(torch, preset='elpis-dev')
    st = runtime.ScaleTrainer(dev.tower, 7, lr=3e-3, rows=8, variation=False)
    from elpis_unified.dispatch.r20 import train as t20
    fixed = [t20.episode_of('sum', 7, 8, 3, 40_000 + k, st.gen) for k in range(2)]
    for i in range(200):
        st.train_step(fixed[i % 2], max(0.0, 1.0 - i / 120))
    right = total = 0
    for batch in fixed:
        env = runtime.run(dev.tower, batch)
        mask, status = batch.mask.reshape(-1), batch.status.reshape(-1).long()
        ok = torch.where(status == 0, (env.answer == batch.y.reshape(-1).long()) & (env.outcome == 0),
                         env.outcome == 1)
        right, total = right + int(ok[mask].sum()), total + int(mask.sum())
    suite.metric('structured_overfit', {'correct': right, 'total': total})
    suite.check(right >= 0.95 * total, 'computed answers are learned autonomously through the substrate',
                correct=right, total=total)


def main() -> int:
    add_repo_paths()
    import torch
    torch.set_num_threads(1)
    suite = Suite('q21_scale', 'R21', seed=7)
    with tempfile.TemporaryDirectory(prefix='elpis-q21-') as tmp:
        work = Path(tmp)
        directory = write_corpus(work / 'corpus')
        from elpis_unified.scale import corpus as data
        corpus = data.Corpus(directory)

        def mechanics(s):
            planning(s, torch)
            ownership_and_identity(s, torch)
            experts(s, torch)
            rows_independent(s, torch)
            isolation_and_credit(s, torch, corpus)
            parity(s, torch, corpus)
            memory_estimate(s, torch, corpus)
            corpus_data(s, torch, corpus, directory)
            checkpoints(s, torch, corpus, work)
            sessions(s, torch, corpus)
            lookahead(s, torch)
            legacy_unreachable(s, torch, corpus)
            curriculum_continuity(s, torch, work)
            half_precision(s, torch, corpus)
            curriculum_families(s, torch)
            command_line(s, torch, work)
        suite.run_groups([('mechanics', mechanics), ('learning', lambda s: learning(s, torch, work))])
    return suite.finish()


if __name__ == '__main__':
    run_main(main)
