"""Train an Elpis model of any size on a local byte corpus.

    python -m elpis_unified.scale.train --preset elpis-200m --dataset DIR --output-dir DIR
    python -m elpis_unified.scale.train --target-params 750M --dataset DIR --output-dir DIR
    python -m elpis_unified.scale.train --preset elpis-1b --plan-only            # resolve, estimate, stop

The resolved configuration and memory estimate are printed before anything large is allocated; an infeasible request
stops there with the reason."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path

from . import accounting as acc
from . import hardware as hw
from . import memory
from . import native as native_stage
from .config import OWNERS
from .optimizers import OPTIMIZERS
from .planner import POLICIES, PlanError, parse_count, plan_architecture
from .presets import NAMES, SIZES, preset

EXIT_USAGE, EXIT_INFEASIBLE = 1, 2
ROWS_EPISODE = 64             # structured-stage allowance: events per row of one episode step


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='python -m elpis_unified.scale.train', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    model = p.add_argument_group('model (give one)')
    model.add_argument('--preset', choices=NAMES)
    model.add_argument('--target-params', help='total parameters including frozen ones, e.g. 750M, 1.5B')
    model.add_argument('--target-trainable-params', help='trainable parameters only')
    model.add_argument('--allocation-policy', default='balanced_native', choices=sorted(POLICIES))
    model.add_argument('--allocation-config', type=Path, help='file with an "allocation" mapping (JSON or key: value)')
    model.add_argument('--active-params', help='active parameters per event, e.g. 150M')
    model.add_argument('--experts-per-event', help='top-k experts (default 2), e.g. 1 or observe=2,decide=1')
    model.add_argument('--context-length', type=int, help='bytes of SI context')
    model.add_argument('--context-layers', type=int)
    machine = p.add_argument_group('hardware')
    machine.add_argument('--hardware', default='auto', choices=['auto', 'cpu', 'cuda', *hw.PROFILES])
    machine.add_argument('--device')
    machine.add_argument('--precision', default='auto', choices=['auto', 'fp32', 'bf16'])
    machine.add_argument('--optimizer', default='adamw', choices=OPTIMIZERS)
    machine.add_argument('--optimizer-offload', action='store_true', help='AdamW moments in host memory')
    machine.add_argument('--activation-checkpointing', action='store_true')
    machine.add_argument('--microbatch', type=int, help='parallel document streams (default: largest that fits)')
    machine.add_argument('--gradient-accumulation', type=int, default=0, help='0: reach 8 streams per update')
    data = p.add_argument_group('data and run')
    data.add_argument('--dataset', type=Path, help='a text/jsonl file or a directory of them')
    data.add_argument('--text-field', default='text')
    data.add_argument('--validation-fraction', type=float, default=0.05)
    data.add_argument('--length', type=int, default=64, help='bytes per chunk and stream')
    data.add_argument('--budget', type=int, default=4, help='events per byte')
    data.add_argument('--output-dir', type=Path)
    data.add_argument('--resume', nargs='?', const='latest', help='resume from OUTPUT_DIR (or a checkpoint path)')
    data.add_argument('--warm-start', type=Path, help='copy compatible weights from a smaller model\'s checkpoint')
    data.add_argument('--native', default='train', help="'train' (stage 0), 'none' (unqualified) or a state file")
    data.add_argument('--seed', type=int, default=7)
    data.add_argument('--lr', type=float, default=3e-4)
    data.add_argument('--steps-scale', type=float, default=1.0, help='multiplies every stage length')
    data.add_argument('--stages', help='comma-separated curriculum stages (default: all)')
    data.add_argument('--max-steps', type=int, help='stop (and checkpoint) after this many steps')
    data.add_argument('--save-every', type=int, default=500)
    data.add_argument('--keep', type=int, default=3, help='checkpoints kept')
    p.add_argument('--plan-only', action='store_true', help='resolve and estimate; allocate nothing')
    p.add_argument('--dry-run', action='store_true', help='also build on the meta device and check the data')
    return p


def experts_option(text):
    if text is None:
        return None                                  # the planner's default
    if '=' not in text:
        return int(text)
    return {k.strip(): int(v) for k, v in (item.split('=') for item in text.split(','))}


def parse_allocation(text: str) -> dict:
    """``{"allocation": {...}}`` as JSON, or the same mapping written as ``allocation: {si: .2, ...}`` or one
    ``owner: share`` per line."""
    try:
        data = json.loads(text)
        data = data.get('allocation', data)
    except json.JSONDecodeError:
        data = {k: float(v) for k, v in re.findall(r'\b([a-z]+)\s*:\s*([0-9]*\.?[0-9]+)', text)}
    unknown = sorted(set(data) - set(OWNERS))
    if unknown or not data:
        raise ValueError(f'allocation needs shares for {", ".join(OWNERS)}; got {sorted(data) or "nothing"}')
    return {k: float(v) for k, v in data.items()}


def allocation_option(args):
    if args.allocation_config is None:
        return args.allocation_policy
    return parse_allocation(args.allocation_config.read_text())


def make_plan(args):
    given = [x for x in (args.preset, args.target_params, args.target_trainable_params) if x]
    if len(given) != 1:
        raise ValueError('give exactly one of --preset, --target-params, --target-trainable-params')
    options = {'allocation_policy': allocation_option(args), 'experts_per_event': experts_option(args.experts_per_event),
               'context_length': args.context_length, 'context_layers': args.context_layers}
    if args.active_params:
        options['active_parameter_budget'] = parse_count(args.active_params)
    if args.preset == 'elpis-dev':
        return preset('elpis-dev')
    if args.preset:
        return preset(args.preset, **options)
    if args.target_params:
        return plan_architecture(parse_count(args.target_params), **options)
    return plan_architecture(parse_count(args.target_trainable_params), trainable_only=True, **options)


def resolve_training(args, plan, resolved) -> dict:
    """Microbatch, accumulation, checkpointing and the memory estimate for the chosen device."""
    cfg, device = plan.config, resolved['device']
    optimizer = 'adamw-host' if args.optimizer_offload and args.optimizer == 'adamw' else args.optimizer
    storage = resolved['discovered'].get('storage')
    common = dict(budget=args.budget, precision=resolved['precision'], optimizer=optimizer, device=device)
    if args.microbatch:
        streams, length, checkpointing = args.microbatch, args.length, args.activation_checkpointing
    else:
        found = memory.choose_microbatch(cfg, length=args.length, capacity_gib=resolved['capacity_gib'],
                                         host_gib=resolved['host_gib'], **common)
        streams, length, checkpointing = found or (1, args.length, True)
        checkpointing = checkpointing or args.activation_checkpointing
    estimate = memory.estimate(cfg, streams=streams, length=length, checkpointing=checkpointing, keep=args.keep,
                               **common)
    check = memory.feasibility(estimate, device=device, capacity_gib=resolved['capacity_gib'],
                               host_gib=resolved['host_gib'],
                               storage_free_gib=None if storage is None else storage['free_gib'])
    accumulation = args.gradient_accumulation or max(1, round(8 / streams))
    return {'streams': streams, 'length': length, 'accumulation': accumulation, 'budget': args.budget,
            'precision': resolved['precision'], 'optimizer': optimizer, 'checkpointing': checkpointing,
            'memory': estimate, 'feasibility': check}


def report_plan(plan, resolved, training, args) -> dict:
    from .training import curriculum
    stages = curriculum(args.steps_scale, args.lr, args.budget)
    if args.stages:
        stages = tuple(s for s in stages if s.name in args.stages.split(','))
    cfg = plan.config
    expert_layers = {o: (s.experts, s.hidden, s.active) for o, s in
                     (('si', cfg.si), ('observe', cfg.observe), ('orient', cfg.orient), ('decide', cfg.decide),
                      ('act', cfg.act)) if s is not None}
    parameters = {'total': plan.counts['total'], 'trainable': plan.counts['trainable'],
                  'frozen': acc.FROZEN_PARAMETERS, 'by_owner': plan.counts.get('by_owner'),
                  'active_per_event': max(a['per_event'] for a in plan.active.values()),
                  'always_active': max(a['always'] for a in plan.active.values())}
    if plan.target:
        parameters['target'] = plan.target
        parameters['error_percent'] = round(100 * plan.error, 4)
    return {'name': cfg.name, 'parameters': parameters,
            'geometry': {'width': cfg.width, 'blocks': cfg.blocks, 'heads': cfg.heads, 'kv_heads': cfg.kv_heads,
                         'context': None if cfg.context is None else dataclasses.asdict(cfg.context),
                         'experts (count, hidden, active)': expert_layers},
            'planner_notes': plan.notes,
            'hardware': {'device': resolved['device'], 'precision': resolved['precision'],
                         'capacity_gib': resolved['capacity_gib'], 'host_gib': resolved['host_gib'],
                         'profile': resolved['profile'], 'notes': resolved['notes']},
            'training': training, 'curriculum': {s.name: s.steps for s in stages},
            'qualification': 'CUDA execution is implemented but has not been run or qualified'
            if resolved['device'].startswith('cuda') else 'CPU'}


def writable(directory: Path) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / f'.probe-{os.getpid()}'
    probe.write_text('ok')
    probe.unlink()
    return True


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        plan = make_plan(args)
        resolved = hw.resolve(args.hardware, args.device, args.precision, args.output_dir,
                              planning_only=args.plan_only or args.dry_run)
        training = resolve_training(args, plan, resolved)
        summary = report_plan(plan, resolved, training, args)
    except (ValueError, PlanError, RuntimeError, FileNotFoundError) as error:
        print(f'error: {error}', file=sys.stderr)
        return EXIT_USAGE
    print(json.dumps(summary, indent=2, default=str), flush=True)
    feasible = training['feasibility']['feasible']
    if not feasible:
        m = training['memory']
        print(f'infeasible: needs {m["device_peak_gib"]} GiB on the device and {m["host_peak_gib"]} GiB of host '
              f'memory (available {resolved["capacity_gib"]} / {resolved["host_gib"]}); margins '
              f'{training["feasibility"]}. Options: --optimizer adafactor, --optimizer-offload, '
              '--activation-checkpointing, a smaller --microbatch/--length, or a smaller model.', file=sys.stderr)
    if args.plan_only:
        return 0
    if args.dataset is None or args.output_dir is None:
        print('error: --dataset and --output-dir are required to train', file=sys.stderr)
        return EXIT_USAGE
    if args.dry_run:
        from .corpus import Corpus
        from .factory import build_elpis
        meta = build_elpis(config=plan.config, device='meta')
        data = Corpus(args.dataset, validation_fraction=args.validation_fraction, text_field=args.text_field).manifest()
        writable(args.output_dir)
        print(json.dumps({'dry_run': {'meta_trainable': meta.trainable(), 'planned': plan.counts['trainable'],
                                      'match': meta.trainable() == plan.counts['trainable'],
                                      'corpus': {k: data[k] for k in ('documents', 'validation_documents', 'bytes')},
                                      'output_dir_writable': True, 'feasible': feasible}}, indent=2), flush=True)
        return 0 if feasible else EXIT_INFEASIBLE
    if not feasible:
        return EXIT_INFEASIBLE
    return run(args, plan, resolved, training, summary)


def run(args, plan, resolved, training, summary) -> int:
    from .corpus import Corpus, Stream
    from .factory import build_elpis
    from .growth import warm_start
    from .training import CorpusOptions, CorpusTrainer, Curriculum, curriculum, generate
    out = args.output_dir
    writable(out)
    corpus = Corpus(args.dataset, validation_fraction=args.validation_fraction, text_field=args.text_field)
    checkpoint = None
    if args.native == 'train':
        checkpoint = native_stage.train_reference(args.seed, out / 'native')
    elif args.native != 'none':
        checkpoint = Path(args.native)
    else:
        print('warning: --native none: the frozen native components are untrained; this run is not qualified')
    model = build_elpis(config=plan.config, plan=None, device=resolved['device'], seed=args.seed,
                        native_checkpoint=checkpoint)
    model.plan = plan
    manifest = model.manifest() | {'data': corpus.manifest(), 'hardware': resolved['discovered'],
                                   'training': {k: v for k, v in training.items() if k != 'memory'},
                                   'native_checkpoint': None if checkpoint is None else str(checkpoint),
                                   'native_qualified': args.native != 'none'}
    options = CorpusOptions(lr=args.lr, budget=training['budget'], accumulation=training['accumulation'],
                            precision=training['precision'], optimizer=training['optimizer'],
                            checkpointing=training['checkpointing'])
    stream = Stream(corpus, training['streams'], training['length'], args.seed)
    stages = curriculum(args.steps_scale, args.lr, training['budget'])
    if args.stages:
        stages = tuple(s for s in stages if s.name in args.stages.split(','))
    runner = Curriculum(model, stream, stages, out, manifest, options=options, rows=max(2, training['streams']),
                        keep=args.keep, save_every=args.save_every)
    if args.warm_start and not args.resume:
        growth = warm_start(model, args.warm_start)
        (out / 'growth.json').write_text(json.dumps(growth, indent=2) + '\n')
        print(json.dumps({'warm_start': growth['summary']}, indent=2))
    if args.resume:
        try:
            found = runner.resume(None if args.resume == 'latest' else Path(args.resume))
        except ValueError as error:
            print(f'error: {error}', file=sys.stderr)
            return EXIT_USAGE
        print(f'resumed at stage {runner.progress} ' if found else 'nothing to resume; starting')
    elif (out / 'latest.json').exists():
        print(f'error: {out} already holds a run; pass --resume or choose another directory', file=sys.stderr)
        return EXIT_USAGE
    (out / 'config.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    started = time.time()
    progress = runner.run(max_steps=args.max_steps)
    validation = Stream(corpus, training['streams'], training['length'], args.seed + 1, validation=True)
    evaluation = runner.corpus.evaluate(validation)
    sample = generate(model, b'The ', 64, temperature=0.8, seed=args.seed, budget=training['budget'])
    report = {'progress': progress, 'corpus_steps': runner.corpus.step, 'validation': evaluation,
              'seconds': round(time.time() - started, 1), 'sample': sample.decode('latin-1'),
              'qualified': False}
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
