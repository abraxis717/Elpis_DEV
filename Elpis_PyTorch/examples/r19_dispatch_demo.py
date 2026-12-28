#!/usr/bin/env python3
"""R19 authoritative dispatch, one byte at a time over the frozen components.

    python -B examples/r19_dispatch_demo.py [--checkpoint base-7.pt] [--supplied]

Every byte is one transaction: the SI controller chooses each operation until ACT or MISS. Without a checkpoint the
banks are untrained, so the choices are meaningless; the contracts are the point. ``--supplied`` follows the labelled
program instead (a diagnostic, never used in evaluation) to show the exact operands the frozen components receive.
"""
from __future__ import annotations

import argparse


def main() -> int:
    import torch

    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.dispatch import banks, evaluate, train
    from elpis_unified.dispatch.banks import OPS
    from elpis_unified.dispatch.session import Session
    from elpis_unified.relational import RelationalConfig

    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', help='a tools/r19_experiments.py checkpoint of the same seed')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--supplied', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    tower = UnifiedTower(TowerConfig(seed=args.seed, relational=RelationalConfig(dense_hidden=64)))
    tower.set_mode(False)
    banks.attach(tower)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        tower.relational.r19.load_state_dict(state['banks'])
    tower.requires_grad_(False)                                     # sessions require a frozen tower
    tower.authority.capture()                                       # bound to this weight generation
    ep = train.episode_of('register_lookup', args.seed, 1, 2, 3)     # store a retrieved value, recall it at '!'

    def show(t, env, answer):
        ops = ' '.join(OPS[o] for o in env.ops_log[0 if env.n == 1 else t].tolist() if o >= 0)
        byte = chr(int(ep.x[0, t])) if 32 <= int(ep.x[0, t]) < 127 else f'0x{int(ep.x[0, t]):02x}'
        target = f'  answer {answer}  wanted {int(ep.y[0, t])}' if bool(ep.mask[0, t]) else ''
        print(f'{t:3d} {byte:>5s}  {ops}{target}')

    if args.supplied:
        env = evaluate.run(tower, ep, mode='supplied_both')
        for t in range(ep.x.shape[1]):
            show(t, env, int(env.answer[t]))
    else:
        session = Session(tower, ep.pages[0], signal=None if ep.signal is None else ep.signal[:1])
        for t in range(ep.x.shape[1]):
            answer, env = session.step(int(ep.x[0, t]))
            show(t, env, answer)
        session.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
