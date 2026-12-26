#!/usr/bin/env python3
"""Minimal R15 usage: attach the opt-in control adapters, admit resident pages, act, inspect the events.

    python examples/control_demo.py [CHECKPOINT]

Without a checkpoint the adapters are untrained and act directly (their heads start at zero). A checkpoint is
what ``tools/r15_experiments.py train r15 SEED --cache DIR`` writes (``DIR/r15-SEED.pt``).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')]

import torch  # noqa: E402

from elpis_unified import TowerConfig, UnifiedTower  # noqa: E402
from elpis_unified.recurrent import adapters, config, data  # noqa: E402
from elpis_unified.recurrent.session import ControlSession  # noqa: E402
from elpis_unified.relational import RelationalConfig  # noqa: E402


def main() -> None:
    torch.set_num_threads(1)
    payload = torch.load(sys.argv[1], map_location='cpu', weights_only=False) if len(sys.argv) > 1 else None
    seed = payload['spec']['seed'] if payload else 40001
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64, memory={})))
    adapters.attach(tower, config.ControlConfig())
    if payload:
        named = dict(tower.named_parameters())
        with torch.no_grad():
            for name, value in payload['trainable'].items():
                named[name].copy_(value)
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()

    episode = data.make('chase', 123, 1, depths=(3,), ask_rate=1.0, length=12, symbols=False)
    session = ControlSession(tower)
    session.admit_initial(episode.pages[0], episode.x[0, :1])      # resident pages once, then bytes
    for t in range(episode.x.shape[1] - 1):
        ticket, logits, report = session.prepare_relational()       # typed events; nothing published yet
        if episode.mask[0, t]:
            print(f'position {t}: answer {chr(int(logits[0].argmax()))!r} (gold {chr(int(episode.y[0, t]))!r}) '
                  f'source={report["source"]} reads={report["reads"]} ops={report["ops"]}')
        session.commit(ticket, torch.tensor([[int(episode.x[0, t + 1])]]))   # exactly once, with feedback
    print('read service:', dict(session.reads.counters))
    session.retire()


if __name__ == '__main__':
    main()
