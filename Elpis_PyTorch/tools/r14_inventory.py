#!/usr/bin/env python3
"""R14A: the ERSA memory authority and mutation inventory, measured from the code.

    python -B tools/r14_inventory.py --out evidence/R14/ERSA_MEMORY_AUTHORITY.json

Every object involved in the recurrence is classified (parameter, buffer, mutable runtime state, temporary,
immutable configuration) with its shape and bytes; every path that writes recurrent state is listed with the
component that decides it; the frozen controller's gate statistics on byte streams show what it does to stored
content.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')]
sys.path.insert(0, str(ROOT / 'qualification'))

ALPHABETS = {'digits': range(48, 58), 'letters': range(65, 81), 'symbols': range(113, 123), 'values': range(97, 113)}

MUTATIONS = [
    {'path': 'byte encoding (initial prefix admission, commit, observe_external)', 'writes': ['associative matrices '
     'columns 3..31', 'convolution tail', 'external byte position', 'orientation'], 'decided_by':
     'frozen byte-driven controller (q, k, v, gates of the frozen block) from the embedded byte'},
    {'path': 'geometric conditioning (Tower.condition, at byte boundaries)', 'writes': ['protected columns 0..2'],
     'decided_by': 'frozen geometry operator and the temporal publication'},
    {'path': 'ingress code (Session.admit with a code)', 'writes': ['protected column 0'],
     'decided_by': 'the caller (external)'},
    {'path': 'Core.backbone.put', 'writes': ['one protected column'], 'decided_by': 'the caller (external)'},
    {'path': 'reset_active (new request boundary)', 'writes': ['columns 3..31 zeroed', 'convolution tail zeroed',
     'external byte position reset'], 'decided_by': 'the caller (external)'},
    {'path': 'observe.stimulate / orient.stimulate (R12/R13)', 'writes': ['nothing directly: a capped payload added '
     'to the next byte embedding'], 'decided_by': 'learned relational controller, acting only through the frozen '
     'projections (indirect control)'},
    {'path': 'orient.evolve (R13)', 'writes': ['associative matrices columns 3..31', 'convolution tail',
     'no external byte position'], 'decided_by': 'learned payload through the frozen projections (indirect)'},
]

TEN = [
    ('1 memory operator', 'mathematics (delta_step, read_cells)', 'no parameters; conserved'),
    ('2 frozen byte-driven memory controller', 'parameter (frozen)', 'block norm, conv, q, k, v, gates, og, out'),
    ('3 learned stimulation controller', 'parameter (trainable)', 'tower.relational heads; indirect'),
    ('4 associative matrix state', 'mutable runtime state', 'State.cells[0], per drone'),
    ('5 convolution history', 'mutable runtime state', 'State.tails[0], per drone'),
    ('6 current orientation', 'mutable runtime state', 'session _h, per drone'),
    ('7 external byte position', 'mutable runtime state', 'State.position'),
    ('8 internal event progression', 'mutable runtime state', 'R13: pending latent and latent_position; R14 adds a '
     'memory revision'),
    ('9 geometry-protected coordinates', 'mutable runtime state with an immutable layout', 'columns 0..2 of every head'),
    ('10 session, context and address revisions', 'mutable runtime state', 'resident_context_revision, address epoch, '
     'weight generation, decision and orientation revisions'),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'ERSA_MEMORY_AUTHORITY.json'))
    args = parser.parse_args(argv)
    import torch
    from harness import environment, git_head

    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig

    torch.set_num_threads(1)
    tower = UnifiedTower(TowerConfig(seed=40001, relational=RelationalConfig(dense_hidden=64)))
    block = tower.core.backbone.blocks[0]
    ersa = block.ersa
    g = tower.core.backbone.g
    size = lambda t: t.numel() * t.element_size()  # noqa: E731
    parameters = {f'core.backbone.blocks.0.{n}': {'shape': list(p.shape), 'bytes': size(p), 'owner': 'frozen'}
                  for n, p in block.named_parameters()}
    parameters['core.backbone.embed.weight'] = {'shape': list(tower.core.backbone.embed.weight.shape),
                                                'bytes': size(tower.core.backbone.embed.weight), 'owner': 'frozen'}
    state = tower.new_state(1)
    h = torch.zeros(1, g.dim)
    runtime = {'associative_matrices': {'shape': list(state.cells[0].shape), 'bytes': size(state.cells[0]),
                                        'unprotected_columns_per_head': g.key - 3, 'protected_columns_per_head': 3},
               'convolution_tail': {'shape': list(state.tails[0].shape), 'bytes': size(state.tails[0])},
               'orientation': {'shape': list(h.shape), 'bytes': size(h)}}
    complete = sum(v['bytes'] for v in runtime.values())
    statistics = {}
    generator = torch.Generator().manual_seed(1)
    for name, alphabet in ALPHABETS.items():
        letters = torch.tensor(list(alphabet))
        x = letters[torch.randint(0, len(letters), (8, 64), generator=generator)]
        with torch.no_grad():
            z = tower.core.backbone.embed(x)
            _, _, v, retain, erase, write, opened, _ = ersa.signals(block.norm(z), ersa.new_tail(8))
        statistics[name] = {'retain_mean': round(float(retain.mean()), 4), 'write_mean': round(float(write.mean()), 4),
                            'erase_mean': round(float(erase.mean()), 4), 'value_norm_mean':
                            round(float(v.norm(dim=-1).mean()), 4)}
    report = {'schema': 'elpis-r14-ersa-memory-authority/1', 'environment': environment(), 'git': git_head(),
              'operator': {'update': "S' = retain*S - retain*erase*(S k) k^T + write * v k^T", 'read': 'o = S q',
                           'kernel': 'elpis_tower.components.ersa.kernel.delta_step / read_cells',
                           'tie_erase': ersa.tie_erase, 'key_norm': ersa.key_norm, 'read_norm': ersa.read_norm},
              'geometry': {'layers': 1, 'heads': g.heads, 'key_width': g.key, 'value_width': g.value,
                           'protected_key_columns_per_head': 3, 'dtype': 'float32'},
              'inventory': [{'item': a, 'class': b, 'detail': c} for a, b, c in TEN],
              'frozen_parameters': parameters, 'buffers': ['core.backbone.walsh', 'geometry.key'],
              'runtime_state_per_drone': runtime, 'complete_recurrent_and_orientation_bytes': complete,
              'mutation_paths': MUTATIONS,
              'frozen_controller_statistics': statistics,
              'consequence': 'the frozen controller retains about 0.85 of the state per byte and writes about half of '
                             'its own value along its own dense key on every byte, so content written by any other '
                             'authority into columns it addresses decays within tens of bytes'}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(complete, statistics['letters'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
