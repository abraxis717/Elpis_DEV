#!/usr/bin/env python3
"""R12C: faculty routers and expert banks: neutrality, fallback, reference conservation and ownership.

Writes ``RELATIONAL_PARAMETER_OWNERSHIP.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()


def session_outputs(torch, session, ep, relational: bool, steps: int = 12):
    logits = []
    for t in range(steps):
        if relational:
            ticket, out, _ = session.prepare_relational()
        else:
            ticket, out = session.prepare()
        logits.append(out.clone())
        session.commit(ticket, ep.x[0, t + 1].reshape(1, 1))
    return torch.cat(logits), session._s.cells[0].clone()


def main() -> int:
    import torch
    torch.set_num_threads(1)
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig, accounting, fixtures, forward
    from elpis_unified.relational.session import RelationalSession
    from elpis_unified.session import TowerSession
    suite = Suite('q12_routers', 'R12', seed=40001)
    reference = UnifiedTower(TowerConfig()).eval().requires_grad_(False)
    ref_state = {k: v.clone() for k, v in reference.state_dict().items()}
    ep = fixtures.lookup(21, rows=1)

    def admit(cls, tower):
        s = cls(tower)
        s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        return s
    s = admit(TowerSession, reference)
    ref_logits, ref_cells = session_outputs(torch, s, ep, False)
    s.retire()

    ownership = {'schema': 'elpis-relational-parameter-ownership/1', 'tower_parameters_without_relational':
                 sum(p.numel() for p in reference.parameters()), 'substrates': {}}
    configs = {'dense': RelationalConfig(), 'dense_small': RelationalConfig(dense_hidden=64),
               'sparse': RelationalConfig(substrate='sparse'),
               'hybrid': RelationalConfig(substrate='hybrid', sparse=('decide',))}
    for name, config in configs.items():
        tower = UnifiedTower(TowerConfig(relational=config)).eval().requires_grad_(False)
        state = tower.state_dict()
        same = set(ref_state) == {k for k in state if not k.startswith('relational.')} \
            and all(torch.equal(state[k], v) for k, v in ref_state.items())
        suite.check(same, f'{name}: every non-relational parameter and buffer equals the R11 reference tower')
        again = TowerConfig.from_dict(tower.config.to_dict())
        suite.check(again == tower.config, f'{name}: configuration round-trips')
        exact = True
        for family in fixtures.FAMILIES:
            fx = fixtures.FAMILIES[family](5, rows=2)
            with torch.no_grad():
                h, _, _, _ = reference.features(fx.x, signal=fx.signal)
                direct = reference.act(reference.latent(h))
                trace = forward.run(tower, fx, decisions='hard')
                exact &= torch.equal(forward.plan_logits(tower, trace)[0], direct) \
                    and torch.equal(forward.selected_logits(tower, trace), direct)
        suite.check(exact, f'{name}: untrained, batched execution equals the direct reference bit for bit')
        s = admit(RelationalSession, tower)
        logits, cells = session_outputs(torch, s, ep, True)
        s.retire()
        suite.check(torch.equal(logits, ref_logits) and torch.equal(cells, ref_cells),
                    f'{name}: untrained, relational serving equals the reference direct action bit for bit',
                    max_error=float((logits - ref_logits).abs().max()))
        s = admit(TowerSession, tower)
        logits, cells = session_outputs(torch, s, ep, False)
        s.retire()
        suite.check(torch.equal(logits, ref_logits), f'{name}: the direct policy is the R11 reference unchanged')

        params = list(tower.relational.parameters())
        suite.check(len({id(p) for p in params}) == len(params)
                    and len({p.data_ptr() for p in params}) == len(params),
                    f'{name}: one instance of every substrate parameter')
        report = tower.relational.parameter_report()
        ownership['substrates'][name] = {
            'config': config.__dict__ | {'sparse': list(config.sparse), 'relationships': list(config.relationships)},
            'trainable_parameters': sum(p.numel() for p in params),
            'trainable_bytes': sum(p.numel() * p.element_size() for p in params),
            'by_faculty': report, 'active_per_route': accounting.active_parameters(tower),
            'macs_per_position': accounting.executed_macs(tower)}

    sparse = UnifiedTower(TowerConfig(relational=RelationalConfig(substrate='sparse'))).eval().requires_grad_(False)
    g = torch.Generator().manual_seed(2)
    for faculty, block in sparse.relational.expert_blocks().items():
        x = torch.randn(512, block.width, generator=g)
        ids, p, _ = block.route(x, 0)
        used = set(ids.unique().tolist())
        block.disabled_experts = (int(ids[0, 0]),)
        ids2, _, _ = block.route(x, 0)
        block.disabled_experts = ()
        suite.check(used == set(range(block.experts)) and int(ids[0, 0]) not in ids2.unique().tolist()
                    and torch.allclose(p.sum(-1), torch.ones(512)),
                    f'{faculty}: its own router reaches every expert, a disabled expert is never selected')
    router_params = {id(p) for b in sparse.relational.expert_blocks().values() for p in b.router.parameters()}
    head_params = {id(p) for f in sparse.relational.faculties.values()
                   for n, h in f.heads.items() if n.endswith(('route', 'continue', 'gate')) for p in h.parameters()}
    suite.check(router_params and head_params and not router_params & head_params,
                'expert routing and destination routing are separate parameters, separately identifiable')

    # deterministic fallback: no candidate page for the cue -> direct action
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig())).eval().requires_grad_(False)
    with torch.no_grad():
        tower.relational.faculties['orient'].heads['orient_route'].bias.fill_(5.0)
    tower.authority.capture()
    pages = ep.pages[0].clone()
    pages[:, :8] = torch.tensor(list(fixtures.OTHER_NAMESPACE), dtype=torch.uint8)
    s = RelationalSession(tower)
    s.admit_initial(pages, ep.x[0, :1].to(torch.uint8))
    ticket, logits, report = s.prepare_relational()
    s.discard(ticket)
    ticket, direct = s.prepare()
    s.discard(ticket)
    suite.check(report['hops'] == 0 and s.relational_counters['absent_cues'] == 1 and torch.equal(logits, direct),
                'absent evidence falls back to direct action, counted', counters=dict(s.relational_counters))
    s.retire()
    crowded = ep.pages[0].repeat(5, 1)[:65]                 # 65 pages under the configured cue
    s = RelationalSession(tower)
    s.admit_initial(crowded, ep.x[0, :1].to(torch.uint8))
    ticket, logits, report = s.prepare_relational()
    s.discard(ticket)
    ticket, direct = s.prepare()
    s.discard(ticket)
    suite.check(report['hops'] == 0 and s.relational_counters['absent_cues'] == 1 and torch.equal(logits, direct),
                'more than 64 pages under one cue: retrieval is refused and the action falls back to direct '
                '(the cue is configured, not learned)', counters=dict(s.relational_counters))
    s.retire()
    disabled = UnifiedTower(TowerConfig(relational=RelationalConfig(
        relationships=tuple(r for r in RelationalConfig().relationships if r != 'orient.route')))) \
        .eval().requires_grad_(False)
    with torch.no_grad():
        disabled.relational.faculties['orient'].heads['orient_route'].bias.fill_(5.0)
    disabled.authority.capture()
    s = admit(RelationalSession, disabled)
    ticket, _, report = s.prepare_relational()
    s.discard(ticket)
    suite.check(report['hops'] == 0 and s.model.resident.reads == 0,
                'a relationship outside the configuration never executes, whatever its router says')
    s.retire()

    out = suite.evidence_dir / 'R12'
    out.mkdir(parents=True, exist_ok=True)
    ownership['per_drone'] = {'duplicated_parameter_bytes': 0,
                              'private_state': 'recurrent state, register, pending ticket, context (see q12_swarm)'}
    (out / 'RELATIONAL_PARAMETER_OWNERSHIP.json').write_text(json.dumps(ownership, indent=1) + '\n')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
