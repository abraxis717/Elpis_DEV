#!/usr/bin/env python3
"""R2: unified tower ownership.

Instantiation, duplicate-free ownership, deterministic component-seeded
initialization, strict serialization, pinned predecessor loading (exercised
with synthetic fixtures, not historical parity), behavior preservation against
the qualified OODA core / session, the conserved UCB backbone running over the
tower, device and dtype consistency, and reduced-scale CPU execution.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import ROOT, Suite, run_main  # noqa: E402

import torch  # noqa: E402

SEED = 40001


def pages_fixture(seed=3, n=16):
    return torch.randint(32, 127, (n, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def bytes_fixture(b, t, seed=5):
    return torch.randint(32, 127, (b, t), generator=torch.Generator().manual_seed(seed))


def plain_ooda(tower):
    """An independent, unmodified OODAModel carrying copies of the tower's qualified weights."""
    from elpis_ooda.runtime import Core
    from ooda_dev.harp import Observe
    from ooda_dev.model import OODAModel
    core, harp = Core(), Observe()
    core.load_state_dict(tower.core.state_dict(), strict=True)
    harp.load_state_dict({k: v for k, v in tower.harp.state_dict().items()}, strict=True)
    return OODAModel(core, harp)


def session_trace(model, pages, stream):
    """Drive the qualified session surface; returns every logit tensor it issued."""
    from ooda_dev.session import OODASession
    model.eval().requires_grad_(False)
    model.authority.capture()
    session = OODASession(model)
    session.admit_initial(pages, stream[:24])
    outputs = []
    session.observe(pages[3, :24], cursor=24)
    ticket, logits = session.prepare_refined()
    outputs.append(logits)
    session.commit(ticket, logits.argmax(-1, keepdim=True))
    for i in range(6):
        ticket, logits = session.prepare()
        outputs.append(logits)
        session.commit(ticket, stream[24 + i:25 + i].long().reshape(1, 1))
    ticket, logits = session.prepare()
    session.discard(ticket)
    session.admit(100, stream[40:56].long().reshape(1, -1))
    ticket, logits = session.prepare()
    outputs.append(logits)
    session.commit(ticket, logits.argmax(-1, keepdim=True))
    return outputs, session


def ownership(suite, tower, label):
    from elpis_unified.inventory import parameter_inventory
    report = parameter_inventory(tower)
    suite.check(not report['duplicate_parameter_names'], f'{label}: no parameter registered twice',
                duplicates=report['duplicate_parameter_names'])
    suite.check(not report['shared_storage'], f'{label}: no two parameters share storage')
    suite.check(sum(c['parameters'] for c in report['components'].values()) == report['total_parameters'],
                f'{label}: component totals cover every parameter exactly once')
    suite.check(report['persistent_buffer_bytes'] == 0 and set(tower.state_dict()) ==
                {n for n, _ in tower.named_parameters()},
                f'{label}: state_dict holds learned parameters only (operator tables are non-persistent)')
    return report


def main() -> int:
    suite = Suite('q2_ownership', 'R2', seed=SEED)
    torch.manual_seed(SEED)
    from elpis_unified.checkpoint import (cpu_state, load_harp_weights, load_ooda_core, load_tower,
                                          read_checkpoint, save_tower, state_digest)
    from elpis_unified.config import TowerConfig
    from elpis_unified.tower import UnifiedTower

    # -------------------------------------------------- instantiation / ownership
    default, full = UnifiedTower(), UnifiedTower(TowerConfig.full())
    from ooda_dev.model import OODAModel
    suite.check(all(isinstance(t, OODAModel) and isinstance(t, torch.nn.Module) for t in (default, full)),
                'unified tower instantiates as one nn.Module that is the OODAModel (default and full)')
    for label, tower in (('default', default), ('full', full)):
        report = ownership(suite, tower, label)
        suite.metric(f'{label}_parameters', report['total_parameters'])
        suite.metric(f'{label}_components', report['components'])
        out = suite.evidence_dir / 'R2' / f'parameter_inventory_{label}.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1) + '\n')

    from elpis_ooda.runtime import Core
    from ooda_dev.harp import Observe
    core_keys = {f'core.{k}' for k in Core().state_dict()}
    harp_keys = {f'harp.{k}' for k in Observe().state_dict()}
    suite.check({k for k in full.state_dict() if k.startswith('core.')} == core_keys,
                'core.* keys are exactly the qualified Core keys')
    suite.check({k for k in full.state_dict() if k.startswith('harp.')} == harp_keys,
                'harp.* keys are exactly the qualified Observe keys')

    # -------------------------------------------------- initialization
    digest = lambda m: state_digest(cpu_state(m))  # noqa: E731
    suite.check(digest(UnifiedTower(TowerConfig.full())) == digest(full), 'same seed, same weights')
    suite.check(digest(UnifiedTower(TowerConfig.full(seed=7))) != digest(full), 'different seed, different weights')
    shared = [k for k in default.state_dict() if k.split('.')[0] in ('core', 'harp', 'geometry')]
    suite.check(all(torch.equal(default.state_dict()[k], full.state_dict()[k]) for k in shared),
                'enabling optional components leaves core/harp/geometry initialization unchanged')
    torch.manual_seed(11)
    before = torch.rand(3)
    torch.manual_seed(11)
    UnifiedTower()
    suite.check(torch.equal(torch.rand(3), before), 'construction does not perturb the caller RNG')

    # -------------------------------------------------- serialization
    pages = pages_fixture()
    x = bytes_fixture(2, 96)
    full.eval()
    with torch.no_grad():
        reference = full(x, pages)[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'tower.pt'
        receipt = save_tower(full, path, metadata={'purpose': 'round-trip'})
        loaded, meta = load_tower(path)
        loaded.eval()
        suite.check(digest(loaded) == receipt['state_sha256'] == digest(full), 'strict round trip preserves the state')
        suite.check(loaded.config == full.config and meta == {'purpose': 'round-trip'}, 'configuration round trip')
        with torch.no_grad():
            suite.check(torch.equal(loaded(x, pages)[0], reference), 'reloaded tower reproduces outputs bit for bit')
        payload = torch.load(path, weights_only=True)
        payload['state_dict']['core.backbone.embed.weight'][0, 0] += 1
        torch.save(payload, path)
        suite.expect_raise(lambda: read_checkpoint(path), ValueError, 'tampered tensor rejected', match='digest')
        payload = torch.load(path, weights_only=True)
        payload['state_dict'].pop('core.backbone.final.weight')
        payload['state_sha256'] = state_digest(payload['state_dict'])
        torch.save(payload, path)
        suite.expect_raise(lambda: load_tower(path), RuntimeError, 'missing key rejected by strict loading',
                           match='Missing key')
        suite.expect_raise(lambda: UnifiedTower().load_weights(full.state_dict()), RuntimeError,
                           'full state rejected by a default tower (unexpected keys)', match='Unexpected key')

    # -------------------------------------------------- pinned predecessor loaders (synthetic fixtures)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'checkpoints').mkdir()
        torch.manual_seed(99)
        donor = Core()
        torch.save(donor.state_dict(), root / 'checkpoints' / 'r4a_unified.pt')
        from elpis_ooda.checkpoint import state_sha
        entry = {'file': 'checkpoints/r4a_unified.pt', 'profiles': ['one', 'fixed'], 'state_sha256': state_sha(donor),
                 'sha256': hashlib.sha256((root / 'checkpoints' / 'r4a_unified.pt').read_bytes()).hexdigest()}
        (root / 'CHECKPOINTS.json').write_text(json.dumps({'r4a_unified': entry}))
        target = UnifiedTower()
        load_ooda_core(target, root)
        suite.check(all(torch.equal(target.core.state_dict()[k], v) for k, v in donor.state_dict().items()),
                    'pin-verified OODA checkpoint loads strictly into tower.core (synthetic fixture)')
        with open(root / 'checkpoints' / 'r4a_unified.pt', 'ab') as f:
            f.write(b'x')
        suite.expect_raise(lambda: load_ooda_core(target, root), RuntimeError, 'altered checkpoint file rejected',
                           match='digest mismatch')
        torch.manual_seed(98)
        state = {**Observe().state_dict(), 'codebook': torch.zeros(4), 'router': torch.zeros(4)}
        torch.save(state, root / 'prefix.pt')
        sha = hashlib.sha256((root / 'prefix.pt').read_bytes()).hexdigest()
        excluded = load_harp_weights(target, root / 'prefix.pt', expected=sha)
        suite.check(excluded == ['codebook', 'router'] and
                    all(torch.equal(target.harp.state_dict()[k], state[k]) for k in Observe().state_dict()),
                    'prefix8-format HARP state loads with the historical exclusion set (synthetic fixture)')
        suite.expect_raise(lambda: load_harp_weights(target, root / 'prefix.pt'), RuntimeError,
                           'HARP state not matching the historical prefix8 pin is rejected', match='pin mismatch')

    # -------------------------------------------------- behavior preservation
    tower = UnifiedTower().eval()
    core = tower.core
    h = torch.randn(3, 128, generator=torch.Generator().manual_seed(1))
    code = torch.randn(3, 128, generator=torch.Generator().manual_seed(2)).tanh()
    with torch.no_grad():
        for profile in ('one', 'fixed'):
            for c in (None, code):
                suite.check(torch.equal(tower.decide(h, profile, c), core.decision(h, profile, c)),
                            f'decide == Core.decision bitwise (profile {profile}, code {c is not None})')
        hier = tower.hierarchy(pages)
        ours = tower.retrieve(h, hier)
        theirs = tower.harp(h, pages)
        suite.check(all(torch.equal(a, b) for a, b in zip(ours, theirs)),
                    'cached HARP hierarchy readout == Observe.forward bitwise')
    reference_model = plain_ooda(tower).eval()
    with torch.no_grad():
        got, got_scores, got_state = tower(x, pages)
        want, want_scores, want_state = reference_model(x, pages)
        stepped = tower(x, pages, chunk=1)[0]
    error = float((got - want).abs().max())
    suite.metric('forward_vs_OODAModel_max_abs_error', error)
    suite.check(error <= 1e-4 and torch.equal(got.argmax(-1), want.argmax(-1)),
                'chunked forward matches OODAModel.forward (per-position recurrence)', error=error)
    suite.check(float((stepped - want).abs().max()) <= 1e-4, 'per-byte forward matches OODAModel.forward')
    suite.check(len(got_scores) == len(want_scores) and
                max(float((a - b).abs().max()) for a, b in zip(got_scores, want_scores)) <= 1e-4,
                'hierarchy scores keep the OODAModel structure and values')
    suite.check(got_state.position == want_state.position and
                float((got_state.cells[0] - want_state.cells[0]).abs().max()) <= 1e-4,
                'recurrent state matches after the forward')

    pages16, stream = pages_fixture(21), bytes_fixture(1, 64, 22)[0].to(torch.uint8)
    a_model = UnifiedTower()
    b_model = plain_ooda(a_model)
    a, a_session = session_trace(a_model, pages16, stream)
    b, b_session = session_trace(b_model, pages16, stream)
    suite.check(len(a) == len(b) and all(torch.equal(p, q) for p, q in zip(a, b)),
                'qualified OODASession on the tower is bitwise identical to it on a plain OODAModel',
                issued=len(a))
    suite.check(a_session.position == b_session.position and a_session.commits == b_session.commits == 8,
                'identical committed position and commit count')

    # -------------------------------------------------- conserved UCB interface as a surface over the tower
    sys.path.insert(0, str(ROOT / 'UCB' / 'src'))
    from backbone.backbone import CognitiveBackbone
    subject = UnifiedTower().eval().requires_grad_(False)
    subject.authority.capture()
    ucb = CognitiveBackbone(subject)
    ucb.admit_initial(pages16, stream[:24])
    ucb.observe_resident(pages16[5, :24])
    ticket, logits = ucb.prepare_refined()
    ucb.commit(ticket, logits.argmax(-1, keepdim=True))
    ucb.advance(torch.linspace(-1, 1, 512), 0, 0)
    ucb.condition_from_temporal()
    out, status = ucb.step_without_forecast(torch.tensor(65))
    ticket, _ = ucb.prepare()
    ucb.discard(ticket)
    ucb.reset_active()
    suite.check(ucb.model is subject and out.shape == (1, 256) and not status['present'],
                'conserved UCB CognitiveBackbone runs as an execution surface over the unified tower')
    suite.check({id(p) for p in ucb.parameters()} == {id(p) for p in subject.parameters()},
                'the surface registers no parameter beyond the tower')
    ucb.retire()

    # -------------------------------------------------- device and dtype
    for label, tower in (('default', UnifiedTower()), ('full', UnifiedTower(TowerConfig.full()))):
        suite.check(tower.placements() == {('cpu', torch.float32)}, f'{label}: single device and dtype')
    tower = UnifiedTower(TowerConfig.full()).eval()
    original = digest(tower)
    with torch.no_grad():
        single = tower(x, pages)[0]
        tower.move(dtype=torch.float64)
        suite.check(tower.placements() == {('cpu', torch.float64)}, 'float64 move covers parameters and buffers')
        double = tower(x, pages)[0]
    drift = float((double - single.double()).abs().max())
    suite.metric('float32_vs_float64_max_abs', drift)
    suite.check(drift < 2e-3 and torch.equal(double.argmax(-1), single.argmax(-1)),
                'float64 execution agrees with float32', drift=drift)
    tower.move(dtype=torch.float32)
    suite.check(digest(tower) == original, 'float32 -> float64 -> float32 restores exact weights')
    if not torch.cuda.is_available():
        suite.block('cuda_device_placement', 'no CUDA device in this environment')

    # -------------------------------------------------- reduced-scale CPU execution
    tower = UnifiedTower(TowerConfig.full())
    logits, _, state = tower(x, pages)
    suite.check(logits.shape == (2, 96, 256) and bool(torch.isfinite(logits).all()) and state.position == 96,
                'full configuration executes a batch on CPU (lexical fusion, HARP retrieval)')
    archive = bytes_fixture(1, 320, 8)
    z, trace = tower.evidence_refine(logits.new_zeros(1, 128) + 0.1, archive, archive[:, 64:88].clone())
    suite.check(z.shape == (1, 128) and bool(torch.isfinite(z).all()) and len(trace['path']) == 4,
                'APRA evidence recurrence executes over an exact byte archive', path=trace['path'])
    suite.expect_raise(lambda: tower.evidence_refine(torch.zeros(1, 128), archive[:, :33], archive[:, :8]),
                       ValueError, 'misaligned archive rejected')
    bad = copy.deepcopy(TowerConfig().to_dict())
    bad['extra'] = 1
    suite.expect_raise(lambda: TowerConfig.from_dict(bad), ValueError, 'unknown configuration field rejected',
                       match='unknown')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
