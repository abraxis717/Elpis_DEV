#!/usr/bin/env python3
"""R5: Sophontic geometry and temporal coupling.

Successor operators and policy against the conserved UCB implementations
(bit-for-bit and by running the conserved suites unmodified), bounded protected
conditioning, typed state, publication/expiry/neutral semantics, a
non-blocking proof with a stalled forecaster, and controlled intervention
assays (disabled / neutral / frozen / active / perturbed). Synthetic inputs:
mechanism qualification only; no forecasting or cognitive utility claim.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 40001
ORACLE = ROOT / 'build' / 'native_oracle' / 'elpis_root'
CONSERVED = ('SOPHONTIC_OPS_QUAL', 'SOPHONTIC_RETENTION_QUAL', 'TYPED_STATE_QUAL',
             'TEMP_DIFF_QUAL', 'TEMP_EXT_DIFF_QUAL')
NEEDS_ORACLE = ('TEMP_DIFF_QUAL', 'TEMP_EXT_DIFF_QUAL')
# Recorded by the predecessor (UCB/CONTINUATION_PLAN.md §4, QUALIFICATION_MATRIX.json); preserved, not re-run.
CHRONOS_UTILITY_RECORDED = {'periodic': 0.606, 'modulated': 1.144, 'ar': -0.119, 'regime_shift': -0.097}


def predecessor(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'UCB' / 'src' / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module          # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


def series(n):
    t = torch.arange(n, dtype=torch.float64)
    return (torch.sin(t / 7) + 0.3 * torch.sin(t / 2.3) + 0.05 * t / 536).to(torch.float32)


def text(seed, n):
    return torch.randint(32, 127, (n,), generator=torch.Generator().manual_seed(seed))


def frozen_tower(seed=SEED):
    from elpis_unified import TowerConfig, UnifiedTower
    tower = UnifiedTower(TowerConfig(seed=seed)).eval().requires_grad_(False)
    tower.authority.capture()
    return tower


# ---------------------------------------------------------------- operators
def operators(suite):
    from elpis_unified import geometry as new
    old = predecessor('ucb_sophontic', 'geometry/sophontic_ops.py')
    g = torch.Generator().manual_seed(1)
    x = torch.randn(5, 768, generator=g)
    suite.check(torch.equal(new.normalize_direction(x), old.normalize_direction(x)), 'normalize_direction is bit-exact')
    queries = ['alpha', 'beta', 'ELPIS-BACKBONE-v1', 'ELPIS-TOWER-GEOMETRY-v1', '']
    suite.check(all(torch.equal(new.address_key(q, 'cpu'), old.address_key(q, 'cpu')) for q in queries),
                'address_key is bit-exact for every query')
    pair = ['beta', 'alpha']
    keys_new = new.orthogonal_keys([new.address_key(q) for q in pair], pair)
    keys_old = old.orthogonal_keys([old.address_key(q, 'cpu') for q in pair], pair)
    suite.check(all(torch.equal(a, b) for a, b in zip(keys_new, keys_old)), 'orthogonal_keys is bit-exact')
    derived = new.derived_address(list(keys_new), pair)
    suite.check(torch.equal(derived, old.derived_address(list(keys_old), pair, 'cpu')), 'derived_address is bit-exact')
    c, proposed = torch.randn(3, 4, 32, 32, generator=g), torch.randn(3, 4, 32, 32, generator=g)
    for axis in (2, 3):
        suite.check(torch.equal(new.project(c, derived, axis), old.project(c, derived, axis)) and
                    torch.equal(new.protected_replace(c, proposed, derived, axis),
                                old.protected_replace(c, proposed, derived, axis)),
                    f'project and protected_replace are bit-exact on axis {axis}')
    masks = torch.tensor([[a, b] for a in (1, 2, 3) for b in (1, 2, 3)])
    suite.check(all(torch.equal(new.possible_mask(tree, masks), old.possible_mask(tree, masks))
                    for tree in old.TREES.values()), 'possible_mask is exact for every tree and mask pair')
    suite.check(new.TREES == old.TREES, 'the truth-functional tree table is identical')


def conserved(suite):
    if not ORACLE.is_dir():
        sys.path.insert(0, str(ROOT / 'tools'))
        try:
            from build_native_oracle import build
            build(ROOT / 'build' / 'native_oracle')
        except Exception as exc:
            suite.note(f'native TEMP oracle build failed: {type(exc).__name__}: {exc}')
    counts = {}
    for name in CONSERVED:
        if name in NEEDS_ORACLE and not ORACLE.is_dir():
            suite.block(f'conserved:{name}', 'native TEMP oracle unavailable (tools/build_native_oracle.py)')
            continue
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        if name in NEEDS_ORACLE:
            env['ELPIS_ROOT'] = str(ORACLE)
        proc = subprocess.run([sys.executable, '-B', str(ROOT / 'qualification' / 'successor_boot.py'),
                               str(ROOT / 'UCB' / 'tests' / f'{name}.py')], capture_output=True, text=True,
                              env=env, cwd=str(ROOT / 'UCB'), timeout=900)
        output = proc.stdout + proc.stderr
        found = re.findall(r'\((\d+) checks', output) or re.findall(r'state_checks=(\d+)', output)
        counts[name] = int(found[-1]) if found else None
        suite.check(proc.returncode == 0 and 'replaced=[] predecessor_loaded=[]' in output,
                    f'conserved {name} passes unmodified against the successor',
                    returncode=proc.returncode, tail=output[-400:])
    suite.metric('conserved_suite_checks', counts)


# ---------------------------------------------------------------- conditioning
def conditioning(suite):
    from elpis_unified.geometry import GeometricConditioner
    tower = frozen_tower()
    geometry = tower.geometry
    state = tower.new_state(2)
    tower.encode_bytes(text(3, 128).reshape(2, 64), state)
    S0 = state.cells[0].clone()
    key = geometry.key
    suite.check(bool((key[:, :3] == 0).all()) and bool(((key.norm(dim=-1) - 1).abs() < 1e-6).all()),
                'conditioning key is unit per head with zero reserved columns')
    zero = torch.zeros(2)
    suite.check(torch.equal(geometry(S0, zero), S0), 'signal 0 is an exact identity (zero code)')
    trained = GeometricConditioner(tower.config.geometry)
    trained.code.data.normal_(generator=torch.Generator().manual_seed(5))
    suite.check(torch.equal(trained(S0, zero), S0), 'signal 0 is an exact identity (nonzero code)')

    off = lambda d: d - (d @ key[None, :, :, None]) * key[None, :, None, :]      # noqa: E731
    g = torch.Generator().manual_seed(11)
    S, step_off, peak, reserved_exact = S0, 0.0, 0.0, True
    with torch.no_grad():
        start = float(trained.addressed(S0).norm(dim=-1).max())
        for i in range(2000):
            signal = torch.rand(2, generator=g) * 2 - 1 if i % 2 else torch.ones(2)
            T = trained(S, signal)
            step_off = max(step_off, float(off(T - S).abs().max()))
            reserved_exact &= torch.equal(T[..., :3], S[..., :3])
            S = T
            peak = max(peak, float(trained.addressed(S).norm(dim=-1).max()))
        drift = float(off(S - S0).abs().max())
    suite.check(reserved_exact and torch.equal(S[..., :3], S0[..., :3]), 'reserved columns are bit-exact over 2000 steps')
    suite.check(step_off <= 2e-6, 'each transition changes only the addressed subspace (rank one along the key)',
                max_off_component=step_off)
    suite.check(drift <= 1e-4, 'long-horizon off-subspace drift stays within 1e-4', drift=drift)
    bound = tower.config.geometry.bound
    suite.check(peak <= max(start, bound) + 1e-4, 'repeated conditioning cannot accumulate past the bound',
                peak=peak, start=start, bound=bound)
    suite.metric('geometry', {'per_step_off_subspace_max': step_off, 'drift_2000_steps': drift,
                              'addressed_norm_start': start, 'addressed_norm_peak': peak, 'bound': bound})

    for label, initial in (('zero state', tower.new_state(2).cells[0]), ('nonzero state', S0)):
        conditioner = GeometricConditioner(tower.config.geometry)
        leaf = initial.clone().requires_grad_(True)
        (conditioner(leaf, torch.tensor([0.5, -0.5])) * torch.randn(leaf.shape, generator=g)).sum().backward()
        grads = (conditioner.code.grad, leaf.grad)
        suite.check(all(x is not None and bool(torch.isfinite(x).all()) and float(x.abs().sum()) > 0 for x in grads),
                    f'finite nonzero gradient to code and state ({label})')

    for bad, label in ((torch.tensor([1.5, 0.0]), 'out of range'), (torch.tensor([float('nan'), 0.0]), 'non-finite'),
                       (torch.zeros(3), 'wrong batch size')):
        suite.expect_raise(lambda bad=bad: geometry(S0, bad), ValueError, f'signal {label} is rejected')

    # Protected storage across complete recurrence: encode and condition interleaved.
    carrier = torch.randn(1, 128, generator=g)
    state = tower.new_state(1)
    tower.encode_bytes(text(4, 64).reshape(1, 64), state)
    tower.core.backbone.put(state, 0, carrier)
    kept = state.cells[0][..., :3].clone()
    held = True
    for cycle in range(32):
        tower.condition(state, torch.rand(1, generator=g) * 2 - 1)
        tower.encode_bytes(text(100 + cycle, 16).reshape(1, 16), state)
        held &= torch.equal(state.cells[0][..., :3], kept)
    suite.check(held and torch.equal(tower.core.backbone.get(state, 0), carrier),
                'protected carrier and reserved columns survive 32 condition+encode cycles bit-exactly')


# ---------------------------------------------------------------- typed state and policy
def typed_and_temporal(suite):
    from elpis_unified import state as new_state_module
    from elpis_unified.temporal import TempPolicy, TemporalError
    old_policy = predecessor('ucb_temp_policy', 'temporal/temp_policy.py').TempPolicy
    old_state = predecessor('ucb_typed_state', 'backbone/typed_state.py')
    y = series(512 + 220)
    g = torch.Generator().manual_seed(2)
    a, b = old_policy(), TempPolicy()
    sa, sb = old_state.CognitiveState(), new_state_module.CognitiveState()
    exact, revision = True, 0
    for t in range(220):
        revision += t in (77, 150)
        window = y[t:t + 512]
        admitted = bool(torch.rand((), generator=g) > 0.1)
        ra = old_state.temporal_cycle(sa, a, window, t, revision, admitted=admitted)
        rb = new_state_module.temporal_cycle(sb, b, window, t, revision, admitted=admitted)
        exact &= ra == rb and dataclasses.asdict(sa.temporal) == dataclasses.asdict(sb.temporal)
        ma, la, ca, qa = a.view()
        mb, lb, cb, qb = b.view()
        exact &= ma == mb and torch.equal(la, lb) and ca == cb and ((qa is None) == (qb is None)) \
            and (qa is None or torch.equal(qa, qb))
    suite.check(exact, '220-tick typed cycle with rejections and revisions is bit-exact to the predecessor')

    a, b = old_policy(), TempPolicy()
    exact, forecasts = True, 0
    for t in range(64):
        window = y[t:t + 512]
        na, nb = a.start(window, t, 0), b.start(window, t, 0)
        exact &= na == nb
        if nb:
            mid = torch.linspace(-0.5, 0.5, 16, dtype=torch.float64) + 0.01 * t
            q = torch.stack((mid - 0.1, mid, mid + 0.1), 1)
            a.complete(q)
            b.complete(q)
            forecasts += 1
        exact &= a.predict() == b.predict()
        admitted = t % 11 != 3
        a.finalize(admitted)
        b.finalize(admitted)
        exact &= a.view()[0] == b.view()[0] and torch.equal(a.view()[1], b.view()[1])
    suite.check(exact and forecasts == 8, '64-tick start/complete/predict/finalize with forecasts is bit-exact')

    bad = torch.full((512,), float('nan'))
    suite.expect_raise(lambda: TempPolicy().start(bad, 0), TemporalError, 'non-finite history is rejected')
    suite.expect_raise(lambda: TempPolicy().start(y[:512], 3), TemporalError, 'non-consecutive tick is rejected')
    probe = ("import sys, torch; sys.path.insert(0, sys.argv[1]); "
             "from elpis_unified.temporal import TempPolicy, TemporalError\n"
             "try:\n    TempPolicy().start(torch.full((512,), float('nan')), 0)\n"
             "except TemporalError:\n    print('REJECTED')\n")
    proc = subprocess.run([sys.executable, '-O', '-B', '-c', probe, str(ROOT / 'src')], capture_output=True,
                          text=True, env=dict(os.environ, PYTHONPATH=''), timeout=300)
    suite.check(proc.stdout.strip() == 'REJECTED', 'rejection survives python -O', stderr=proc.stderr[-300:])
    suite.note('The predecessor TempPolicy validates with assert statements (stripped under -O); the successor '
               'raises TemporalError with identical arithmetic.')


# ---------------------------------------------------------------- publication semantics
def publications(suite):
    from elpis_unified.session import TowerSession
    from elpis_unified.temporal import TemporalChannel, TemporalLane
    y = series(1200)
    cold = TemporalChannel()
    for v in y[:511]:
        cold.observe(float(v))
    suite.check(cold.latest() is None and cold.warmup == 511 and cold.sequence == 0,
                'no publication before 512 samples (warmup is neutral)')
    suite.check(cold.observe(float(y[511])) is not None, 'the 512th sample publishes')

    tower = frozen_tower()
    pages = text(SEED, 16 * 32).to(torch.uint8).reshape(16, 32)
    stream = text(7, 16).tolist()

    def run(channel):
        session = TowerSession(tower, temporal=channel)
        session.admit_initial(pages, pages[0, :24])
        for byte in stream:
            session.step('direct', byte=byte)
        return session

    def finished(channel):
        session = run(channel)
        cells, conditionings = session._s.cells[0].clone(), session.conditionings
        session.retire()
        return cells, conditionings
    plain, silent = finished(None), finished(TemporalChannel(y[:512]))
    suite.check(torch.equal(plain[0], silent[0]) and silent[1] == 0,
                'a channel without publications is bit-exactly neutral')

    channel = TemporalChannel(y[:512])
    session = run(channel)
    channel.observe(float(y[512]))
    for _ in range(10):
        session.step('direct')
    suite.check(session.conditionings == 1 and channel.sequence == 1,
                'one publication is consumed exactly once across many bytes')
    for v in y[513:518]:
        channel.observe(float(v))
    session.step('direct')
    suite.check(session.conditionings == 2 and session._consumed_publication == channel.sequence == 6,
                'many publications between bytes: only the latest is consumed')
    tick = channel.tick
    session.generate(20, 'direct')
    suite.check(channel.tick == tick and channel.received == 6, 'generated bytes never advance the temporal clock')
    channel.observe(float(y[518]))
    channel.revise()
    session.step('direct')
    suite.check(channel.latest() is None and session.conditionings == 2, 'a source revision invalidates publications')
    channel.observe(float(y[519]))
    suite.check(channel.latest() is not None and channel.latest().revision == 1, 'the next sample publishes again')

    short = TemporalChannel(y[:512], ttl=2)
    short.observe(float(y[512]))
    short.admit()
    short.admit()
    alive = short.latest() is not None
    short.admit()
    suite.check(alive and short.latest() is None, 'a publication expires once ttl newer samples have arrived')
    timed = TemporalChannel(y[:512], wall_ttl=0.05)
    timed.observe(float(y[512]))
    fresh = timed.latest() is not None
    time.sleep(0.1)
    suite.check(fresh and timed.latest() is None, 'a wall-clock deadline expires a publication')
    rejecting = TemporalChannel(y[:512])
    first = rejecting.observe(float(y[512]))
    suite.check(rejecting.observe(float(y[513]), admitted=False) is None and rejecting.latest() is first
                and rejecting.rejected == 1, 'a rejected observation publishes nothing')

    failing = TemporalChannel(y[:512])
    failing.observe(float(y[512]))

    def explode():
        raise RuntimeError('injected policy fault')
    failing.policy.predict = explode
    suite.check(failing.observe(float(y[513])) is None and failing.policy_failures == 1,
                'a policy fault yields no publication and is counted')
    suite.check(failing.observe(float(y[514])) is not None and failing.policy.tick == 0,
                'the volatile policy restarts after a fault')

    def broken(window):
        raise RuntimeError('injected forecaster fault')
    channel = TemporalChannel(y[:512], forecaster=broken)
    publication = channel.observe(float(y[512]))
    suite.check(publication is not None and publication.forecast_age == -1 and channel.forecast_failures == 1,
                'a failing forecaster only removes the forecast')


# ---------------------------------------------------------------- non-blocking
def nonblocking(suite):
    from elpis_unified.session import TowerSession
    from elpis_unified.temporal import TemporalChannel, TemporalLane
    y = series(1200)
    gate, entered, calls = threading.Event(), threading.Event(), [0]

    def stalled(window):
        calls[0] += 1
        if calls[0] == 1:
            return None
        entered.set()
        gate.wait(120)
        return None
    channel = TemporalChannel(y[:512], forecaster=stalled)
    channel.observe(float(y[512]))                    # tick 0: first refresh returns at once
    lane = TemporalLane(channel)
    for v in y[513:521]:                              # ticks 1..8; tick 8 refreshes and stalls
        lane.submit(float(v))
    stuck = entered.wait(60)
    pages = text(SEED, 16 * 32).to(torch.uint8).reshape(16, 32)
    session = TowerSession(frozen_tower(), temporal=channel)
    session.admit_initial(pages, pages[0, :24])
    control = TowerSession(frozen_tower())
    control.admit_initial(pages, pages[0, :24])
    start = time.perf_counter()
    session.generate(32, 'direct')
    stalled_seconds = time.perf_counter() - start
    start = time.perf_counter()
    control.generate(32, 'direct')
    control_seconds = time.perf_counter() - start
    start = time.perf_counter()
    accepted = all(lane.submit(float(v)) for v in y[521:529])
    submit_seconds = time.perf_counter() - start
    still_stalled = not gate.is_set() and calls[0] == 2 and channel.sequence == 8
    suite.check(stuck and still_stalled and session.position == control.position,
                'all bytes completed while the forecaster was stalled')
    suite.check(session.conditionings == 1 and channel.latest() is None,
                'the last valid publication was consumed once; the backlog then expired it')
    suite.check(accepted and submit_seconds < 1.0, 'submitting samples never waits for the stalled lane',
                seconds=submit_seconds)
    gate.set()
    lane.drain()
    suite.check(channel.tick == 16 and channel.latest() is not None and channel.latest().tick == 16,
                'the lane catches up after release and publishes the latest sample')
    lane.close()
    suite.metric('nonblocking', {'stalled_32_bytes_s': round(stalled_seconds, 4),
                                 'control_32_bytes_s': round(control_seconds, 4),
                                 'submit_8_samples_s': round(submit_seconds, 6)})

    held = threading.Event()

    def holding(window):
        held.wait(120)
        return None
    channel = TemporalChannel(y[:512], forecaster=holding)
    lane = TemporalLane(channel, capacity=1)
    accepted = [lane.submit(float(v)) for v in y[512:520]]
    revision = channel.revision
    held.set()
    lane.drain()
    lane.close()
    suite.check(lane.dropped >= 1 and not all(accepted) and revision == lane.dropped,
                'a full queue drops the sample and revises the source (gap)')


# ---------------------------------------------------------------- causal interventions
def interventions(suite):
    from elpis_unified.checkpoint import cpu_state, state_digest
    from elpis_unified.session import TowerSession
    from elpis_unified.temporal import TemporalChannel

    class Arm(TemporalChannel):
        def __init__(self, *args, transform, **kwargs):
            super().__init__(*args, **kwargs)
            self.transform, self.first = transform, None

        def latest(self):
            publication = super().latest()
            if publication is None:
                return None
            if self.first is None:
                self.first = publication.signal
            return dataclasses.replace(publication, signal=self.transform(self, publication))

    transforms = {'disabled': None, 'neutral': lambda c, p: 0.0, 'frozen': lambda c, p: c.first,
                  'active': lambda c, p: p.signal, 'perturbed': lambda c, p: -p.signal,
                  'active_code': lambda c, p: p.signal}
    y = series(1200)
    results = {}
    for seed in (SEED, 7, 11):
        tower = frozen_tower(seed)
        before = state_digest(cpu_state(tower))
        pages = text(seed, 16 * 32).to(torch.uint8).reshape(16, 32)
        stream = text(seed + 1, 48).tolist()
        arms = {}
        for name, transform in transforms.items():
            use = tower
            if name == 'active_code':
                use = frozen_tower(seed)
                code = torch.randn(4, 32, generator=torch.Generator().manual_seed(seed))
                use.geometry.code.data.copy_(code / code.norm(dim=-1, keepdim=True))
                use.authority.capture()
            channel = None if transform is None else Arm(y[:512], transform=transform)
            session = TowerSession(use, temporal=channel)
            session.admit_initial(pages, pages[0, :24])
            logits, sample = [], 512
            for i, byte in enumerate(stream):
                if channel is not None and i % 4 == 0:
                    channel.observe(float(y[sample]))
                    sample += 1
                ticket, out, _ = session.hypothesize('direct')
                logits.append(out[0])
                session.commit(ticket, torch.tensor([[byte]]))
            arms[name] = (torch.stack(logits), session._s.cells[0].clone(), session.conditionings,
                          session._s.cells[0][..., :3].clone(), use.geometry.key)
            session.retire()
        suite.check(state_digest(cpu_state(tower)) == before, f'seed {seed}: temporal runs mutate no parameter or buffer')
        reference = arms['disabled']
        effect = {}
        for name, (logits, cells, conditionings, reserved, key) in arms.items():
            delta = cells - reference[1]
            effect[name] = {
                'publications_consumed': conditionings,
                'max_abs_logit_delta': float((logits - reference[0]).abs().max()),
                'argmax_changes': int((logits.argmax(-1) != reference[0].argmax(-1)).sum()),
                'addressed_state_delta': float((delta @ key[None, :, :, None]).norm()),
            }
        results[str(seed)] = effect
        suite.check(torch.equal(arms['neutral'][0], reference[0]) and torch.equal(arms['neutral'][1], reference[1])
                    and arms['neutral'][2] == 12,
                    f'seed {seed}: neutral conditioning (12 admissible transitions) has exactly zero effect')
        suite.check(effect['active']['max_abs_logit_delta'] > 0 and effect['active']['addressed_state_delta'] > 0,
                    f'seed {seed}: active conditioning changes state and logits (causal contribution)')
        suite.check(not torch.equal(arms['frozen'][0], arms['active'][0]) and
                    not torch.equal(arms['perturbed'][0], arms['active'][0]) and
                    not torch.equal(arms['active_code'][0], arms['active'][0]),
                    f'seed {seed}: frozen, perturbed and coded conditioning each differ from active')
        suite.check(all(torch.equal(a[3], reference[3]) for a in arms.values()),
                    f'seed {seed}: reserved columns identical across every arm')
    suite.metric('interventions', results)
    suite.note('Untrained weights: intervention effects show causal coupling of the path, not usefulness. '
               'Trained contribution is assessed in R7.')


# ---------------------------------------------------------------- forecast slot
def forecast_slot(suite):
    from elpis_unified import assets
    from elpis_unified.temporal import TemporalChannel, chronos_assets
    try:
        chronos_assets()
        suite.note('Chronos assets resolve; live serving still needs the unpublished native model source.')
    except assets.MissingAsset as exc:
        suite.block('chronos_live_serving', f'{type(exc).__name__}: {exc}')
    y = series(512 + 420).tolist()
    current = [0]

    def oracle(window):
        t = current[0]
        mid = torch.tensor(y[t + 1:t + 17], dtype=torch.float64)
        return torch.stack((mid - 0.01, mid, mid + 0.01), 1)

    def biased(window):
        mid = torch.full((16,), 3.0, dtype=torch.float64)
        return torch.stack((mid - 0.01, mid, mid + 0.01), 1)
    error = {}
    for name, forecaster in (('none', None), ('oracle', oracle), ('biased', biased)):
        channel = TemporalChannel(torch.tensor(y[:512]), forecaster=forecaster)
        errors = []
        for i in range(512, 512 + 400):
            current[0] = i
            publication = channel.observe(y[i])
            if i >= 512 + 16:       # after every loss channel has matured
                errors.append(abs(publication.value - y[i + 6]))
        error[name] = sum(errors) / len(errors)
    suite.check(error['oracle'] < error['none'], 'a useful synthetic forecast lowers the published error', **error)
    suite.check(error['biased'] < 1.1 * error['none'],
                'the loss-weighted policy suppresses a harmful synthetic forecast (< 10% penalty)', **error)
    suite.metric('forecast_slot', {'mean_abs_error_6_ahead': error,
                                   'chronos_utility_recorded': CHRONOS_UTILITY_RECORDED})
    suite.note('Forecast-slot errors use synthetic forecasters: a mechanism check, not Chronos utility. Recorded '
               'Chronos utility (periodic/modulated positive, AR/regime-shift negative) is preserved unchanged.')


def main() -> int:
    suite = Suite('q5_geometry_temporal', 'R5', seed=SEED)
    torch.manual_seed(SEED)
    operators(suite)
    conserved(suite)
    conditioning(suite)
    typed_and_temporal(suite)
    publications(suite)
    nonblocking(suite)
    interventions(suite)
    forecast_slot(suite)
    typed_snapshot(suite)
    return suite.finish()


def typed_snapshot(suite):
    from elpis_unified import state as typed
    from elpis_unified.session import TowerSession
    from elpis_unified.temporal import TemporalChannel
    y = series(600)
    tower = frozen_tower()
    pages = text(SEED, 16 * 32).to(torch.uint8).reshape(16, 32)
    channel = TemporalChannel(y[:512])
    session = TowerSession(tower, temporal=channel)
    session.admit_initial(pages, pages[0, :24])
    for i in range(3):
        channel.observe(float(y[512 + i]))
        session.step('direct')
    # Typed carrier re-entry: exact protected storage written under active conditioning.
    carrier = torch.randn(1, 128, generator=torch.Generator().manual_seed(9))
    channel.observe(float(y[515]))
    session.admit(1000, text(5, 8).reshape(1, 8), code=carrier)
    suite.check(session.conditionings == 4 and torch.equal(tower.core.backbone.get(session._s, 0), carrier),
                'a typed carrier re-enters protected storage bit-exactly under conditioning')
    session.step('direct')
    suite.check(torch.equal(tower.core.backbone.get(session._s, 0), carrier),
                'the carrier survives a conditioned commitment bit-exactly')
    view = typed.snapshot(session)
    suite.check(view.admissible() and view.temporal.tick == 3 and view.geometric.epoch == 4
                and view.geometric.protected_retained and view.geometric.orthogonal
                and view.hidden_ref is session.hidden, 'typed snapshot reflects the live session')
    view.hidden_ref = torch.full((1, 128), float('inf'))
    suite.expect_raise(view.validate, typed.StateAdmissibilityError, 'a non-finite hidden reference is rejected')


if __name__ == '__main__':
    sys.exit(run_main(main))
