#!/usr/bin/env python3
"""R8: profiling harness, before/after of implemented optimizations, regression equality.

Latency and memory are recorded (CPU wall clock on this host), never gated.
Gates: every required measurement has samples; the batched retrieval path equals
the per-row reference (outputs, and gradients to float rounding); batched prefix
admission keeps the canonical accounting and state to float32 rounding; deferred
expert accounting reports the reference statistics; grouped expert dispatch
equals per-expert dispatch; the traced specialization serves the canonical logits
exactly; full context is admitted once however many bytes follow.
Stated development targets are reported as met or not met. Writes the profile to
``evidence/R8/profile.json``. CPU results qualify no accelerator.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import DEFAULT_EVIDENCE, Suite, run_main, sha256_file  # noqa: E402

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
ITERATIONS = 200
REQUIRED = {
    'admission': ('core/pages128', 'with_evidence/pages512', 'core/pages128/batched', 'with_evidence/pages512/batched'),
    'byte_actions': ('core_canonical/direct', 'core_specialized/direct', 'full_canonical/direct',
                     'experts_all_sites/direct', 'evidence/refined', 'evidence/recurrent', 'commitment_only',
                     'observe_resident_retrieval', 'observe_external_64_bytes'),
    'components': ('ersa_eager_byte', 'ersa_traced_byte', 'apra_latent', 'decode_eager', 'geometric_conditioning',
                   'expert_routing', 'expert_routing_instrumented', 'expert_routing_instrumented/before',
                   'expert_dispatch_128_rows/per_expert', 'expert_dispatch_128_rows/grouped',
                   'temporal_update_sync', 'temporal_submit_nonblocking'),
    'training': ('local/forward', 'local/forward_backward', 'evidence/step'),
    'retrieval_optimization': ('retrieve_sequence/before', 'retrieve_sequence/after',
                               'training_step_retrieval/before', 'training_step_retrieval/after'),
}


def batched_admission_equality(suite):
    import benchmark
    from elpis_unified import TowerConfig
    from elpis_unified.session import TowerSession
    from elpis_unified.temporal import TemporalChannel
    history = torch.randn(512, generator=torch.Generator().manual_seed(benchmark.SEED))
    resident = benchmark.corpus(128)
    stream = resident.reshape(-1).tolist()[64:]
    for label, config in (('core', TowerConfig()), ('full', TowerConfig.full())):
        runs = []
        for batched in (False, True):
            tower = benchmark.sealed(config)        # one tower each: carrier counters are model-owned
            channel = TemporalChannel(history)
            channel.observe(float(history[-1]) + 0.5)
            session = TowerSession(tower, temporal=channel, batched_admission=batched)
            session.admit_initial(resident, resident.reshape(-1)[:64])
            record = {'revisions': session.revisions(), 'counters': (session.admissions, session.observed,
                                                                    session._last_id, session.position,
                                                                    bytes(session.recent)),
                      'state': [t.clone() for t in (*session._s.cells, *session._s.tails, session._h)]}
            logits = []
            for byte in stream[:16]:
                ticket, out, _ = session.hypothesize('direct')
                logits.append(out.clone())
                session.commit(ticket, torch.tensor([[byte]]))
            record['logits'] = torch.cat(logits)
            runs.append(record)
            session.retire()
        a, b = runs
        suite.check(a['revisions'] == b['revisions'] and a['counters'] == b['counters'],
                    f'{label}: batched admission keeps the canonical revisions and per-byte accounting')
        suite.check(a['revisions']['temporal_conditionings'] == 1, f'{label}: the publication is consumed once')
        state = max(float((x - y).abs().max()) for x, y in zip(a['state'], b['state']))
        logit = float((a['logits'] - b['logits']).abs().max())
        suite.check(state <= 1e-5 and logit <= 1e-4 and torch.equal(a['logits'].argmax(-1), b['logits'].argmax(-1)),
                    f'{label}: batched admission state and 16 committed actions agree to float32 rounding',
                    state=state, logits=logit)


def expert_accounting_equality(suite):
    import benchmark
    from elpis_unified.experts import SiteUsage
    from elpis_tower.components.experts.packed import PackedBank
    g = torch.Generator().manual_seed(benchmark.SEED)
    torch.manual_seed(benchmark.SEED)
    bank = PackedBank(128, 64, 8, False)
    current, reference = SiteUsage(8), benchmark.ReferenceSiteUsage(8)
    with torch.no_grad():
        for i in range(24):
            rows = 1 + (i * 7) % 40
            x, target = torch.randn(rows, 128, generator=g), torch.randn(rows, 128, generator=g)
            if i % 3 == 0:
                target[0] = 0                               # a zero target (inactive column)
            residual = 0.1 * torch.randn(rows, 128, generator=g) * (target.abs().sum(-1, keepdim=True) > 0)
            capped = torch.rand(rows, 1, generator=g) < .5
            for usage in (current, reference):
                usage.record(bank.selection(x)[0], bank.router(x), target, residual, capped)
    got = current.summary()
    live = reference.live
    expected = {'calls': reference.calls, 'rows': reference.rows, 'selections': reference.selections.tolist(),
                'contribution_rms_ratio': reference.contribution / live, 'capped_fraction': reference.capped / live,
                'zero_target_fraction': (reference.rows - live) / reference.rows,
                'routing_entropy': reference.entropy / reference.rows / math.log(8)}
    exact = all(got[k] == expected[k] for k in ('calls', 'rows', 'selections', 'capped_fraction',
                                                 'zero_target_fraction'))
    close = all(abs(got[k] - expected[k]) <= 1e-6 * abs(expected[k])
                for k in ('contribution_rms_ratio', 'routing_entropy'))
    suite.check(exact and close, 'deferred expert accounting reports the reference statistics', got=got,
                expected=expected)


def dispatch_equality(suite):
    import benchmark
    from elpis_tower.components.experts.packed import PackedBank
    torch.manual_seed(benchmark.SEED)
    bank = PackedBank(128, 64, 8, False)
    x = torch.randn(128, 128)
    results = []
    for grouped in (False, True):
        bank.grouped_dispatch = grouped
        bank.zero_grad(set_to_none=True)
        out = bank(x)
        out.square().sum().backward()
        results.append([out.detach()] + [p.grad.clone() for p in bank.parameters()])
    error = max(float((a - b).abs().max() / a.abs().max()) for a, b in zip(*results))
    suite.check(error <= 1e-6, 'grouped expert dispatch equals per-expert dispatch', relative=error)


def specialization_equality(suite):
    import benchmark
    from elpis_unified import TowerConfig
    logits = {}
    for specialized in (False, True):
        tower = benchmark.sealed(TowerConfig())
        if specialized:
            tower.install_inference_plan()
        session, stream = benchmark.session_with_corpus(tower, specialized=specialized)
        out = []
        for _ in range(64):
            ticket, l, _ = session.hypothesize('direct')
            out.append(l.clone())
            session.commit(ticket, torch.tensor([[next(stream)]]))
        logits[specialized] = torch.cat(out)
        report = session.revisions()
        suite.check(report['full_context_admissions'] == 1,
                    f'full context admitted once over 64 bytes (specialized={specialized})')
        session.retire()
    suite.check(torch.equal(logits[False], logits[True]),
                'the traced specialization serves exactly the canonical logits over 64 committed bytes')


def retrieval_equivalence(suite, opt):
    f32, f64 = opt['float32'], opt['float64']
    suite.check(f32['max_abs_output_difference'] == 0.0 and f64['max_abs_output_difference'] <= 1e-12,
                'batched page encoding reproduces the per-row outputs', float32=f32, float64=f64)
    suite.check(f64['max_relative_gradient_difference'] <= 1e-12
                and f32['max_relative_gradient_difference'] <= 1e-5 and f32['gradients_compared'] > 10,
                'its gradients match to rounding (float64 1e-12, float32 1e-5 relative)',
                float32=f32['max_relative_gradient_difference'], float64=f64['max_relative_gradient_difference'])


def measurements(suite):
    import benchmark
    profile = benchmark.profile(ITERATIONS)
    out = Path(os.environ.get('ELPIS_EVIDENCE_DIR') or DEFAULT_EVIDENCE) / 'R8' / 'profile.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=1) + '\n')
    for section, names in REQUIRED.items():
        for name in names:
            entry = profile.get(section, {}).get(name, {})
            suite.check(entry.get('n', 0) > 0 and entry.get('p50_us', 0) > 0, f'measured {section}/{name}')
    opt = profile['retrieval_optimization']
    retrieval_equivalence(suite, opt)
    memory = profile['memory']
    suite.check(profile['peak_rss_bytes'] > 0 and memory['serving_process_rss']['after_serving']['current'] > 0
                and memory['optimizer_state_bytes'] > 0 and memory['resident_carrier_bytes/pages512'] > 0,
                'peak, serving, optimizer and resident memory recorded')
    suite.check(profile['dominant_costs']['top_torch_ops_self_us_per_byte'], 'dominant costs recorded')

    actions = profile['byte_actions']
    speedups = {
        'retrieve_sequence': opt['retrieve_sequence/before']['p50_us'] / opt['retrieve_sequence/after']['p50_us'],
        'training_step_retrieval': opt['training_step_retrieval/before']['p50_us']
        / opt['training_step_retrieval/after']['p50_us'],
        'direct_byte_traced_over_canonical': actions['core_canonical/direct']['p50_us']
        / actions['core_specialized/direct']['p50_us'],
        'initial_admission_batched': profile['admission']['with_evidence/pages512']['p50_us']
        / profile['admission']['with_evidence/pages512/batched']['p50_us'],
        'expert_instrumentation_deferred': profile['components']['expert_routing_instrumented/before']['p50_us']
        / profile['components']['expert_routing_instrumented']['p50_us'],
        'expert_dispatch_grouped': profile['components']['expert_dispatch_128_rows/per_expert']['p50_us']
        / profile['components']['expert_dispatch_128_rows/grouped']['p50_us'],
    }
    suite.metric('before_after_p50_speedup', {k: round(v, 2) for k, v in speedups.items()})
    publication = [profile['admission']['with_evidence/pages512'], actions['observe_external_64_bytes'],
                   actions['observe_resident_retrieval']]
    targets = {
        'sub_second_observe_publication': all(e['p99_us'] < 1e6 for e in publication),
        'sub_millisecond_complete_byte_p50': {k: actions[k]['p50_us'] < 1000 for k in actions if k.endswith('direct')},
        'sub_millisecond_complete_byte_p99': {k: actions[k]['p99_us'] < 1000 for k in actions if k.endswith('direct')},
    }
    suite.metric('development_targets_cpu', targets)
    suite.metric('profile_sha256', sha256_file(out))
    suite.note(f'Targets are development objectives measured on this CPU host, not hardware qualification: {targets}')


def equivalence(suite):
    specialization_equality(suite)
    batched_admission_equality(suite)
    expert_accounting_equality(suite)
    dispatch_equality(suite)


def retrieval(suite):
    """The retrieval equivalence assertions of the measurement group, without its timing (CI only)."""
    import benchmark
    retrieval_equivalence(suite, {name: benchmark.gradient_agreement(getattr(torch, name))
                                  for name in ('float32', 'float64')})


def main() -> int:
    import benchmark
    suite = Suite('q8_performance', 'R8', seed=benchmark.SEED)
    suite.run_groups([('measurements', measurements), ('equivalence', equivalence)], optional=[('retrieval', retrieval)])
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
