"""Elpis OODA consolidated development candidate (Hermes overnight).

One jointly trainable PyTorch model: HARP (OBSERVE) + ERSA (recurrence) +
APRA (DECIDE) + tied Decode (ACT), with a real Session owner, a dependency
scheduler, an explicit authority/generation contract and bounded resident
context. Upstream authorities (elpis_ooda, elpis_tower) remain read-only.
"""
from .apra import GAIN, CAP, neutral_state, context_query, refine_state, refine_logits
from .authority import Authority, AuthorityError
from .carrier import (ResidentCarrier, CarrierError, CAPACITY, PAGE, KEY_BYTES,
                      CANDIDATE_CAP, PENDING_SEAL_LIMIT)
from .checkpoint import (load_harp, open_model, freeze_auxiliary, verify_upstream,
                         PREFIX8_SHA256, R4A_STATE_SHA256, R4A_FILE_SHA256)
from .decode import DecodeResult, direct, fixed, adaptive, DEFAULT_TAU
from .diagnostics import GateLedger, GateFailure, emit, stats, peak_rss_kib, memavailable_mib
from .harp import Observe, Attention, MIGRATION_EXCLUDED
from .inference_plan import InferencePlan, PlanError
from .model import OODAModel
from .scheduler import Job, Scheduler, SchedulerError, SchedulerBlocked
from .session import OODASession, ActionTicket, Evidence
from .specialized import single, reduce4, signals, build_block_graph, scan_checks, conv_checks

__all__ = [
    'GAIN', 'CAP', 'neutral_state', 'context_query', 'refine_state', 'refine_logits',
    'Authority', 'AuthorityError',
    'ResidentCarrier', 'CarrierError', 'CAPACITY', 'PAGE', 'KEY_BYTES', 'CANDIDATE_CAP',
    'PENDING_SEAL_LIMIT',
    'load_harp', 'open_model', 'freeze_auxiliary', 'verify_upstream',
    'PREFIX8_SHA256', 'R4A_STATE_SHA256', 'R4A_FILE_SHA256',
    'DecodeResult', 'direct', 'fixed', 'adaptive', 'DEFAULT_TAU',
    'GateLedger', 'GateFailure', 'emit', 'stats', 'peak_rss_kib', 'memavailable_mib',
    'Observe', 'Attention', 'MIGRATION_EXCLUDED',
    'InferencePlan', 'PlanError',
    'OODAModel',
    'Job', 'Scheduler', 'SchedulerError', 'SchedulerBlocked',
    'OODASession', 'ActionTicket', 'Evidence',
    'single', 'reduce4', 'signals', 'build_block_graph', 'scan_checks', 'conv_checks',
]