"""Named models. The four size presets are planner requests (§19); ``elpis-dev`` is an explicit small dense model for
CPU qualification: R20's interface with one dense specialist per bank."""
from __future__ import annotations

from .config import BankSpec, ScaleConfig
from .planner import Plan, plan_architecture
from . import accounting as acc

SIZES = {'elpis-200m': 200_000_000, 'elpis-500m': 500_000_000, 'elpis-1b': 1_000_000_000,
         'elpis-4b': 4_000_000_000}
NAMES = ('elpis-dev', *SIZES)


def dev_config() -> ScaleConfig:
    dense = BankSpec(64, 1, 64)
    return ScaleConfig(name='elpis-dev', si=dense, observe=dense, orient=dense, decide=dense, act=dense)


def preset(name: str, **options) -> Plan:
    if name == 'elpis-dev':
        cfg = dev_config()
        counts = acc.count(cfg)
        per_event = {d: acc.active(cfg, d) for d in acc.DESTINATIONS}
        return Plan(cfg, counts['total'], False, max(a['per_event'] for a in per_event.values()),
                    {'name': 'dense-diagnostic'}, counts, per_event, ['explicit dense diagnostic preset'])
    if name not in SIZES:
        raise ValueError(f'unknown preset {name!r}; one of {NAMES}')
    return plan_architecture(SIZES[name], name=name, **options)
