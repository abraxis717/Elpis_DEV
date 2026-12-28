"""Hardware profiles and discovery (§21). A profile states what a machine is expected to have; discovery reports what
this process can actually see. A declared profile is used for planning; training runs only on discovered devices."""
from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path

import torch

GIB = 1024 ** 3

# the declared development target: a 24 GiB Blackwell primary, a secondary 8 GiB Turing card (never pooled), no swap
PROFILES = {
    'ouroboros': {'host_memory_gib': 64, 'swap_gib': 0, 'workspace': 'the data disk (see OUROBOROS_TRAINING.md)',
                  'devices': [{'device': 'cuda:0', 'name': 'NVIDIA RTX PRO 4000 Blackwell', 'memory_gib': 24,
                               'bf16': True, 'compute_capability': '12.0'},
                              {'device': 'cuda:1', 'name': 'NVIDIA GeForce RTX 2080 SUPER', 'memory_gib': 8,
                               'bf16': False, 'compute_capability': '7.5'}]},
}


def _meminfo() -> dict:
    out = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            out[key] = int(value.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return out


def discover(output_dir: str | Path | None = None) -> dict:
    info = _meminfo()
    devices = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            devices.append({'device': f'cuda:{i}', 'name': p.name, 'memory_gib': round(total / GIB, 2),
                            'free_gib': round(free / GIB, 2), 'compute_capability': f'{p.major}.{p.minor}',
                            'bf16': (p.major, p.minor) >= (8, 0)})
    storage = None
    if output_dir is not None:
        probe = Path(output_dir)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        usage = shutil.disk_usage(probe)
        storage = {'path': str(probe), 'free_gib': round(usage.free / GIB, 2), 'total_gib': round(usage.total / GIB, 2)}
    return {'platform': platform.platform(), 'python': platform.python_version(), 'torch': torch.__version__,
            'cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available(), 'devices': devices,
            'cpu_count': os.cpu_count(), 'host_memory_gib': round(info.get('MemTotal', 0) / GIB, 2),
            'host_available_gib': round(info.get('MemAvailable', 0) / GIB, 2),
            'swap_gib': round(info.get('SwapTotal', 0) / GIB, 2), 'storage': storage,
            'optimizers': ['adamw', 'adamw-host'] + (['adafactor'] if hasattr(torch.optim, 'Adafactor') else []),
            'compile': hasattr(torch, 'compile')}


def resolve(hardware: str = 'auto', device: str | None = None, precision: str = 'auto',
            output_dir: str | Path | None = None, *, planning_only: bool = False) -> dict:
    """``{'profile', 'discovered', 'device', 'precision', 'capacity_gib', 'host_gib', 'notes'}``.

    ``hardware``: auto | cpu | cuda | ouroboros. The primary device alone is used; memory is never summed."""
    found = discover(output_dir)
    notes = []
    if hardware not in ('auto', 'cpu', 'cuda', *PROFILES):
        raise ValueError(f'unknown hardware {hardware!r}')
    profile = PROFILES.get(hardware)
    if device is None:
        if hardware == 'cpu' or (hardware == 'auto' and not found['devices']):
            device = 'cpu'
        elif found['devices']:
            device = 'cuda:0'
        elif profile is not None and planning_only:
            device = profile['devices'][0]['device']
            notes.append(f'planning against the declared {hardware} profile; no accelerator is visible here')
        else:
            raise RuntimeError(f'--hardware {hardware} needs a CUDA device and none is visible; '
                               'give --device cpu to run on the CPU')
    if device.startswith('cuda'):
        index = int(device.split(':')[1]) if ':' in device else 0
        source = found['devices'] if index < len(found['devices']) else (profile or {}).get('devices', [])
        if index >= len(source):
            raise RuntimeError(f'device {device} is not available')
        card = source[index]
        capacity, bf16 = card.get('free_gib', card['memory_gib']), card['bf16']
    else:
        capacity, bf16 = found['host_available_gib'], True
        if profile is not None and not found['devices'] and planning_only:
            capacity = profile['host_memory_gib']
    if precision == 'auto':
        precision = 'bf16' if device.startswith('cuda') and bf16 else 'fp32'
    elif precision == 'bf16' and not bf16:
        raise ValueError(f'{device} does not support bf16')
    host = profile['host_memory_gib'] if profile is not None and planning_only else found['host_available_gib']
    return {'profile': hardware, 'discovered': found, 'device': device, 'precision': precision,
            'capacity_gib': round(float(capacity), 2), 'host_gib': round(float(host), 2), 'notes': notes}
