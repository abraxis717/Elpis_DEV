"""One factory for every size: ``build_elpis(target_parameters='500M', ...)`` or a preset, plan or config.

``device='meta'`` registers every trainable parameter without storage (for inventory and counting); any other device
builds the frozen tower (with the trained R13 native checkpoint when given), attaches R20's interface and the sparse
substrate, and returns a model whose ``controller`` drives the unchanged executor."""
from __future__ import annotations

import dataclasses
import hashlib
import subprocess
from pathlib import Path

import torch
from torch import nn

from ..config import TowerConfig
from ..dispatch.r20.banks import R20Banks
from ..relational import RelationalConfig
from ..tower import UnifiedTower
from . import accounting as acc
from .config import OWNERS, ScaleConfig
from .planner import Plan, plan_architecture
from .presets import preset as make_preset
from .substrate import ScaledController, Substrate, attach, modules_of, owner_of

FORMAT = 'elpis-scale/1'
PLANNER_VERSION = 1


def build_tower(seed: int, native_checkpoint: str | Path | None = None) -> UnifiedTower:
    """The frozen Elpis tower; ``native_checkpoint`` is a trained R13 compact reference (its native components)."""
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    if native_checkpoint is not None:
        tower.relational.load_state_dict(torch.load(native_checkpoint, map_location='cpu', weights_only=True))
    tower.set_mode(False)
    tower.requires_grad_(False)
    return tower


def frozen_parameters(tower) -> int:
    return sum(p.numel() for n, p in tower.named_parameters()
               if not n.startswith(('relational.r19.', 'relational.r20.', 'relational.r21.')))


def native_digest(tower) -> str:
    h = hashlib.sha256()
    for name, value in sorted(tower.state_dict().items()):
        if not name.startswith(('relational.r19.', 'relational.r20.', 'relational.r21.')):
            h.update(name.encode())
            h.update(value.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def commit_id() -> str:
    try:
        return subprocess.run(['git', '-C', str(Path(__file__).parent), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def resolve_config(target_parameters=None, *, preset: str | None = None, plan: Plan | None = None,
                   config: ScaleConfig | None = None, **plan_options) -> tuple:
    """``(ScaleConfig, Plan or None)`` from exactly one of a target, a preset, a plan or a config."""
    given = [x is not None for x in (target_parameters, preset, plan, config)]
    if sum(given) != 1:
        raise ValueError('give exactly one of target_parameters, preset, plan or config')
    if config is not None:
        return config, None
    if plan is None:
        plan = make_preset(preset, **plan_options) if preset else plan_architecture(target_parameters, **plan_options)
    return plan.config, plan


@dataclasses.dataclass
class Elpis:
    """A built model. ``modules`` is the trainable hierarchy (``r20`` interface, ``r21`` substrate)."""
    config: ScaleConfig
    plan: Plan | None
    modules: nn.ModuleDict
    tower: UnifiedTower | None = None
    seed: int = 7

    @property
    def controller(self) -> ScaledController:
        return ScaledController(self.tower)

    def trainable(self) -> int:
        return sum(p.numel() for p in self.modules.parameters())

    def inventory(self) -> list:
        """Every trainable tensor: name, shape, owner and eligibility class (frozen ones are ``tower``'s)."""
        out = []
        for name, p in self.modules.named_parameters():
            owner = owner_of(name)
            expert = '.experts.' in name
            persistent = owner == 'si' and not expert
            out.append({'name': name, 'shape': list(p.shape), 'numel': p.numel(), 'owner': owner,
                        'class': 'PERSISTENTLY_ELIGIBLE' if persistent else 'CONDITIONALLY_ELIGIBLE'})
        return out

    def manifest(self) -> dict:
        by_owner = {o: 0 for o in OWNERS}
        for row in self.inventory():
            by_owner[row['owner']] += row['numel']
        frozen = acc.FROZEN_PARAMETERS if self.tower is None else frozen_parameters(self.tower)
        return {'format': FORMAT, 'planner_version': PLANNER_VERSION, 'commit': commit_id(), 'name': self.config.name,
                'target_parameters': None if self.plan is None else self.plan.target,
                'frozen_parameters': frozen, 'trainable_parameters': self.trainable(),
                'total_parameters': frozen + self.trainable(), 'by_owner': by_owner,
                'config': self.config.to_dict(), 'seed': self.seed,
                'native_digest': None if self.tower is None else native_digest(self.tower),
                'plan': None if self.plan is None else self.plan.summary()}


def build_elpis(target_parameters=None, *, preset: str | None = None, plan: Plan | None = None,
                config: ScaleConfig | None = None, device: str = 'cpu', seed: int = 7,
                native_checkpoint: str | Path | None = None, allocation_policy='balanced_native',
                active_parameter_budget=None, **plan_options) -> Elpis:
    """Build the model of a parameter target, preset, plan or config (exactly one)."""
    options = dict(plan_options)
    if target_parameters is not None or preset not in (None, 'elpis-dev'):
        options.setdefault('allocation_policy', allocation_policy)
        if active_parameter_budget is not None:
            options.setdefault('active_parameter_budget', active_parameter_budget)
    cfg, plan = resolve_config(target_parameters, preset=preset, plan=plan, config=config, **options)
    if device == 'meta':
        with torch.device('meta'):
            modules = nn.ModuleDict({'r20': R20Banks(cfg.interface()), 'r21': Substrate(cfg)})
        return Elpis(cfg, plan, modules, None, seed)
    tower = build_tower(seed, native_checkpoint)
    realized = frozen_parameters(tower)
    if realized != acc.FROZEN_PARAMETERS:
        raise RuntimeError(f'the frozen tower has {realized:,} parameters; accounting assumes '
                           f'{acc.FROZEN_PARAMETERS:,}')
    attach(tower, cfg)
    if device != 'cpu':
        tower.to(device)
    return Elpis(cfg, plan, modules_of(tower), tower, seed)
