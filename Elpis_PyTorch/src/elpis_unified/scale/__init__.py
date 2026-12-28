"""R21: a sparse, configurable learned substrate around the frozen faculties and R20's SI dispatcher.

``ScaleConfig`` describes a model; ``planner.plan_architecture`` derives one from a parameter budget;
``factory.build_elpis`` instantiates it. SI still chooses every operation; the added banks are SI- or faculty-owned
specialists, routed locally, and only selected experts execute."""
from __future__ import annotations

from .config import BankSpec, ContextSpec, ScaleConfig

__all__ = ['BankSpec', 'ContextSpec', 'ScaleConfig']
