"""Independent routed language composition; original top-two/shared routing."""
from elpis_tower.architectures.language import LanguageTower, language_parameter_plan
from elpis_tower.config import SubstrateSpec

def build_moe(geometry, *, width, experts, shared=False, max_parameters, seed=40001):
    return LanguageTower(geometry, substrate=SubstrateSpec('HYBRID' if shared else 'SPARSE',width,experts), max_parameters=max_parameters,seed=seed)
