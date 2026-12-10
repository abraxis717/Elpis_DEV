"""Independent dense language composition of recovered primitives."""
from elpis_tower.architectures.language import LanguageTower, language_parameter_plan
from elpis_tower.config import SubstrateSpec

def build_dense(geometry, *, width, max_parameters, seed=40001):
    return LanguageTower(geometry, substrate=SubstrateSpec('DENSE',width), max_parameters=max_parameters,seed=seed)
