from dataclasses import dataclass

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

@dataclass(frozen=True)
class Geometry:
    dim:int=256
    layers:int=4
    heads:int=4
    key:int=32
    value:int=32
    conv:int=4
    local_width:int=512
    expert_width:int=1024
    vocab:int=259
    chunk:int=64
    refinements:int=2



CONTEXT_CAPACITIES=(1048576,4194304,8388608,10485760)
DEFAULT_CONTEXT=CONTEXT_CAPACITIES[-1]
MAX_CONTEXT=CONTEXT_CAPACITIES[-1]
CONTEXT_RESERVE=524288

MAX_REASONING_HOPS=64


@dataclass(frozen=True)
class AddressGeometry:
    anchors:int=4
    token_width:int=128
    key_width:int=64
    page_hidden:int=384
    query_hidden:int=896
    def __post_init__(self):
        if any(type(x) is not int or x<1 for x in (self.anchors,self.token_width,self.key_width,self.page_hidden,self.query_hidden)):
            raise ValueError('positive address dimensions required')

@dataclass(frozen=True)
class SubstrateSpec:
    """Explicit transformation geometry, independent of total model size."""
    mode:str
    width:int
    experts:int=1
    def __post_init__(self):
        if self.mode not in ('DENSE','SPARSE','HYBRID') or type(self.width) is not int or self.width<1:
            raise ValueError('invalid substrate geometry')
        if type(self.experts) is not int or (self.mode=='DENSE' and self.experts!=1) or (self.mode!='DENSE' and self.experts<2):
            raise ValueError('invalid expert count')
