# Local smoke: real initialized PyTorch Core and R5C1 scheduler; native clock fixture only.
import struct, types, torch, json
from trace_r9ar1 import run
from carrier import CarrierHARP
from elpis_ooda.runtime import Core
class Clock:
    def __init__(self,api,epoch):self.epoch=epoch;self.tick=0;self.s=self;self.prepared=None
    def feed(self,data):self.tick+=len(data)
    def prepare(self):self.prepared=struct.pack('<QQ',self.tick,self.epoch)
    def commit(self,b):assert self.prepared is not None;self.tick+=1;self.prepared=None
    def done(self):assert self.prepared is None
class Frame:
    @staticmethod
    def from_buffer_copy(raw):
        tick,epoch=struct.unpack('<QQ',raw);return types.SimpleNamespace(protocol=types.SimpleNamespace(base=types.SimpleNamespace(tick=tick,epoch=epoch)),availability=0,lineage=[])
native=types.SimpleNamespace(Session=Clock,Frame=Frame,coordinates=lambda raw:[0]*6);api=types.SimpleNamespace(spine_tick=lambda s:s.tick)
if __name__=='__main__':
    torch.manual_seed(8);torch.set_num_threads(1);torch.set_num_interop_threads(1);base=CarrierHARP(32).state_dict();c=torch.nn.functional.normalize(torch.randn(87380,32),dim=-1);core=Core().eval().requires_grad_(False);x=torch.randint(256,(1,256));
    for i,policy in enumerate(('fixed_control','rolling_greedy','rolling_sample')):
        r=run(core,native,api,base,c,x,'initialized','one',policy,100+2*i,steps=32,period=4);print(json.dumps({k:v for k,v in r.items() if k not in ('rows','latency','final_audit','events')}),flush=True)
