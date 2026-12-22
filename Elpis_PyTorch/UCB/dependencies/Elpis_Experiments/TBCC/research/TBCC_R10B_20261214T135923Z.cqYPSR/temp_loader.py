import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
S=json.loads(Path("spec.json").read_text()); smoke="--smoke" in sys.argv or "--mechanics" in sys.argv
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def guard(event,args):
 if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.sendto'):raise RuntimeError('network prohibited')
sys.addaudithook(guard)
if not smoke:
 from safetensors.torch import load_file
 import elpis_temporal_native as pkg
 from elpis_temporal_native import Chronos3Config,Chronos3Model
 root=Path(os.environ['ROOT']);native=Path(os.environ['NATIVE']);assert Path(pkg.__file__).resolve().is_relative_to(native.resolve());assert torch.__version__=='2.9.1+cpu' and torch.version.cuda is None
 expected={line.split('  ',1)[1] for line in (native/'PAYLOAD_SHA256SUMS').read_text().splitlines() if '  elpis_temporal_native/' in line};assert {str(p.relative_to(native)) for p in (native/'elpis_temporal_native').rglob('*') if p.is_file()}==expected
 cfg=json.loads((root/'chronos-3-tiny/config.json').read_text());idx=[cfg['chronos_config']['quantiles'].index(q) for q in (.1,.5,.9)]
 model=Chronos3Model(Chronos3Config.from_dict(cfg)).float().cpu();w=load_file(str(root/'chronos-3-tiny/model.safetensors'),device='cpu');assert len(w)==144 and set(w)==set(model.state_dict());model.load_state_dict(w,strict=True);assert all(torch.equal(v,w[k].float()) for k,v in model.state_dict().items());del w;model.eval().requires_grad_(False)
 def digest():
  h=hashlib.sha256()
  for k,v in sorted(model.state_dict().items()):h.update(k.encode()+b'\0');h.update(v.detach().contiguous().numpy().tobytes())
  return h.hexdigest()
 pinned=S['temp_weight_digest'];assert digest()==pinned
 @torch.inference_mode()
 def infer(x):
  q=model(context=torch.tensor(x,dtype=torch.float32).unsqueeze(0),text=None,num_output_patches=1).quantile_preds;assert q.shape==(1,103,16) and bool(torch.isfinite(q).all()) and bool((q.diff(dim=1)>=0).all());return q[0,idx,:].T.numpy().astype(np.float64)
else:
 pinned=None
 def infer(x):
  # Mechanical fixture only; not a Chronos substitute in full execution.
  time.sleep(.001);m=np.repeat(float(x[-1]),16);return np.stack((m-.5,m,m+.5),axis=-1)
def context(family,seed):
 r=np.random.default_rng(seed);t=np.arange(512+64+16);noise=r.normal(0,.15,len(t));phase=r.uniform(0,6.28);period=r.uniform(17,51);base=np.sin(2*np.pi*t/period+phase)
 if family=='periodic':y=base+.35*np.sin(4*np.pi*t/period+phase)+noise
 elif family=='modulated':y=(.7+.3*np.sin(t/67+phase))*np.sin(2*np.pi*t/period+1.4*np.sin(t/83))+noise
 elif family=='ar':
  y=np.zeros(len(t));e=r.normal(0,.25,len(t))
  for i in range(1,len(t)):y[i]=.93*y[i-1]+e[i]
 else:y=.65*base+np.repeat(r.uniform(-1.3,1.3,13),48)[:len(t)]+noise
 y=(y-y[:512].mean())/max(.1,y[:512].std());return y.astype('<f4')
