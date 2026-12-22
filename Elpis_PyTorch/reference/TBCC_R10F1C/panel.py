import sys,os,json,hashlib,time,resource
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
ROOT=Path("/mnt/primesauce/Elpis_Experiments/TBCC/research")
C2=ROOT/"TBCC_R10C2_20261214T144349Z.qU9icz";C1=ROOT/"TBCC_R10C1_20261214T143542Z.wIstIW"
sys.path.insert(1,str(C2));sys.path.insert(2,str(C1))
from fresh import *
from coexist import carrier_defs,restore_fresh
A=json.loads((HERE/'authority.json').read_text())

def digest_model(m):
    h=hashlib.sha256()
    for n,p in sorted(m.state_dict().items()):h.update(n.encode()+b'\0');h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def pinfile(suffix):
    p=[Path(k) for k in A['pins'] if k.endswith(suffix)];need(len(p)==1,'unique pin '+suffix);return p[0]

def record(stage,fields):
    with open("progress.jsonl","a",encoding="utf-8") as f:f.write(json.dumps(dict(stage=stage,fields=fields),sort_keys=True)+"\n")

def main():
    need(Path(sys.executable)==Path(A['runtime_paths'][0]),'host interpreter');need(torch.__version__.startswith('2.8.') and torch.version.cuda=='12.8','host torch');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    need(torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(12,0),'SM120 isolation');device=torch.device('cuda:0');torch.cuda.reset_peak_memory_stats()
    ck=Path(A['checkpoint']);sys.path.insert(0,str(ck.parent.parent/'pytorch'))
    import sophontic_geometric_reasoning as adapter
    import holodiff.v5_chain_forward as chain
    from holodiff.v5_phase3_data import build_v5_phase3_batch as builder
    model,tok,context=adapter._load_model(ck,device);model.eval().requires_grad_(False);need(sum(p.numel() for p in model.parameters())==163041792,'model geometry');before=digest_model(model);need(before=='f2427bbec1179469910c93bbc9ebd3f6a71987bbdfcb741807c64b5a4ca47908','frozen model identity')
    record("checkpoint_loaded",dict(model_digest=before,parameters=163041792));start=time.monotonic();token_ids=(25101,17821);answer_ids=[25101,17821,20035];need([tok.decode([x]).strip() for x in answer_ids]==['False','True','Unknown'],'answer token identity')
    sp=Path(A['sophontic_workspace'])/'semantic_train.py';ns=carrier_defs(sp,device,A['pins'][str(sp)])
    pp=pinfile('/SOPHONTIC_P2C3C_20261214T134737Z.2xytpsac/projection_parameters.npz');import numpy as np
    with np.load(pp,allow_pickle=False) as p:proj=torch.from_numpy(p['projection'].copy()).to(device);gain=float(p['gain']);stage=int(p['stage']);ids=p['answer_ids'].tolist()
    need(proj.shape==(8,768) and bool(torch.isfinite(proj).all()) and gain==.5 and stage==2 and ids==answer_ids,'semantic projection identity');proj_before=proj.clone()
    api=ns['NativeClock'](pinfile('/SOPHONTIC_P1C1_20261213T165609Z.6ipofu78/libpublication.so'))
    maps={l.split(maxsplit=5)[-1].strip() for l in Path('/proc/self/maps').read_text().splitlines() if '/' in l}
    lib=pinfile('/SOPHONTIC_P1C1_20261213T165609Z.6ipofu78/libpublication.so');need({x for x in maps if x.endswith('/libpublication.so')}=={str(lib)},'legacy map identity')
    from consistency_transport import run,GROUPS,EPOCHS
    from adjudicate_f1c import summarize as adjudicate
    record('consistency_transport_started',dict(groups=GROUPS,epochs=EPOCHS));torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    prior=json.loads((Path(json.loads((HERE/'r10f1b_pins.json').read_text())['workspace'])/'actual.json').read_text())['rows']
    rows=run(model,chain,builder,tok,context,proj,api,ns,device,answer_ids,prior=prior)
    check=adjudicate(json.loads(json.dumps(rows)),prior);record('consistency_transport_complete',dict(checks=check['checks'],analog_improvement_pp=check['analog_improvement_pp'],final_analog={k:v['final_analog_geometry'] for k,v in check['arms'].items()},diagnostics=check['diagnostics']))
    after=digest_model(model);need(before==after and torch.equal(proj_before,proj) and all(p.grad is None for p in model.parameters()),'mutation');torch.cuda.synchronize()
    print(json.dumps(dict(status='CONSISTENCY_TRANSPORT_COMPLETE',rows=rows,summary=check,model_digest_before=before,model_digest_after=after,model_parameters=163041792,model_loads=1,gpu=torch.cuda.get_device_name(0),optimizer_steps=0,new_trainable_parameters=0,volatile_fitted_factor_bytes=check['fit_factor_bytes'],fitted_transport_map=True,semantic_projection_frozen=True,weights_persisted=False,latent_state_persisted=False,actual_legacy_admissions=72,native_frame_replay=False,actual_chronos_run=False,controlled_semantic_masks=True,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),host_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,wall_s=time.monotonic()-start),sort_keys=True))
if __name__=='__main__':main()
