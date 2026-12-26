"""Frozen Core/HARP; isolated trainable scratch-code alignment diagnostic."""
import json,sys,time,resource,traceback
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from probe_r9c import split,ids,rows_ids,scores,slim,sha,make_trace,TraceBulk,corpus,need,state_sha,Session,load_core,ReentrySession
SEED=61217904

class Align(nn.Module):
    def __init__(self):
        super().__init__();self.map=nn.Linear(128,128,bias=False);nn.init.eye_(self.map.weight)
    def forward(self,c):
        # Identity-centered map, bounded by the existing evidence coordinate range.
        return self.map(c).clamp(-1.,1.)

def partition(docs,nt=1024,nv=128,ne=128,exclude=640):
    old=split(docs,exclude-128,128) if exclude else []
    used={r[0] for r in old};prefix={r[2][:24] for r in old};rows=[]
    for k in sorted(docs,key=lambda k:sha(f'R9D:{k}'.encode())):
        raw=docs[k]
        if k in used or len(raw)<32:continue
        off=int(sha(f'R9D:offset:{k}'.encode())[:16],16)%(len(raw)-31);p=raw[off:off+32]
        if p[:24] in prefix:continue
        prefix.add(p[:24]);rows.append((k,off,p))
        if len(rows)==nt+nv+ne:break
    need(len(rows)==nt+nv+ne,'insufficient fresh docs');return rows,old

def disjoint_decoys(x,bounds):
    # deterministic rotation; forbid same payload or target suffix across each pair
    out=[]
    for a,b in zip(bounds,bounds[1:]):
        ix=torch.arange(a,b);v=None
        for shift in range(1,b-a):
            c=ix.roll(shift)
            if not ((x[ix,24:]==x[c,24:]).all(1)).any():v=c;break
        need(v is not None,'no valid decoy permutation');out.append(v)
    return torch.cat(out)

@torch.no_grad()
def features(core,profile,x,batch=16):
    hs=[];zs=[];bases=[]
    for p in x.split(batch):
        s=Session(core,batch=len(p),profile=profile);s.admit(0,p[:,:24]);h=[];z=[];l=[]
        for j in range(8):
            ticket,b=s.prepare();v=ReentrySession._initial_latent(s);need(torch.equal(b,core.read(v)),'base parity');h.append(s._h.clone());z.append(v);l.append(b);s.commit(ticket,p[:,24+j:25+j]);need(s.position==25+j,'clock parity')
        hs.append(torch.stack(h,1));zs.append(torch.stack(z,1));bases.append(torch.stack(l,1))
    return torch.cat(hs),torch.cat(zs),torch.cat(bases)

def continued(core,h,z,c):
    return core.read(ReentrySession._continue_latent(SimpleNamespace(core=core,_h=h,_latent=z),c))

def eval_logits(core,h,z,c,adapter=None,batch=128):
    v=[]
    with torch.no_grad():
        for i in range(0,len(c),batch):
            a=h[i:i+batch];b=z[i:i+batch];e=c[i:i+batch]
            if adapter is not None:e=adapter(e)
            e=e[:,None,:].expand(-1,8,-1).reshape(-1,128);v.append(continued(core,a.reshape(-1,128),b.reshape(-1,128),e).reshape(-1,8,256))
    return torch.cat(v)

def fit(core,h,z,c,y,nt,nv,steps,seed):
    torch.manual_seed(seed);m=Align();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);g=torch.Generator().manual_seed(seed);best=None;best_loss=float('inf');history=[];eye=torch.eye(128)
    for step in range(steps+1):
        if step%50==0 or step==steps:
            vl=eval_logits(core,h[nt:nt+nv],z[nt:nt+nv],c[nt:nt+nv],m);loss=scores(vl,y[nt:nt+nv])['mean_nll'];history.append({'step':step,'validation_nll':loss})
            if loss<best_loss:best_loss=loss;best={k:v.detach().clone() for k,v in m.state_dict().items()};best_step=step
        if step==steps:break
        i=torch.randint(nt,(128,),generator=g);j=torch.randint(8,(128,),generator=g);l=continued(core,h[i,j],z[i,j],m(c[i]));loss=F.cross_entropy(l,y[i,j])+.001*(m.map.weight-eye).square().mean();need(bool(torch.isfinite(loss)),'nonfinite training');opt.zero_grad(set_to_none=True);loss.backward();need(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()),'gradient failure');opt.step()
    m.load_state_dict(best);m.eval();return m,{'best_step':best_step,'validation_nll':best_loss,'history':history,'parameters':sum(p.numel() for p in m.parameters()),'weight_delta_rms':float((m.map.weight.detach()-eye).square().mean().sqrt())}

@torch.no_grad()
def scratch_check(core,profile,x,c,m):
    # Actual canonical scratch placement and continuation; verify against the direct
    # differentiable operator used during training, on equal singleton geometry.
    count=0
    for p,e in zip(x,c):
        s=Session(core,batch=1,profile=profile);s.admit(0,p[None,:24]);e=m(e[None,:]);need(bool(torch.isfinite(e).all()) and float(e.abs().max())<=1.,'code bounds')
        for j in range(8):
            ticket,b=s.prepare();s._latent=ReentrySession._initial_latent(s);scratch=s._clone();scratch.cells[0][...,0]=e.reshape(1,4,32).clone();got=core.backbone.get(scratch,0);need(torch.equal(got,e),'scratch code readback');a=core.read(ReentrySession._continue_latent(s,got));b=continued(core,s._h,s._latent,e);need(torch.equal(a,b),'scratch continuation parity');s.commit(ticket,p[None,24+j:25+j]);need(s.position==25+j,'scratch clock');count+=1
    return count

def compare(s,controls):
    a=s['aligned_matched'];return {k:{'gain_nats':s[k]['mean_nll']-a['mean_nll'],'block_wins':sum(x>y for x,y in zip(s[k]['block_nll'],a['block_nll'])),'gate':s[k]['mean_nll']-a['mean_nll']>=.01 and sum(x>y for x,y in zip(s[k]['block_nll'],a['block_nll']))>len(a['block_nll'])/2} for k in controls}

def run(harp,rows,old,nt,nv,cores,steps=600,workspace=None):
    x=ids(rows);y=x[:,24:];n=len(x);start=nt+nv;ix=disjoint_decoys(x,[0,nt,start,n]);before=state_sha(harp)
    with torch.no_grad():code=torch.cat([harp.encode_evidence(p[None,16:]) for p in x]);need(bool(torch.isfinite(code).all()),'finite evidence')
    r={'split':{'train':nt,'validation':nv,'test':n-start,'r9c_excluded':len(old),'document_disjoint':len({v[0] for v in rows+old})==len(rows)+len(old),'train_sha256':sha(json.dumps(rows_ids(rows[:nt]),separators=(',',':')).encode()),'validation_sha256':sha(json.dumps(rows_ids(rows[nt:start]),separators=(',',':')).encode()),'test_sha256':sha(json.dumps(rows_ids(rows[start:]),separators=(',',':')).encode()),'decoy_suffix_distinct':True},'profiles':[]}
    for name,profile,core in cores:
        frozen=state_sha(core);need(all(not p.requires_grad for p in core.parameters()),'frozen core');hh,zz,base=features(core,profile,x);d=code[ix];a,ta=fit(core,hh,zz,code,y,nt,nv,steps,SEED);b,tb=fit(core,hh,zz,d,y,nt,nv,steps,SEED)
        hs=hh[start:];zs=zz[start:];c=code[start:];dc=d[start:];yy=y[start:];arms={'base':base[start:],'zero_hop':eval_logits(core,hs,zs,torch.zeros_like(c)),'raw_matched':eval_logits(core,hs,zs,c),'raw_decoy':eval_logits(core,hs,zs,dc),'aligned_matched':eval_logits(core,hs,zs,c,a),'aligned_decoy':eval_logits(core,hs,zs,dc,a),'shuffled_trained_matched':eval_logits(core,hs,zs,c,b),'shuffled_trained_decoy':eval_logits(core,hs,zs,dc,b)};s={k:scores(v,yy) for k,v in arms.items()};ctrl=('base','zero_hop','raw_matched','aligned_decoy','shuffled_trained_matched');comp=compare(s,ctrl);reads=scratch_check(core,profile,x[start:start+min(8,n-start)],c[:min(8,n-start)],a);need(state_sha(core)==frozen,'core changed')
        with torch.no_grad():v=a(c);norm={'raw_rms':float(c.square().mean().sqrt()),'aligned_rms':float(v.square().mean().sqrt()),'clipped_fraction':float((v.abs()==1).float().mean()),'zero_exact':bool(torch.equal(a(torch.zeros_like(c)),torch.zeros_like(c)))}
        need(norm['zero_exact'],'zero identity');entry={'checkpoint':name,'profile':profile,'model_state_sha256':frozen,'scores':{k:slim(v) for k,v in s.items()},'block_nll':{k:v['block_nll'] for k,v in s.items()},'comparison':comp,'matched_training':ta,'shuffled_training':tb,'scratch_readbacks':reads,'code_geometry':norm,'adapter_state_sha256':state_sha(a),'shuffled_adapter_state_sha256':state_sha(b),'utility_gate':all(v['gate'] for v in comp.values())};r['profiles'].append(entry)
        if workspace is not None:
            # Diagnostic weights only, kept locally for subsequent independent replay.
            for k,m in [('matched',a),('shuffled',b)]:
                path=workspace/f'{name}_{profile}_{k}.pt';torch.save(m.state_dict(),path);entry[k+'_checkpoint_sha256']=sha(path.read_bytes())
    need(state_sha(harp)==before,'HARP changed');return r

def main():
    w,weight,data=map(Path,sys.argv[1:]);p=w/'panel.json';r={'completed':False};t=time.perf_counter()
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);st=torch.load(weight,map_location='cpu',weights_only=True);h=make_trace(TraceBulk,32,{k:v for k,v in st.items() if k!='codebook'},st['codebook']);before=state_sha(h);rows,old=partition(corpus(data));need(sha(json.dumps(rows_ids(old[:512]),separators=(',',':')).encode())=='3dc29045ac948cef590f0bf8f1ada5385f73d6c877b83466dd2c50e15341436a' and sha(json.dumps(rows_ids(old[512:]),separators=(',',':')).encode())=='4002cfe28195a80f7564d9c7ce4a0ce834fde99239a15e53cc3455cfb331872d','R9C exclusion lineage');root=Path('/mnt/primesauce/Elpis_PyTorch/OODA');cores=[(n,p,load_core(root,n)) for n,p in [('r4c_one_only','one'),('r4a_unified','one'),('r4a_unified','fixed')]];need([state_sha(c) for _,_,c in cores]==['2e7724d8e16e9732b2df8bc27498be3e9ecd09156bbacfe42ab24df3a6131986','93fd2bc880a8bd7febe36c1f768f60e72c95bbc9ae11d8aec03d25a7b22dbe49','93fd2bc880a8bd7febe36c1f768f60e72c95bbc9ae11d8aec03d25a7b22dbe49'],'core lineage');r.update(run(h,rows,old,1024,128,cores,workspace=w));need(state_sha(h)==before,'HARP weights changed');r.update(completed=True,harp_state_sha256=before)
    except Exception as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,wall_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);p.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
