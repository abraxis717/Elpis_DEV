"""Frozen representation/readout diagnostic; no scheduler or production bridge changes."""
import json,sys,time,resource,traceback,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from trace_r9ar1 import make_trace,TraceBulk,sha
from reentry import ReentrySession
from elpis_ooda import Session,load_core
from elpis_ooda.checkpoint import state_sha
from train_r6c import corpus
from panel_backend import need
SEED=61217903

def split(docs,nt=512,nv=128):
    seen=set();rows=[]
    for k in sorted(docs,key=lambda k:sha(f'R9C:{k}'.encode())):
        raw=docs[k]
        if len(raw)<32:continue
        off=int(sha(f'R9C:offset:{k}'.encode())[:16],16)%(len(raw)-31)
        p=raw[off:off+32]
        if p in seen or p[:24] in {r[2][:24] for r in rows}:continue
        seen.add(p);rows.append((k,off,p))
        if len(rows)==nt+nv:break
    need(len(rows)==nt+nv,'insufficient unique documents');return rows

def ids(rows):return torch.tensor([list(r[2]) for r in rows],dtype=torch.long)
def perm(n,nt):return torch.cat((torch.arange(nt).roll(1),torch.arange(nt,n).roll(1)))

def scores(logits,y):
    loss=F.cross_entropy(logits.reshape(-1,256).double(),y.flatten(),reduction='none').reshape_as(y)
    return {'mean_nll':float(loss.mean()),'bpb':float(loss.mean()/0.6931471805599453),'top1':int((logits.argmax(-1)==y).sum()),'n':y.numel(),'block_nll':loss.mean(1).tolist()}

def slim(s):return {k:v for k,v in s.items() if k!='block_nll'}

def fit(x,y,nt,steps=240):
    # Fixed hyperparameters, no validation/test-driven tuning; fit normalization only on training rows.
    torch.manual_seed(SEED);mu=x[:nt].mean(0);sd=x[:nt].std(0,unbiased=False).clamp_min(1e-5);x=(x-mu)/sd
    head=nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Linear(128,8*256));opt=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01);g=torch.Generator().manual_seed(SEED)
    for _ in range(steps):
        i=torch.randint(nt,(min(nt,64),),generator=g);l=F.cross_entropy(head(x[i]).reshape(-1,256),y[i].flatten());need(torch.isfinite(l),'nonfinite training');opt.zero_grad(set_to_none=True);l.backward();opt.step()
    with torch.no_grad():
        train=scores(head(x[:nt]).reshape(-1,8,256),y[:nt]);test=scores(head(x[nt:]).reshape(-1,8,256),y[nt:]);return {'train':slim(train),'test':slim(test),'block_nll':test['block_nll'],'params':sum(p.numel() for p in head.parameters())}

def compare(arms,matched,controls):
    a=arms[matched];return {k:{'gain_nats':arms[k]['test']['mean_nll']-a['test']['mean_nll'],'block_wins':sum(x>y for x,y in zip(arms[k]['block_nll'],a['block_nll'])),'gate':arms[k]['test']['mean_nll']-a['test']['mean_nll']>=.05 and sum(x>y for x,y in zip(arms[k]['block_nll'],a['block_nll']))>len(a['block_nll'])/2} for k in controls}

@torch.no_grad()
def representations(h,x):
    # Exact singleton encoder used by deployed Bulk. No batched arithmetic substitution.
    cue=torch.cat([h.encode_evidence(p[None,:24]) for p in x]);code=torch.cat([h.encode_evidence(p[None,16:]) for p in x]);return cue,code

@torch.no_grad()
def core_features(core,profile,x,code,decoy,nt,batch=16):
    ys=x[:,24:];all_logits={k:[] for k in ('base','zero','matched','decoy','writer')};features={k:[] for k in ('z','matched_delta','decoy_delta','writer_delta')};readback=0
    before=state_sha(core)
    for i in range(0,len(x),batch):
        p=x[i:i+batch];c=code[i:i+batch];d=decoy[i:i+batch];s=Session(core,batch=len(p),profile=profile);s.admit(0,p[:,:24]);writer=core.backbone.write(p[:,16:]);ls={k:[] for k in all_logits}
        for j in range(8):
            ticket,l=s.prepare();z=ReentrySession._initial_latent(s);need(torch.equal(l,core.read(z)),'canonical base parity');s._latent=z
            outputs={}
            for k,v in (('zero',torch.zeros_like(c)),('matched',c),('decoy',d),('writer',writer)):
                # Identical scratch-column placement/readback and shared continuation operator.
                scratch=s._clone();scratch.cells[0][...,0]=v.reshape(len(p),4,32).clone();got=core.backbone.get(scratch,0);need(torch.equal(got,v),'scratch readback');readback+=len(p);outputs[k]=ReentrySession._continue_latent(s,got);ls[k].append(core.read(outputs[k]))
            ls['base'].append(l)
            if j==0:
                features['z'].append(z.clone());
                for k in ('matched','decoy','writer'):features[k+'_delta'].append(outputs[k]-outputs['zero'])
            s.commit(ticket,p[:,24+j:25+j]);need(s.position==25+j,'teacher forced clock')
        for k in ls:all_logits[k].append(torch.stack(ls[k],1))
    need(state_sha(core)==before,'core changed')
    result={k:scores(torch.cat(v)[nt:],ys[nt:]) for k,v in all_logits.items()};base=result['base']['mean_nll'];return {k:torch.cat(v) for k,v in features.items()},{'scores':{k:slim(v) for k,v in result.items()},'gain_vs_base':{k:base-v['mean_nll'] for k,v in result.items()},'scratch_readbacks':readback,'model_state_sha256':before,'scope':'isolated batched canonical Session and actual continuation; no HARP retrieval or native scheduler'}

def run(h,rows,nt,cores,steps=240):
    x=ids(rows);y=x[:,24:];ix=perm(len(x),nt);need(not torch.any(ix==torch.arange(len(x))),'decoy identity');cue,code=representations(h,x);zero=torch.zeros_like(code);need(torch.isfinite(code).all(),'finite evidence');arms={}
    for k,v in {'prefix':torch.cat((cue,zero),1),'matched':torch.cat((cue,code),1),'decoy':torch.cat((cue,code[ix]),1),'code_only':torch.cat((zero,code),1)}.items():arms[k]=fit(v,y,nt,steps)
    r={'split':{'train':nt,'test':len(x)-nt,'train_sha256':sha(json.dumps(rows_ids(rows[:nt]),separators=(',',':')).encode()),'test_sha256':sha(json.dumps(rows_ids(rows[nt:]),separators=(',',':')).encode()),'document_disjoint':len({v[0] for v in rows})==len(rows)},'evidence':{'arms':arms,'comparison':compare(arms,'matched',('prefix','decoy')),'code_std':float(code.std()),'raw_oracle_top1':int((x[nt:,16:][:,8:]==y[nt:]).sum())},'profiles':[]}
    for name,profile,core in cores:
        f,d=core_features(core,profile,x,code,code[ix],nt);z=f['z'];a={}
        for k,v in {'base':torch.cat((z,torch.zeros_like(z)),1),'matched':torch.cat((z,f['matched_delta']),1),'decoy':torch.cat((z,f['decoy_delta']),1),'writer':torch.cat((z,f['writer_delta']),1)}.items():a[k]=fit(v,y,nt,steps)
        r['profiles'].append({'checkpoint':name,'profile':profile,'direct':d,'probe':a,'comparison':compare(a,'matched',('base','decoy')),'delta_rms':{k:float(v.square().mean().sqrt()) for k,v in f.items() if k!='z'}})
    return r

def rows_ids(rows):return [(k,o,sha(p)) for k,o,p in rows]

def main():
    w,weight,data=map(Path,sys.argv[1:]);p=w/'panel.json';r={'completed':False};t=time.perf_counter()
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);st=torch.load(weight,map_location='cpu',weights_only=True);h=make_trace(TraceBulk,32,{k:v for k,v in st.items() if k!='codebook'},st['codebook']);before=state_sha(h);rows=split(corpus(data));root=Path('/mnt/primesauce/Elpis_PyTorch/OODA');cores=[(n,p,load_core(root,n)) for n,p in [('r4c_one_only','one'),('r4a_unified','one'),('r4a_unified','fixed')]];need([state_sha(c) for _,_,c in cores]==['2e7724d8e16e9732b2df8bc27498be3e9ecd09156bbacfe42ab24df3a6131986','93fd2bc880a8bd7febe36c1f768f60e72c95bbc9ae11d8aec03d25a7b22dbe49','93fd2bc880a8bd7febe36c1f768f60e72c95bbc9ae11d8aec03d25a7b22dbe49'],'core lineage');r.update(run(h,rows,512,cores));need(state_sha(h)==before,'HARP weights changed');r.update(completed=True,harp_state_sha256=before)
    except Exception as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,wall_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);p.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
