"""Bounded prompt-header witness. No extra learned parameters, no external parser.
The harness supplies the actual user-content span and response boundary.
"""
import torch, math, copy, hashlib, json
from torch.nn import functional as F
from . import language_task as L
from . import conditional as P
from .composition_task import need
SCALE=.25
PREFIX=len('User: '.encode()); SUFFIX=len('\nAssistant: '.encode())

def hidden(m,x,s=None):
    if s is None:s=m.new_state(len(x))
    return torch.cat([m.encode(c,s) for c in x.split(m.g.chunk,1)],1),s

def summarize(h,plen):
    j=torch.arange(h.shape[1],device=h.device)[None,:]
    mask=(j>=1+PREFIX)&(j<=plen[:,None]-SUFFIX)
    need(bool(mask.any(1).all()),'empty user content span')
    return (h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)

def fuse(z,a):
    # Align to 25% of current latent norm, without making the scale a trainable shortcut.
    return z+SCALE*F.normalize(a,dim=-1,eps=1e-6)*z.detach().norm(dim=-1,keepdim=True)

def forward(m,x,pm,enabled):
    if not enabled:return L.forward(m,x)
    h,s=hidden(m,x);plen=pm.sum(1);a=summarize(h,plen)
    mask=torch.arange(x.shape[1],device=x.device)[None,:]>=plen[:,None]
    z=torch.where(mask[...,None],fuse(h,a[:,None,:]),h)
    return m.readout(z),s

def objective(m,rows,wrong,mode):
    need(mode in ('NATIVE','HEADER'),'header arm')
    if mode=='NATIVE':return P.objective(m,rows,wrong,'CONTRAST')
    x,y,pm,am,em=L.pack(rows);z,s=forward(m,x,pm,True);need(s.position==x.shape[1],'real byte position')
    l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
    base=.5*l[pm].mean()+.5*l[am|em].mean()
    ids=sorted(wrong)
    if not ids:return base,int((pm|am).sum()),int(em.sum()),{'matched':0,'active':0,'gain_sum':0.,'margin_loss':0.}
    wr=[{**rows[i],'prompt':wrong[i]['prompt']} for i in ids]
    for i,r in zip(ids,wr):
        need(len(L.wire(r['prompt']).encode())==len(L.wire(rows[i]['prompt']).encode()),'same-length negative')
        need(r['reference']==rows[i]['reference'] and L.norm(r['prompt'])!=L.norm(rows[i]['prompt']),'negative isolation')
    wx,wy,wp,wa,we=L.pack(wr);wm=P.first_mask(wa);end=int(wm.nonzero()[:,1].max())+1
    wz,_=forward(m,wx[:,:end],wp[:,:end],True);wl=F.cross_entropy(wz.flatten(0,1),wy[:,:end].flatten(),ignore_index=258,reduction='none').reshape(len(ids),end)
    cm=P.first_mask(am);good=(l*cm).sum(1)/cm.sum(1);bad=(wl*wm[:,:end]).sum(1)/wm[:,:end].sum(1)
    gain=bad-good[ids];pen=F.relu(P.MARGIN-gain).mean();loss=base+P.COEF*pen
    return loss,int((pm|am).sum()),int(em.sum()),{'matched':len(ids),'active':int((gain<P.MARGIN).sum()),'gain_sum':float(gain.detach().sum()),'margin_loss':float(pen.detach())}

def prompt(m,row):
    p=torch.tensor([[256,*L.wire(row['prompt']).encode()]]);h,s=hidden(m,p)
    a=summarize(h,torch.tensor([p.shape[1]-1]));return h[:,-1],s,a

@torch.no_grad()
def score_answer(m,row,mode='FULL',donor=None,enabled=True,header_donor=None):
    if not enabled:return L.score_answer(m,row,mode,donor)
    # Match the native scorer's pre-final-byte reset semantics.
    p=[256,*L.wire((donor or row)['prompt']).encode()];a=list(row['reference'].encode());h,s=hidden(m,torch.tensor([p[:-1]]));anchor=summarize(h,torch.tensor([len(p)-1]))
    if header_donor is not None:anchor=prompt(m,header_donor)[2]
    if mode=='ZERO_HEADER':anchor=torch.zeros_like(anchor)
    if mode in ('ZERO_CELL','RESET'):
        blank=m.new_state(1);s.cells=blank.cells
        if mode=='RESET':s.tails=blank.tails
    h,_=hidden(m,torch.tensor([[p[-1],*a]]),s);logits=m.readout(fuse(h,anchor[:,None,:]));target=torch.tensor([*a,257]);loss=F.cross_entropy(logits[0],target,reduction='none');return loss[:-1],int(logits[0,-1].argmax()==257),float(loss[-1])

@torch.no_grad()
def greedy(m,row,enabled=True,cap=96,header_donor=None):
    if not enabled:return L.greedy(m,row,cap)
    z,s,a=prompt(m,row)
    if header_donor is not None:a=prompt(m,header_donor)[2]
    out=[];eos=False;invalid=False
    for _ in range(cap+1):
        k=int(m.readout(fuse(z,a)).argmax(-1))
        if k==257:eos=True;break
        if not 0<=k<256:invalid=True;break
        if len(out)==cap:break
        out.append(k);z=m.encode(torch.tensor([[k]]),s)[:,-1]
    b=bytes(out);grams=[b[i:i+8] for i in range(max(0,len(b)-7))]
    try:b.decode('utf-8','strict');valid_utf8=True
    except UnicodeError:valid_utf8=False
    return {'bytes':len(b),'eos':eos,'invalid_special':invalid,'utf8':valid_utf8,'cap':len(b)==cap and not eos,'exact':eos and b==row['reference'].encode(),'repeat8':1-len(set(grams))/len(grams) if grams else 0.,'repeat8_eligible':bool(grams),'preview':b[:64].decode('utf-8','replace')}

@torch.no_grad()
def evaluate(m,rows,enabled):
    if not enabled:return {'language':L.evaluate(m,rows),'attribution':P.attribution(m,rows)}
    m.eval();full=[score_answer(m,r) for r in rows];n=sum(len(t[0]) for t in full);g=[greedy(m,r) for r in rows[:16]];ng=len(g);elig=sum(x['repeat8_eligible'] for x in g)
    bpb=lambda seq:sum(float(x.sum()) for x in seq)/sum(len(x) for x in seq)/math.log(2)
    language={'cases':len(rows),'response_bytes':n,'answer_bpb':bpb([x[0] for x in full]),'first16_bpb':bpb([x[0][:16] for x in full]),'eos_top1_teacher':sum(x[1] for x in full),'eos_nll':sum(x[2] for x in full)/len(rows),'greedy':{'cases':ng,'mean_bytes':sum(x['bytes'] for x in g)/ng,'repeat8_eligible':elig,'mean_repeat8':sum(x['repeat8'] for x in g)/elig if elig else None,**{k:sum(x[k] for x in g) for k in ('eos','invalid_special','utf8','cap','exact')},'bounded_output_previews':[x['preview'] for x in g[:2]]}}
    for mode in ('ZERO_HEADER','ZERO_CELL','RESET'):
        losses=[score_answer(m,r,mode)[0] for r in rows];language[mode.lower()+'_bpb']=bpb(losses);language[mode.lower()+'_first16_bpb']=bpb([x[:16] for x in losses])
    out={}
    for name,ps in [('same_length_disjoint',P.pairs(rows,True)),('nearest_length_disjoint',P.pairs(rows,False))]:
        panels={}
        for iv in ('FULL_PROMPT_SWAP','HEADER_ONLY_SWAP'):
            accum={'pairs':len(ps),'cases':2*len(ps),'both_first16':0,'both_full':0,'positive_first16':0,'positive_full':0,'windows':{str(k):{'bytes':0,'gain_sum':0.,'correct_sum':0.} for k in (0,16,32,64)},'full_bytes':0,'full_gain_sum':0.}
            for i,j in ps:
                wins16=[];wins=[]
                for k,d in ((i,j),(j,i)):
                    c=full[k][0];w=score_answer(m,rows[k],donor=rows[d] if iv=='FULL_PROMPT_SWAP' else None,header_donor=rows[d] if iv=='HEADER_ONLY_SWAP' else None)[0]
                    need(c.shape==w.shape,'matched answer shape');delta=w-c;wins16.append(bool(delta[:16].sum()>0));wins.append(bool(delta.sum()>0));accum['full_bytes']+=len(c);accum['full_gain_sum']+=float(delta.sum())
                    for off in (0,16,32,64):
                        t=accum['windows'][str(off)];v=delta[off:off+16];t['bytes']+=len(v);t['gain_sum']+=float(v.sum());t['correct_sum']+=float(c[off:off+16].sum())
                accum['both_first16']+=int(all(wins16));accum['both_full']+=int(all(wins));accum['positive_first16']+=sum(wins16);accum['positive_full']+=sum(wins)
            for t in accum['windows'].values():
                n=t['bytes'];t['gain_bpb']=t.pop('gain_sum')/n/math.log(2) if n else None;t['correct_bpb']=t.pop('correct_sum')/n/math.log(2) if n else None
            n=accum['full_bytes'];accum['full_gain_bpb']=accum.pop('full_gain_sum')/n/math.log(2) if n else None;panels[iv]=accum
        out[name]=panels
    return {'language':language,'attribution':out}

def run(A,m,opt,p,cp,training,panels,geometry,fresh,swaps,R,D,V,C,G,train,test,seed,cycles,data,emit):
    n=len(train);need(n==cycles*8,'one complete continuation exposure')
    gen=torch.Generator().manual_seed(seed+692111);order=torch.randperm(n,generator=gen).reshape(cycles,2,4);dm=P.donors(train,seed+692113)
    if n==1024:need(len(dm)>=n//2,'insufficient exact-length matched training prompts')
    common,common_sha=A.adaptation_schedule(torch,p,cp,seed+692112,cycles)
    out={'base_sha':V.digest_model(m),'language_order_sha':hashlib.sha256(json.dumps(order.tolist()).encode()).hexdigest(),'common_order_sha':common_sha,'donor_sha':L.digest(sorted(dm.items())),'matched_training_cases':len(dm),'margin_nats_per_byte':P.MARGIN,'coefficient':P.COEF,'header_scale':SCALE,'baseline_attribution':P.attribution(m,test),'arms':{}}
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict())
    for arm in ('NATIVE','HEADER'):
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['base_sha'],'matched RAM fork')
        for pg in opt.param_groups:pg['lr']=.0005
        rec={'initial_sha':V.digest_model(m),'counts':dict.fromkeys(('resume','continuity','revision','wording','language'),0),'last_losses':{},'train_real_cases':0,'train_real_bytes':0,'train_eos_targets':0,'matched_cases':0,'active_margin_cases':0,'gain_sum':0.};out['arms'][arm]=rec
        for j,group in enumerate(common):
            spec=[(t,ids,h) for t,(ids,h) in group if t!='extra_resume'];spec.extend(('language',order[j,i],()) for i in range(2))
            for t,ids,h in spec:
                m.train();opt.zero_grad(set_to_none=True)
                if t=='language':
                    ii=ids.tolist();rows=[train[i] for i in ii];wrong={k:train[dm[i]] for k,i in enumerate(ii) if i in dm}
                    loss,nb,ne,metrics=objective(m,rows,wrong,arm);rec['train_real_cases']+=len(rows);rec['train_real_bytes']+=nb;rec['train_eos_targets']+=ne;rec['matched_cases']+=metrics['matched'];rec['active_margin_cases']+=metrics['active'];rec['gain_sum']+=metrics['gain_sum'];rec['last_margin_loss']=metrics['margin_loss']
                elif t=='resume':loss=R.objective(torch,m,p[t]['train'],ids,*h,True)
                elif t=='continuity':loss=D.objective(torch,m,p[t]['train'],ids,True)
                elif t=='revision':loss=V.objective(torch,m,p[t]['train'],ids,*h,'SCALAR')
                else:
                    need(t=='enroll','unexpected task');loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
                need(bool(torch.isfinite(loss)),'nonfinite continuation loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();rec['counts'][t]+=1;rec['last_losses'][t]=float(loss.detach());data['optimizer_updates']+=1
                if t=='language':data['header_language_updates']+=1
            if j==0 or (j+1)%16==0 or j+1==cycles:emit('HEADER_CONTINUATION',{'seed':seed,'arm':arm,'cycle':j+1,'counts':rec['counts'],'last_losses':rec['last_losses'],'matched_cases':rec['matched_cases'],'active_margin_cases':rec['active_margin_cases']})
        need(sum(rec['counts'].values())==6*cycles and rec['train_real_cases']==n and rec['train_eos_targets']==n,'continuation census');need(rec['train_real_bytes']==sum(len(L.wire(x['prompt']).encode())+len(x['reference'].encode()) for x in train),'complete positive byte census');need(rec['matched_cases']==len(dm),'negative census')
        rec['final_sha']=V.digest_model(m);rec.update(evaluate(m,test,arm=='HEADER'));rec['independent']=A.independent(torch,m,p,R,D,V,causal=True)
        rec['composition']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in panels.items()};rec['geometry']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in geometry.items()};rec['fresh']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in fresh.items()};rec['role_swap']={k:G.role_test(torch,m,geometry[k],v,D) for k,v in swaps.items()};rec['composition_causal']={iv:C.evaluate(torch,m,panels['fresh_long'],R,D,iv) for iv in ('swap_cell','no_first_commit','no_carry')}
        need(V.digest_model(m)==rec['final_sha'],'evaluation mutated weights');emit('HEADER_RESULT',{'seed':seed,'arm':arm,'answer_bpb':rec['language']['answer_bpb'],'attribution':rec['attribution'],'independent':{k:rec['independent'][k] for k in ('resume','continuity','revision')}})
    return out
