"""R72I: matched flat versus shared-window record enrollment, same parameter registry.
The window operator is experimental and used only on externally staged fact records.
Historical replay and structured graph operators remain byte-for-byte unchanged.
"""
import copy, collections, math, re, time
import torch
from torch.nn import functional as F
from . import binding as B
from . import record_binding as E
from . import payload_binding as P
from . import linguistic_transfer as T
from . import record_scale as RS
from . import language_task as L
from . import header as H
from . import prompt_substrate as S
from . import curriculum as J
from . import dynamics as Y
from . import fact_geometry as FG
from . import geometry_breadth as GB
from elpis_tower.components.hqr.core.attention import retrieve_message
from .composition_task import need

ARMS=('FLAT','WINDOW'); WIDTH=8; LR=GB.LR
SELECTED={'650101':'77776cfdd2d2be349f6399ff8bda49e620515862581631ca9182b72c50411404','650102':'62ce1842148246db26d43fe1ca61eec98e1f901029d9d4706f67f72a4a782538'}
REF_FRESH={'650101':(128,128,128,128),'650102':(127,127,127,126)}
NEW={'new_carries':('{n} carries a {c} card.',r'([A-Za-z]+) carries a ([a-z]+) card\.',False),
     'new_held_by':('A {c} card is held by {n}.',r'A ([a-z]+) card is held by ([A-Za-z]+)\.',True)}
TRAIN_FORMS=(*GB.FORMS,*GB.EXTRA)
NOVEL=(*GB.UNSEEN,*NEW)

def window_pages(m,p,valid):
    # The same first-layer tensor is folded into eight relative taps. No extra weights.
    need(p.ndim==3 and p.shape==valid.shape and p.shape[-1]==34 and valid.dtype==torch.bool,'page shape')
    need(bool((valid.sum(-1)>=WIDTH).all()) and not bool(valid[...,:2].any()),'owned record window geometry')
    # contiguous nonempty valid spans only (no holes, no second record on a page)
    need(bool(((valid[...,1:] & ~valid[...,:-1]).sum(-1)==1).all()),'record mask contiguity')
    z=m.page_down(m.embed(p.masked_fill(~valid,258))).masked_fill(~valid[...,None],0)
    w=m.page_net[0].weight.reshape(128,34,m.rank)
    taps=torch.stack([w[:,j::WIDTH].sum(1)/math.sqrt(w[:,j::WIDTH].shape[1]) for j in range(WIDTH)],-1)
    x=z.reshape(-1,34,m.rank).transpose(1,2)
    mask=valid.reshape(-1,34).unfold(-1,WIDTH,1).all(-1)
    h=F.conv1d(x,taps,bias=m.page_net[0].bias)
    pooled=m.page_net[1](h).masked_fill(~mask[:,None,:],-torch.inf).amax(-1)
    need(bool(torch.isfinite(pooled).all()),'nonfinite local pooling')
    d,k,v=m.page_net[2](pooled).split((2*m.rank,4*m.rank,4*m.rank),-1)
    shape=p.shape[:2];r=m.rank
    return F.normalize(d.reshape(*shape,2,r),dim=-1),k.reshape(*shape,4,r),v.reshape(*shape,4,r),valid[:,:,2:].any(-1)

def enroll(m,raws,arm):
    need(arm in ARMS and all(WIDTH<=len(x)<=32 for x in raws),'one-record page extent')
    if arm=='FLAT':return S.enroll(m,raws)
    p,v=S.pack_pages(raws);need(p.shape[1]==1,'one page per record')
    return window_pages(m,p,v)

def bank_for(m,rr,arm):
    n=len(rr[0]['facts']);need(2<=n<=8 and all(len(r['facts'])==n for r in rr),'bounded bank cardinality')
    bank=enroll(m,[torch.tensor(list(f.encode()),dtype=torch.long) for r in rr for f in r['facts']],arm)
    need(bank[0].shape[1]==1 and bool(bank[-1].all()),'live record bank')
    return tuple(t.reshape(len(rr),n,*t.shape[2:]) for t in bank)

def objective(m,rr,arm):
    if arm=='FLAT':return FG.objective(m,rr)
    x,y,pm,am,em=L.pack(rr);h,s=H.hidden(m,x)
    a=h[torch.arange(len(rr)),torch.tensor([r['anchor_ix'] for r in rr])]
    bank=bank_for(m,rr,arm);ctx,score=T.context(m,a,bank)
    z=torch.where((am|em)[...,None],m.readout(h+ctx),m.readout(h))
    loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
    ans=loss[am|em].mean();rl=F.cross_entropy(score,E.labels(rr))
    return ans+rl,int(pm.sum()),int(am.sum()),int(em.sum()),float(ans.detach()),float(rl.detach())

def render_new(raw,form):
    template,pat,reverse=NEW[form];out=[]
    for r in raw:
        fs,_=E.records(r);edges=[(f.split()[0],f.split()[3]) for f in fs];name=edges[r['route']][0]
        facts=[template.format(n=a,c=b) for a,b in edges];pre,suf=T.QUERIES['base'];prompt=' '.join(facts)+' '+pre+name+suf
        cursor=len(b'User: ');spans=[];decoded=[];wire=L.wire(prompt).encode()
        for f in facts:
            end=cursor+len(f.encode());spans.append((cursor,end));match=re.fullmatch(pat,f)
            need(match is not None and wire[cursor:end]==f.encode() and WIDTH<=end-cursor<=32,'new record geometry')
            decoded.append(match.groups()[::-1] if reverse else match.groups());cursor=end+1
        ix=cursor+len(pre)+len(name)
        q=re.fullmatch(r"What color is (\w+)'s card\?",prompt[cursor-len(b'User: '):]);need(q is not None and q.group(1)==name,'question grammar')
        need(len(wire)<=256 and wire[ix-len(name):ix]==name.encode() and decoded[r['route']]==(name,r['reference']) and decoded[1-r['route']][1]==r['other'] and set(decoded)=={tuple(e) for e in r['edges']},'semantic/anchor authority')
        out.append(dict(r,prompt=prompt,facts=facts,spans=spans,anchor_ix=ix))
    return out

def populations(pop,fresh,n):
    train,old,prior,gpd,pd=GB.populations(pop,fresh,n)
    _,_,gtest,_=FG.populations(pop,fresh,n)
    usedpan={**pop,'r72f':old['BASE'],'r72g':gtest['base'],'r72h':prior['base']}
    raw=T.fresh_groups(usedpan,fresh,n)
    cohorts={f:GB.render(raw,f) for f in (*TRAIN_FORMS,*GB.UNSEEN)}
    cohorts.update({f:render_new(raw,f) for f in NEW})
    # Complete group exclusion and matched semantics; no target or field labels reach enrollment.
    used={T.group_key(rr[i:i+4]) for rr in [*usedpan.values(),fresh] for i in range(0,len(rr),4)}
    need(not any(T.group_key(raw[i:i+4]) in used for i in range(0,len(raw),4)),'fresh combination leakage')
    for f,rr in cohorts.items():
        need(len({r['prompt'] for r in rr})==len(rr) and all((r['edges'],r['reference'],r['route'])==(b['edges'],b['reference'],b['route']) for r,b in zip(rr,raw)),'matched panel authority')
        for i in range(0,len(rr),4):
            a,b,c,d=rr[i:i+4];need(a['facts']==b['facts'] and c['facts']==d['facts'] and a['route']==c['route'] and b['route']==d['route'] and a['route']!=b['route'] and a['reference']==d['reference'] and b['reference']==c['reference'] and a['reference']!=b['reference'],'quartet authority')
            need(len({len(L.wire(r['prompt']).encode()) for r in (a,b,c,d)})==1,'quartet extent')
    need(not ({r['prompt'] for rr in train.values() for r in rr}&{r['prompt'] for rr in cohorts.values() for r in rr}),'training prompt leakage')
    return train,old,prior,cohorts,gpd,pd,T.describe(cohorts)

@torch.no_grad()
def assess(m,rr,arm,iv='FULL',cap=12):
    need(iv in ('FULL','ORACLE','SWAP_BANK','SWAP_ANCHOR','ZERO_BANK') and len(rr)%4==0,'evaluation geometry')
    m.eval();exact=[];opposite=[];route=eos=first=preferred=0;mass=entropy=margin=0.
    for off in range(0,len(rr),4):
        batch=rr[off:off+4];n=len(batch[0]['facts']);x=torch.tensor([[256,*L.wire(r['prompt']).encode()] for r in batch]);h,s=H.hidden(m,x)
        a=h[torch.arange(4),torch.tensor([r['anchor_ix'] for r in batch])];bank=bank_for(m,batch,arm);lab=E.labels(batch);target=lab
        if iv=='SWAP_BANK':bank=tuple(t[[2,3,0,1]] for t in bank)
        elif iv=='SWAP_ANCHOR':
            a=a[[1,0,3,2]];target=lab[[1,0,3,2]]
        score=E.scores(m,a,bank);weights=score.softmax(-1);route+=int((score.argmax(-1)==target).sum());mass+=float(weights.gather(1,target[:,None]).sum());entropy+=float((-(weights*weights.clamp_min(1e-30).log2()).sum(-1)).sum());margin+=float((score.gather(1,target[:,None]).squeeze(1)-score.masked_fill(F.one_hot(target,n).bool(),-torch.inf).amax(-1)).sum())
        if iv=='ORACLE':weights=F.one_hot(lab,n).to(score.dtype)
        _,k,v,_=bank;q=m.read_q(a);alpha=(torch.einsum('br,bnkr->bnk',q,k)*m.rank**-.5).softmax(-1)
        ctx=m.to_z(torch.einsum('bn,bnr->br',weights,retrieve_message(alpha,v)))[:,None,:]
        if iv=='ZERO_BANK':ctx=torch.zeros_like(ctx)
        if iv=='FULL' and n==2:preferred+=int((T.nll(m,batch,ctx,'reference')<T.nll(m,batch,ctx,'other')).sum())
        z=h[:,-1:];outs=[bytearray() for _ in batch];done=[False]*4;ended=[False]*4
        for step in range(cap+1):
            ks=m.readout(z+ctx)[:,-1].argmax(-1).tolist();feed=[]
            for j,k in enumerate(ks):
                if not done[j]:
                    if k==257:ended[j]=True;done[j]=True
                    elif not 0<=k<256 or step==cap:done[j]=True
                    else:outs[j].append(k)
                feed.append(k if not done[j] else 0)
            if all(done):break
            z=m.encode(torch.tensor(feed)[:,None],s)
        for r,o,e in zip(batch,outs,ended):
            b=bytes(o);ref=r['reference'].encode();exact.append(e and b==ref);opposite.append(e and b==r['other'].encode());first+=int(b[:1]==ref[:1]);eos+=int(e)
    n=len(rr);out={'cases':n,'exact':sum(exact),'opposite_exact':sum(opposite),'first_byte':first,'eos':eos,'route_correct':route,'quartets':sum(all(exact[i:i+4]) for i in range(0,n,4))}
    if iv=='FULL':out.update(mean_target_mass=round(mass/n,6),mean_entropy_bits=round(entropy/n,6),mean_target_margin=round(margin/n,6),preferred=preferred if len(rr[0]['facts'])==2 else None)
    return out

def evaluate(m,cohorts,arm,emit,seed,stage):
    out={}
    for f,rr in cohorts.items():
        panel={iv:assess(m,rr,arm,iv) for iv in ('FULL','ORACLE','SWAP_BANK','SWAP_ANCHOR','ZERO_BANK')}
        out[f]={'metrics':panel,'qualification_pass':T.qualify(panel)['pass']};emit('WINDOW_EVAL',{'seed':seed,'arm':arm,'stage':stage,'panel':f,'full':panel['FULL'],'pass':out[f]['qualification_pass']})
    return out

def train_arm(A,m,opt,p,training,R,D,V,rows,train,seed,data,emit,arm,sched,cycles):
    common,order,work,_=sched
    for pg in opt.param_groups:pg['lr']=LR
    counts=dict.fromkeys(('resume','continuity','revision','wording','language','binding'),0);forms=collections.Counter();ts=time.monotonic();last={};prompt=response=eos=0
    for j in range(cycles):
        jobs=[(t,ids,h,None) for t,(ids,h) in common[j] if t!='extra_resume'];jobs += [('language',ids,(),None) for ids in order[j][:4]];jobs += [('binding',ids,(),f) for f,ids in work[j]]
        for t,ids,h,ft in jobs:
            m.train();opt.zero_grad(set_to_none=True)
            if t=='resume':loss=R.objective(torch,m,p[t]['train'],ids,*h,True)
            elif t=='continuity':loss=D.objective(torch,m,p[t]['train'],ids,True)
            elif t=='revision':loss=V.objective(torch,m,p[t]['train'],ids,*h,'SCALAR')
            elif t=='enroll':loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
            else:
                if t=='binding':loss,np,na,ne,al,rl=objective(m,[train[ft][i] for i in ids],arm);forms[ft]+=len(ids)
                else:loss,np,na,ne=J.objective(m,[rows[i] for i in ids],'BALANCED')
                prompt+=np;response+=na;eos+=ne
            need(bool(torch.isfinite(loss)),'nonfinite window loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();counts[t]+=1;data['optimizer_updates']+=1;data['new_learning_updates']+=1;last[t]=float(loss.detach())
        if j==0 or (j+1)%8==0 or j+1==cycles:emit('WINDOW_TRAIN',{'seed':seed,'arm':arm,'cycle':j+1,'counts':counts,'last_loss':last})
    need(counts==dict(resume=cycles,continuity=cycles,revision=cycles,wording=cycles,language=4*cycles,binding=4*cycles) and eos==32*cycles,'new exposure census')
    need(dict(forms)=={f:2*cycles for f in TRAIN_FORMS},'form exposure census')
    return {'counts':counts,'forms':dict(forms),'positive_prompt_bytes':prompt,'positive_response_bytes':response,'eos_targets':eos,'last_loss':last,'seconds':time.monotonic()-ts,'final_sha':V.digest_model(m)}

def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224,strict=False):
    pop,desc=E.population(train_groups,test_groups);fresh,fd=P.fresh_population(pop,test_groups);train,old,prior,test,gpd,pd,nd=populations(pop,fresh,test_groups)
    data.update(binding_population=desc,fresh_binding_population=fd,geometry_transfer_population=gpd,breadth_population=pd,window_population=nd)
    if strict:need(gpd==FG.POP_AUTH and pd==GB.POP_AUTH and nd==POP_AUTH,'population authority')
    orig=P.schedule(A,p,cp,rows,pop,seed,cycles,0);new=P.schedule(A,p,cp,rows,pop,seed,cycles,720400);sched=FG.schedule(A,p,cp,rows,pop,seed,cycles);wide=GB.wide_schedule(sched,cycles)
    out={'base_sha':V.digest_model(m),'replay_schedule':orig[-1],'continuation_schedule':new[-1],'geometry_schedule':sched[-1],'wide_schedule':wide[-1],'arms':{}};rec['binding']=out
    if strict:
        ref=A.R72A_REF[str(seed)];need(out['base_sha']==ref['base_sha'] and all(orig[-1][k]==ref[k] for k in orig[-1]) and desc==A.R72C_POP and fd==A.R72D_FRESH and new[-1]==A.R72D_REF[str(seed)]['schedule'] and sched[-1]==GB.SCHEDULE_AUTH[str(seed)] and wide[-1]==WIDE_AUTH[str(seed)],'historical schedule authority')
    out['replay']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'ROUTE',orig,cycles,'route_replay')
    if strict:need(out['replay']['final_sha']==A.R72C_ROUTE_REF[str(seed)],'R72C weight authority')
    out['selected_r72d']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'REPLAY',new,cycles,'payload')
    if strict:need(out['selected_r72d']['final_sha']==A.R72D_REF[str(seed)]['weight'],'R72D weight authority')
    base=E.assess(m,fresh);out['baseline_fresh']={k:base[k] for k in ('exact','route_correct','first_byte','eos','cases')}
    if strict:need(base['exact']==A.R72D_REF[str(seed)]['exact'],'R72D baseline authority')
    # Historical narrow replay accounting is reclassified even on an interrupted training call.
    before=data['new_learning_updates']
    try:out['selected']=GB.train_arm(A,m,opt,p,training,R,D,V,rows,train,seed,data,emit,'NARROW_HALF',sched,cycles)
    finally:
        replayed=data['new_learning_updates']-before;data['narrow_replay_updates']+=replayed;data['new_learning_updates']=before
    if strict:need(out['selected']['final_sha']==SELECTED[str(seed)],'R72H NARROW_HALF exact weight mismatch')
    out['selected_verified']=bool(strict);out['narrow_fresh_baseline']={f:assess(m,prior[f],'FLAT')['exact'] for f in GB.FORMS}
    if strict:need(tuple(out['narrow_fresh_baseline'].values())==REF_FRESH[str(seed)],'R72H fresh evaluator parity')
    need(V.digest_model(m)==out['selected']['final_sha'],'baseline mutated weights')
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict());start=data['new_learning_updates'];scale=RS.population(fresh)
    for arm in ARMS:
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['selected']['final_sha'],'fork mismatch')
        a=train_arm(A,m,opt,p,training,R,D,V,rows,train,seed,data,emit,arm,wide,cycles);out['arms'][arm]=a
        a['r72f']=evaluate(m,old,arm,emit,seed,'R72F');a['fresh']=evaluate(m,test,arm,emit,seed,'FRESH')
        a['independent']=A.independent(torch,m,p,R,D,V,causal=True)
        a['composition']={k:C.evaluate(torch,m,panels[k],R,D,'full')['exact'] for k in ('long','fresh_long','fresh_wording')}
        a['causal']={iv:{'exact':v['exact'],'opposite_exact':v['opposite_exact']} for iv,v in ((iv,C.evaluate(torch,m,panels['fresh_long'],R,D,iv)) for iv in ('swap_cell','no_first_commit','no_carry'))}
        a['scale']={str(n):{iv:assess(m,scale[n],arm,iv) for iv in ('FULL','SWAP_BANK','ORACLE')} for n in (2,4,8)}
        a['natural']={k:Y.teacher(m,v) for k,v in [('historical',oldtest),('fresh',newtest)]}
        need(V.digest_model(m)==a['final_sha'] and sum(v.numel() for v in m.parameters())==623100,'weight immutability and parameter census')
        a['adaptation_pass']=all(v['qualification_pass'] for v in a['r72f'].values()) and all(a['fresh'][f]['qualification_pass'] for f in TRAIN_FORMS)
        a['novel_pass']=all(a['fresh'][f]['qualification_pass'] for f in NOVEL)
        a['retention_pass']=all(a['independent'][k]>=.95*len(p['resume']['heldout']['active']) for k in ('resume','continuity','revision','revision_decision')) and all(v>=.95*len(panels[k]['active']) for k,v in a['composition'].items()) and all(q['FULL']['exact']>=.90*q['FULL']['cases'] and q['SWAP_BANK']['opposite_exact']>=.90*q['FULL']['cases'] for q in a['scale'].values()) and a['causal']['swap_cell']['opposite_exact']>=.90*len(panels['fresh_long']['active'])
        emit('WINDOW_RESULT',{'seed':seed,'arm':arm,'adaptation_pass':a['adaptation_pass'],'novel_pass':a['novel_pass'],'retention_pass':a['retention_pass']})
    out['new_learning_updates']=data['new_learning_updates']-start;need(out['new_learning_updates']==24*cycles,'new update census')

POP_AUTH={'base': {'cases': 128, 'groups': 32, 'sha256': '320dd98d2dc8f7f623a331242a00b01c3a05ec41cbfd99048ec24c4292399f02', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'lexical': {'cases': 128, 'groups': 32, 'sha256': 'ece6dec393657919e65bc396939ff6207b967c8bef38c9c8e169df4cd080cf17', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'length': {'cases': 128, 'groups': 32, 'sha256': 'ca2be8f801124558b1dd1e6402d8d3840a41a0cefbed6e6fd6c5ab2fae24ffdf', 'edges': 64, 'max_prompt_bytes': 90, 'max_record_bytes': 22}, 'order': {'cases': 128, 'groups': 32, 'sha256': '7e869cade6d732360214dc8c778059ab4ee437e7eccd2c3c77dc2968de78ee7f', 'edges': 64, 'max_prompt_bytes': 86, 'max_record_bytes': 20}, 'keeps': {'cases': 128, 'groups': 32, 'sha256': 'ceec993d1a185db709d00c66bf9d69a6fab4383ff29c38e2e552946d75ae0a8b', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'definite': {'cases': 128, 'groups': 32, 'sha256': 'c93121eadc18f2774825be9cc7803556063aacd6ac5c9b25cb4fed8522fa0674', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'belongs': {'cases': 128, 'groups': 32, 'sha256': 'edea8d2e1495d2c36642d9651559184b0313cfe93f2655e894cf1744e5e821bb', 'edges': 64, 'max_prompt_bytes': 102, 'max_record_bytes': 28}, 'possessive': {'cases': 128, 'groups': 32, 'sha256': 'a9dbe9721ed62c5c5f30d18d5e252bf4aff187fe10f3a813e805a429eee01964', 'edges': 64, 'max_prompt_bytes': 94, 'max_record_bytes': 24}, 'novel_shift': {'cases': 128, 'groups': 32, 'sha256': 'f75218ce72dd5c6014c286b1fee9c6dca0414ce3f487314f2150c979045a1b3a', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'novel_order': {'cases': 128, 'groups': 32, 'sha256': 'f937920f6986f34652bdcc58378dbbd35aabef436844834cdd88f7868d0a8e2e', 'edges': 64, 'max_prompt_bytes': 96, 'max_record_bytes': 25}, 'novel_for': {'cases': 128, 'groups': 32, 'sha256': 'ba1fba127902f055ca41aa6087c8eeadb395f7494e41aebdecb6ad526162c31a', 'edges': 64, 'max_prompt_bytes': 100, 'max_record_bytes': 27}, 'novel_named': {'cases': 128, 'groups': 32, 'sha256': '3c459741ecd7574ddd93f2f3c81dc9b97d85eaa6af9604a506538be1f658900e', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'new_carries': {'cases': 128, 'groups': 32, 'sha256': '0bf091bf70ae06331e92b5300e948e39d65bd5367a2d6ce9407e07250c11ceae', 'edges': 64, 'max_prompt_bytes': 96, 'max_record_bytes': 25}, 'new_held_by': {'cases': 128, 'groups': 32, 'sha256': 'c9c3f89e0c19ac93cc4fb87f10d7a164aec17993aeff7ce3af164624209b8dac', 'edges': 64, 'max_prompt_bytes': 102, 'max_record_bytes': 28}}
WIDE_AUTH={'650101': {'common_order_sha': {'resume': '27928165b998046d228c02a3e1fd2b6fc0b945601593be07cdd56e5aaea81d7e', 'continuity': 'a4903961d24bb0bc3550420bed81c3c46d9f235984aa5d79b91c9b5b1b1a9082', 'revision': 'b109c18553a030d1230678a99db57b83a21b9aacaff5b493b78ecee075007c35', 'extra_resume': '4803691051548b2789a70847f2aecdb6369838a2a815e7e08a3a307bc4f7ecd8', 'enroll': '71bde84a04e5e77b6954d7a844b5a85b02f7ec26ae8b46d040b44cdff96e9937'}, 'natural_order_sha': '5381da15360efa99415daf7bacd9f1f0357e2072e8a06025faa46b15f25cef06', 'binding_order_sha': 'eb84165ffcc6eae3ee81b5c57dcc532bbbd9c0288cf097d62ec08fdfdc3628b6', 'interleaved_binding_sha': 'b95f89a07d7c984729c8c5b4c9ee50a940f122ca3ea3e71d37d88e2e6cee2ed7', 'form_exposures': {'base': 128, 'definite': 128, 'length': 128, 'possessive': 128, 'lexical': 128, 'belongs': 128, 'order': 128, 'keeps': 128}}, '650102': {'common_order_sha': {'resume': 'b1956f18da7b4b25b3096ca4d290a4603fb40fb92a7f32fa26e1957329705057', 'continuity': '79f459ddaf1e08e8667d4938292d635f02491a50c27402afa992f1803734b88b', 'revision': 'd58db7d210f5994f5c57a39dabdfcc8184deb1ef6e9b4a35659b9246a3cb880b', 'extra_resume': '06c1171af1b738b3ecbcb8e087a3de41322c0ba01fd360426fe4bc0b4d68dd71', 'enroll': '5e1057777b642ddb27102e92bc6954903e1f6e4ba232dda34cb9a90c21f892bf'}, 'natural_order_sha': '4dde9e59251022466dc3747edcd4d3ee1634f661021775217c3fe6a2446a1704', 'binding_order_sha': '371ff59db787612a43c5763cc41e7f2005f5fe263c820c03031eeda449544bb9', 'interleaved_binding_sha': 'aac11bb78c9ca64f807411d6cc52920263f50430d95e339e6ccff2a828f42884', 'form_exposures': {'base': 128, 'definite': 128, 'length': 128, 'possessive': 128, 'lexical': 128, 'belongs': 128, 'order': 128, 'keeps': 128}}}
