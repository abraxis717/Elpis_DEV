"""Diagnostic task functions extracted unchanged from R66C; not production runtime."""
import hashlib,json,time
BATCH=16;DEPTHS=(1,2,4,8,16)

def need(ok,msg):
    if not ok:raise RuntimeError(msg)


def population(torch,n,seed,style,split,seen):
    import random
    from elpis_tower.components.harp import Index
    from elpis_tower.components.exact_selection import gather_pages
    need(n%4==0,'factorial population');rng=random.Random(seed);rows=[];ident=[]
    def bank(graph,order,query):
        def record(a):return (b'REL: '+bytes([65+a])+(b' leads to ' if style==0 else b' connects with ')).ljust(30,b' ')+b'>'+bytes([65+graph[a]])
        raw=torch.tensor(list(b''.join(record(a) for a in order)),dtype=torch.long)[None,:];need(raw.shape==(1,256),'record geometry')
        idx=Index(raw,1048576);ids,_=idx.select(query[None,:],torch.empty((1,0),dtype=torch.long),eligible_end=256,ranked=False)
        need(torch.equal(ids,torch.arange(8)*32),'complete HARP topic retrieval');p,m=gather_pages(ids,256,lambda pos:raw[0,pos]);need(torch.equal(p[:,2:].flatten(),raw[0]),'exact evidence payload');return p,m
    def trajectory(graph,order,start,depth):
        path=[];answers=[]
        for _ in range(depth):path.append(order.index(start));start=graph[start];answers.append(65+start)
        return torch.tensor(path),torch.tensor(answers)
    attempts=0
    while len(rows)<n:
        attempts+=1;need(attempts<100000,'population exhaustion')
        start=rng.randrange(8);ga=tuple(rng.randrange(8) for _ in range(8));gb=tuple(rng.randrange(8) for _ in range(8));gc=tuple(rng.sample(range(8),8))
        if len({ga,gb,gc})!=3 or any(g in seen for g in (ga,gb,gc)):continue
        fa,fb=ga[ga[start]],gb[gb[start]]
        if fa==fb:continue
        # All eight identities appear in training; adjacent unordered forecast pairs are reserved for transfer.
        adjacent=(fa-fb)%8 in (1,7)
        if adjacent!=(split=='unseen_pair'):continue
        keep,revise=rng.sample(range(8),2);seen.update((ga,gb,gc));o1=rng.sample(range(8),8);o2=rng.sample(range(8),8)
        q1=torch.tensor(list((b'REL: follow ' if style==0 else b'REL: trace  ')+bytes([65+start])),dtype=torch.long)
        banks=[bank(g,o1,q1) for g in (ga,gb)]
        paths=[trajectory(g,o1,start,2) for g in (ga,gb)]
        for observed in (fa,fb):
            # Both candidate plans are visible, but their choice is never supplied to the model.
            q2=torch.tensor(list((b'REL: keep '+bytes([65+keep])+b' revise '+bytes([65+revise])+b' seen '+bytes([65+observed])) if style==0 else (b'REL: stay '+bytes([65+keep])+b' change '+bytes([65+revise])+b' got '+bytes([65+observed]))),dtype=torch.long)
            need(len(q2)<=32 and int(q2[-1])==65+observed,'actual observation geometry');p2,m2=bank(gc,o2,q2)
            for i,(g,f) in enumerate(((ga,fa),(gb,fb))):
                p1,m1=banks[i];path1,ans1=paths[i];path2,ans2=trajectory(gc,o2,keep if f==observed else revise,16)
                rows.append((q1,q2,p1,m1,p2,m2,path1,ans1,path2,ans2,torch.tensor(f==observed)))
                ident.append((g,gc,start,o1,o2,keep,revise,observed,f))
    out=dict(zip(('q1','q2','pages1','valid1','pages2','valid2','path1','answer1','path2','answer2','confirmed'),map(torch.stack,zip(*rows))))
    for k in ('q1','q2','pages2','valid2'):need(torch.equal(out[k][::2],out[k][1::2]),'fixed-observation counterfactual input '+k)
    for k in ('q1','pages1','valid1','path1','answer1'):need(torch.equal(out[k][0::4],out[k][2::4]) and torch.equal(out[k][1::4],out[k][3::4]),'fixed-forecast counterfactual input '+k)
    need(bool((out['answer2'][::2]!=out['answer2'][1::2]).all()) and bool((out['path2'][::2]!=out['path2'][1::2]).all()),'counterfactual distinct answer and route')
    need(bool((out['confirmed'].reshape(-1,4)==torch.tensor([True,False,False,True])).all()),'factorial balance')
    need(bool((out['q2'][:,-1]==out['answer1'][:,-1]).eq(out['confirmed']).all()),'prediction target relation')
    out['identities']=ident;return out


def digest_population(p):
    h=hashlib.sha256(json.dumps(p['identities'],separators=(',',':')).encode())
    for k,v in sorted(p.items()):
        if k!='identities':h.update(k.encode());h.update(str(tuple(v.shape)).encode());h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def digest_model(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fork(m,s):
    t=m.new_state(s.batch);t.cells=list(s.cells);t.tails=list(s.tails);t.position=s.position;t.relational_address=s.relational_address;t.query_anchor=s.query_anchor;t.expected_observation=s.expected_observation;return t


def expand_state(m,s,idx):
    t=m.new_state(len(idx));t.cells=[v[idx] for v in s.cells];t.tails=[None if v is None else v[idx] for v in s.tails];t.position=s.position;return t


def stage1(torch,m,p,ids):
    # Quartet order is [forecast A, forecast B] for each of two observations.
    # Compute each distinct first operation exactly once, before either observation.
    need(len(ids)%4==0 and bool((ids.reshape(-1,4)==ids[::4,None]+torch.arange(4)).all()),'quartet batch order')
    qids=ids[::4];pairids=ids.reshape(-1,4)[:,:2].flatten();q=p['q1'][qids];one=m.new_state(len(q));z=m.encode(q,one)[:,-1];ix=torch.arange(len(q)).repeat_interleave(2);s=expand_state(m,one,ix);z=z[ix];base=s.cells[-1];pos=s.position;tails=tuple(s.tails);lower=tuple(s.cells[:-1]);bank=m.enroll(p['pages1'][pairids],p['valid1'][pairids]);y,a,c=m.reason(z,s,bank,2,commit=True)
    need(s.position==pos and all(x is y for x,y in zip(tails,s.tails)) and all(x is y for x,y in zip(lower,s.cells[:-1])) and s.cells[-1] is c,'internal state commit contract')
    ix=(torch.arange(len(q))[:,None]*2+torch.tensor([0,1,0,1])).flatten();s=expand_state(m,s,ix);base=base[ix];y=y[ix];a=a[ix]
    # Evaluate each predictive distribution once, then share it across both observed outcomes.
    distinct=y.reshape(-1,4,y.shape[-1])[:,:2].reshape(-1,y.shape[-1]);s.expected_observation=m.forecast(distinct)[ix]
    need(s.expected_observation.shape==(len(ids),m.g.dim) and torch.equal(s.expected_observation[0::4],s.expected_observation[2::4]) and torch.equal(s.expected_observation[1::4],s.expected_observation[3::4]),'forecast geometry/causal ordering');return s,base,y,a


def bank2(torch,m,p,ids):
    need(torch.equal(p['pages2'][ids],p['pages2'][ids[::4]].repeat_interleave(4,0)) and torch.equal(p['valid2'][ids],p['valid2'][ids[::4]].repeat_interleave(4,0)),'second bank quartet identity')
    return tuple(v.repeat_interleave(4,0) for v in m.enroll(p['pages2'][ids[::4]],p['valid2'][ids[::4]]))


def observe(m,s,q):
    pos=s.position;z=m.encode(q,s)[:,-1];need(s.position==pos+q.shape[1],'observation must advance sequence exactly once');return z


def stage2(m,z,s,bank,h,mode,forecast,observed,transition=True,diagnostic_path=None,oracle_discrepancy=None,diagnostic_first=None):
    before=s.position;cells=tuple(s.cells);tails=tuple(s.tails)
    context_mode='SCALAR' if mode=='ENROLL_ONLY' else mode
    if oracle_discrepancy is None:
        zz=m.prediction_context(z,forecast,observed,context_mode)
    else:
        import torch
        need(not torch.is_grad_enabled() and context_mode=='SCALAR','oracle discrepancy only for scalar inference diagnostics')
        zz=z+m.prediction_to_z(oracle_discrepancy[:,None].expand_as(z))
    y,a,_=m.reason(z if mode=='ENROLL_ONLY' else zz,s,bank,h,write=False,feedback=True,commit=False,transition=transition,diagnostic_path=diagnostic_path,initial_z=zz if mode=='ENROLL_ONLY' else None,diagnostic_first=diagnostic_first)
    need(s.position==before and all(x is y for x,y in zip(cells,s.cells)) and all(x is y for x,y in zip(tails,s.tails)),'second phase mutates persistent state');return y,a


def forward(torch,m,p,ids,h,mode):
    s,base,y1,a1=stage1(torch,m,p,ids);q=p['q2'][ids];z=observe(m,s,q);bank=bank2(torch,m,p,ids);y2,a2=stage2(m,z,s,bank,h,mode,s.expected_observation,q[:,-1]);return y1,a1,y2,a2


def objective(torch,m,p,ids,h,mode):
    from torch.nn import functional as F
    y1,a1,y2,a2=forward(torch,m,p,ids,h,mode)
    first=F.cross_entropy(y1,p['answer1'][ids,-1])+.5*F.cross_entropy(a1.flatten(0,1),p['path1'][ids].flatten())
    second=F.cross_entropy(y2,p['answer2'][ids,h-1])+.5*F.cross_entropy(a2.flatten(0,1),p['path2'][ids,:h].flatten())
    return first+second


def gradient_check(torch,m,p,mode):
    from torch.nn import functional as F
    ids=torch.arange(8);y1,a1,y2,a2=forward(torch,m,p,ids,2,mode);loss=F.cross_entropy(y2,p['answer2'][ids,1])+.5*F.cross_entropy(a2.flatten(0,1),p['path2'][ids,:2].flatten())
    gy=torch.autograd.grad(loss,y1,allow_unused=True,retain_graph=True)[0]
    need((gy is None) if mode=='CELL' else (gy is not None and bool(torch.isfinite(gy).all()) and float(gy.norm())>0),'forecast gradient isolation')
    loss.backward();out={'first_forecast_logits':0. if gy is None else float(gy.norm())}
    for name in ('embed','blocks','page_net','bridge','write_key','write_value','write_gate','prediction_to_z'):
        grads=[v.grad for k,v in m.named_parameters() if (k==name or k.startswith(name+'.')) and v.grad is not None]
        need(all(bool(torch.isfinite(g).all()) for g in grads),'nonfinite grad '+name);out[name]=sum(float(g.square().sum()) for g in grads)**.5
        need(out[name]>0 if name!='prediction_to_z' or mode!='CELL' else out[name]==0,'gradient '+name)
    m.zero_grad(set_to_none=True);return out


def evaluate(torch,m,p,mode,diagnostics=True,depths=DEPTHS):
    from torch.nn import functional as F
    m.eval();out={};n=len(p['q1']);need(n%4==0 and BATCH%4==0,'factorial batches')
    with torch.no_grad():
        for h in depths:
            interventions=['full']+(['swap_forecast','swap_observation_signal','no_forecast','swap_cell','no_first_commit','blind','no_transition','oracle_forecast','forced_route','forced_first']+(['oracle_discrepancy'] if mode in ('SCALAR','ENROLL_ONLY') else []) if diagnostics and h in (2,16) else [])
            stats={k:{'decision':0,'path':0,'answer':0,'joint':0,'both_pair_answers':0,'all_factorial_answers':0,'opposite_answer':0,'opposite_decision':0,'nll_sum':0.,'confirmed_answer':0,'violated_answer':0,'forecast_correct_joint':0,'candidate_selected':0,'candidate_margin_sum':0.,'candidate_margin_positive':0,'suffix_path':0} for k in interventions};fc=fp=0;scalar_diag={'confirmed_n':0,'violated_n':0,'confirmed_sum':0.,'violated_sum':0.,'separated_at_half':0};max_forecast_swap_latent=0.;max_blind_diff=0.;start=time.perf_counter()
            for i in range(0,n,BATCH):
                ids=torch.arange(i,min(i+BATCH,n));rev=torch.arange(len(ids))^1;rev_obs=torch.arange(len(ids))^2
                s,base,y1,a1=stage1(torch,m,p,ids);f=s.expected_observation;q=p['q2'][ids];obs=q[:,-1];target=p['answer2'][ids,h-1];path=p['path2'][ids,:h];conf=p['confirmed'][ids];correct_forecast=y1.argmax(-1)==p['answer1'][ids,-1]
                fc+=int(correct_forecast.sum());fp+=int((a1.argmax(-1)==p['path1'][ids]).all(-1).sum())
                need(torch.equal(q[::2],q[1::2]) and torch.equal(base[::2],base[1::2]),'paired initial state and observation')
                need(all(torch.equal(t[::2],t[1::2]) for t in s.cells[:-1]+[t for t in s.tails if t is not None]),'prior non-top state mismatch')
                bank=bank2(torch,m,p,ids);need(all(torch.equal(t[::2],t[1::2]) for t in bank),'paired evidence encoding')
                # Measure learned scalar distance independently of the chosen arm.
                e=F.normalize(f,dim=-1,eps=1e-6);o=F.normalize(m.embed(obs),dim=-1,eps=1e-6);dist=(o-e).square().sum(-1)*.5
                scalar_diag['confirmed_n']+=int(conf.sum());scalar_diag['violated_n']+=int((~conf).sum());scalar_diag['confirmed_sum']+=float(dist[conf].sum());scalar_diag['violated_sum']+=float(dist[~conf].sum());scalar_diag['separated_at_half']+=int(((dist<.5)==conf).sum())
                common=fork(m,s);z=observe(m,common,q);z_snapshot=z.clone();cell_snapshot=common.cells[-1].clone();baseline=None
                for intervention in interventions:
                    t=fork(m,common);zz=z;ff=f;oo=obs;mm=mode;dp=None;od=None
                    if intervention=='swap_forecast':ff=f[rev]
                    elif intervention=='swap_observation_signal':oo=obs[rev_obs]
                    elif intervention=='no_forecast':mm='CELL'
                    elif intervention=='oracle_forecast':ff=m.embed(p['answer1'][ids,-1])
                    elif intervention=='oracle_discrepancy':od=(~conf).to(z.dtype)
                    elif intervention=='forced_route':dp=path
                    elif intervention in ('swap_cell','no_first_commit','blind'):
                        t=fork(m,s);t.cells[-1]=s.cells[-1][rev] if intervention=='swap_cell' else base;zz=observe(m,t,q)
                        if intervention=='blind':mm='CELL'
                    y,a=stage2(m,zz,t,bank,h,mm,ff,oo,transition=intervention!='no_transition',diagnostic_path=dp,oracle_discrepancy=od,diagnostic_first=path[:,0] if intervention=='forced_first' else None);yp=y.argmax(-1);ap=a.argmax(-1);c=yp==target;d=(ap==path).all(-1);decision=ap[:,0]==path[:,0];r=stats[intervention]
                    r['decision']+=int(decision.sum());r['path']+=int(d.sum());r['suffix_path']+=int((ap[:,1:]==path[:,1:]).all(-1).sum());r['answer']+=int(c.sum());r['joint']+=int((c&d).sum());r['both_pair_answers']+=int((c[::2]&c[1::2]).sum());r['all_factorial_answers']+=int(c.reshape(-1,4).all(-1).sum());r['opposite_answer']+=int((yp==target[rev]).sum());r['opposite_decision']+=int((ap[:,0]==path[rev,0]).sum());r['nll_sum']+=float(F.cross_entropy(y,target,reduction='sum'));r['confirmed_answer']+=int((c&conf).sum());r['violated_answer']+=int((c&~conf).sum());r['forecast_correct_joint']+=int((c&d&correct_forecast).sum());r['candidate_selected']+=int((decision|(ap[:,0]==path[rev,0])).sum());margin=a[:,0].gather(1,path[:,0,None]).squeeze(1)-a[:,0].gather(1,path[rev,0,None]).squeeze(1);r['candidate_margin_sum']+=float(margin.sum());r['candidate_margin_positive']+=int((margin>0).sum())
                    if intervention=='full':baseline=(y,a)
                    if intervention=='blind':
                        max_blind_diff=max(max_blind_diff,float((y[::2]-y[1::2]).abs().max()),float((a[::2]-a[1::2]).abs().max()));need(torch.allclose(y[::2],y[1::2],atol=2e-5,rtol=2e-5) and torch.allclose(a[::2],a[1::2],atol=2e-5,rtol=2e-5),'blind sees prior context')
                    if intervention in ('swap_forecast','swap_observation_signal'):
                        need(zz is z and torch.equal(z,z_snapshot) and torch.equal(t.cells[-1],cell_snapshot),'signal-only intervention changed latent/cell')
                        max_forecast_swap_latent=max(max_forecast_swap_latent,float((zz-z_snapshot).abs().max()))
                        if mode=='CELL' or (mode=='FORECAST' and intervention=='swap_observation_signal'):need(torch.equal(y,baseline[0]) and torch.equal(a,baseline[1]),'inactive signal affects prediction')
            for r in stats.values():r['mean_nll']=r.pop('nll_sum')/n;r['candidate_mean_margin']=r.pop('candidate_margin_sum')/n;r['cases']=n
            out[str(h)]={'forecast_correct':fc,'first_path_correct':fp,'cases':n,'modes':stats,'signal_swap_max_latent_difference':max_forecast_swap_latent,'blind_max_absolute_difference':max_blind_diff,'wall_s':time.perf_counter()-start,'distance':scalar_diag}
    return out

