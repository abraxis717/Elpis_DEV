"""Diagnostic task functions extracted unchanged from R65B; not production runtime."""
import hashlib,json,time
BATCH=16

def need(ok,msg):
    if not ok:raise RuntimeError(msg)


def population(torch,n,seed,style,seen):
    import random
    from elpis_tower.components.harp import Index
    from elpis_tower.components.exact_selection import gather_pages
    need(n%2==0,'paired population');rng=random.Random(seed);rows=[];ident=[]
    def bank(graph,order,query):
        def record(a):return (b'REL: '+bytes([65+a])+(b' leads to ' if style==0 else b' connects with ')).ljust(30,b' ')+b'>'+bytes([65+graph[a]])
        raw=torch.tensor(list(b''.join(record(a) for a in order)),dtype=torch.long)[None,:];need(raw.shape==(1,256),'record geometry')
        index=Index(raw,1048576);ids,_=index.select(query[None,:],torch.empty((1,0),dtype=torch.long),eligible_end=256,ranked=False)
        need(torch.equal(ids,torch.arange(8)*32),'complete topic retrieval');p,m=gather_pages(ids,256,lambda pos:raw[0,pos]);need(torch.equal(p[:,2:].flatten(),raw[0]),'exact evidence payload');return p,m
    def trajectory(graph,order,start,depth):
        path=[];answers=[]
        for _ in range(depth):path.append(order.index(start));start=graph[start];answers.append(65+start)
        return path,answers
    while len(rows)<n:
        start=rng.randrange(8);ga=tuple(rng.randrange(8) for _ in range(8));gb=tuple(rng.randrange(8) for _ in range(8));gc=tuple(rng.sample(range(8),8))
        if len({ga,gb,gc})!=3 or any(g in seen for g in (ga,gb,gc)):continue
        # All first-depth counterfactuals differ; second graph is bijective, so distinctions persist at every second depth.
        if ga[start]==gb[start] or ga[ga[start]]==gb[gb[start]]:continue
        seen.update((ga,gb,gc));o1=rng.sample(range(8),8);o2=rng.sample(range(8),8)
        q=torch.tensor(list((b'REL: follow ' if style==0 else b'REL: trace  ')+bytes([65+start])),dtype=torch.long)
        p2,m2=bank(gc,o2,q)
        for g in (ga,gb):
            p1,m1=bank(g,o1,q);a,b=trajectory(g,o1,start,2);c,d=zip(*(trajectory(gc,o2,end-65,16) for end in b))
            rows.append((q,p1,m1,p2,m2,torch.tensor(a),torch.tensor(b),torch.tensor(c),torch.tensor(d)));ident.append((g,gc,start,o1,o2))
    out=dict(zip(('active','pages1','valid1','pages2','valid2','path1','answer1','path2','answer2'),map(torch.stack,zip(*rows))))
    for k in ('active','pages2','valid2'):need(torch.equal(out[k][::2],out[k][1::2]),'counterfactual common input '+k)
    need(bool((out['answer2'][::2]!=out['answer2'][1::2]).all()),'counterfactual distinct answer')
    out['identities']=ident;return out


def digest_population(p):
    return hashlib.sha256(json.dumps(p['identities'],separators=(',',':')).encode()).hexdigest()


def digest_model(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fork_state(m,s):
    t=m.new_state(s.batch);t.cells=list(s.cells);t.tails=list(s.tails);t.position=s.position;return t


def prepare(torch,m,p,ids,h1,*,commit=True,aux=False):
    x,pg,mask=(p[k][ids] for k in ('active','pages1','valid1'));s=m.new_state(len(x));z=m.encode(x,s)[:,-1];base=s.cells[-1];pos=s.position;tails=tuple(s.tails);lower=tuple(s.cells[:-1])
    y1,a1,c=m.reason(z,s,m.enroll(pg,mask),h1,write=True,feedback=True,commit=commit)
    need(s.position==pos and all(a is b for a,b in zip(tails,s.tails)) and all(a is b for a,b in zip(lower,s.cells[:-1])),'stage1 external state mutation')
    need(s.cells[-1] is (c if commit else base),'stage1 commit identity')
    yn=None
    if aux:
        t=fork_state(m,s);yn=m.readout(m.encode(torch.full((len(x),1),ord('?'),dtype=torch.long),t)[:,-1]);need(s.position==pos,'aux branch mutated state')
    # No first bank or first output passed into second reasoning. The pre-reasoning z is reused, not updated.
    return z,s,y1,a1,yn,base


def resume(m,z,s,bank,h2,*,enroll,feedback,transition=True,write=True):
    c=s.cells[-1];pos=s.position;tails=tuple(s.tails);y,a,_=m.reason(z,s,bank,h2,write=write,feedback=feedback,transition=transition,commit=False,enroll_state=enroll)
    need(s.cells[-1] is c and s.position==pos and all(a is b for a,b in zip(tails,s.tails)),'uncommitted second phase changed state');return y,a


def batch(torch,m,p,ids,h1,h2,enabled,aux=True,second_write=True):
    z,s,y1,a1,yn,_=prepare(torch,m,p,ids,h1,aux=aux);bank=m.enroll(p['pages2'][ids],p['valid2'][ids]);y2,a2=resume(m,z,s,bank,h2,enroll=enabled,feedback=enabled,write=second_write);return y1,a1,yn,y2,a2


def objective(torch,m,p,ids,h1,h2,enabled):
    from torch.nn import functional as F
    y1,a1,yn,y2,a2=batch(torch,m,p,ids,h1,h2,enabled);t1=p['answer1'][ids,h1-1];t2=p['answer2'][ids,h1-1,h2-1]
    return F.cross_entropy(y1,t1)+.5*F.cross_entropy(a1.flatten(0,1),p['path1'][ids,:h1].flatten())+.25*F.cross_entropy(yn,t1)+F.cross_entropy(y2,t2)+.5*F.cross_entropy(a2.flatten(0,1),p['path2'][ids,h1-1,:h2].flatten())


def gradient_check(torch,m,p):
    from torch.nn import functional as F
    ids=torch.arange(8);_,_,_,y,a=batch(torch,m,p,ids,2,2,True,aux=False,second_write=False);loss=F.cross_entropy(y,p['answer2'][ids,1,1])+.5*F.cross_entropy(a.flatten(0,1),p['path2'][ids,1,:2].flatten());loss.backward();out={}
    for name in ('embed','blocks','page_down','page_net','bridge','read_key','cell_to_q','write_key','write_value','write_gate'):
        grads=[v.grad for k,v in m.named_parameters() if (k==name or k.startswith(name+'.')) and v.grad is not None];need(grads and all(bool(torch.isfinite(g).all()) for g in grads),'gradient '+name);out[name]=sum(float(g.square().sum()) for g in grads)**.5;need(out[name]>0,'zero second-phase gradient '+name)
    m.zero_grad(set_to_none=True);return out


def evaluate(torch,m,p,enabled,depths=(1,2,4,8,16),diagnostic=True):
    from torch.nn import functional as F
    m.eval();out={};n=len(p['active']);need(n%2==0 and BATCH%2==0,'pair batch geometry')
    for h2 in depths:
        modes=['full']+(['swap','zero','no_first_commit','no_enrollment','no_hop_feedback','blind','no_transition','no_second_write'] if diagnostic else []);stats={k:{'path':0,'answer':0,'joint':0,'both_pair_answers':0,'opposite_answer':0,'opposite_path':0,'nll_sum':0.} for k in modes};first_path=first_answer=0;start=time.perf_counter();h1=2
        with torch.no_grad():
            for i in range(0,n,BATCH):
                ids=torch.arange(i,min(n,i+BATCH));rev=torch.arange(len(ids))^1;z,s,y1,a1,_,base=prepare(torch,m,p,ids,h1);need(torch.equal(z[::2],z[1::2]),'common latent mismatch');need(all(torch.equal(c[::2],c[1::2]) for c in s.cells[:-1]+[t for t in s.tails if t is not None]),'non-top state mismatch');need(torch.equal(base[::2],base[1::2]),'precommit cell mismatch')
                first_path+=int((a1.argmax(-1)==p['path1'][ids,:h1]).all(-1).sum());first_answer+=int((y1.argmax(-1)==p['answer1'][ids,h1-1]).sum());bank=m.enroll(p['pages2'][ids],p['valid2'][ids]);need(all(torch.equal(a[::2],a[1::2]) for a in bank),'second bank mismatch');target=p['answer2'][ids,h1-1,h2-1];path=p['path2'][ids,h1-1,:h2]
                for mode in modes:
                    t=fork_state(m,s)
                    if mode=='swap':t.cells[-1]=s.cells[-1][rev]
                    elif mode=='zero':t.cells[-1]=torch.zeros_like(s.cells[-1])
                    elif mode=='no_first_commit':t.cells[-1]=base
                    y,a=resume(m,z,t,bank,h2,enroll=enabled and mode not in ('no_enrollment','blind'),feedback=enabled and mode not in ('no_hop_feedback','blind'),transition=mode!='no_transition',write=mode!='no_second_write');yp=y.argmax(-1);ap=a.argmax(-1);c=yp==target;d=(ap==path).all(-1);r=stats[mode];r['path']+=int(d.sum());r['answer']+=int(c.sum());r['joint']+=int((c&d).sum());r['both_pair_answers']+=int((c[::2]&c[1::2]).sum());r['opposite_answer']+=int((yp==target[rev]).sum());r['opposite_path']+=int((ap==path[rev]).all(-1).sum());r['nll_sum']+=float(F.cross_entropy(y,target,reduction='sum'))
                    if mode=='blind' or not enabled:need(torch.equal(y[::2],y[1::2]) and torch.equal(a[::2],a[1::2]),'blind control sees context')
        for r in stats.values():r['mean_nll']=r.pop('nll_sum')/n;r['cases']=n
        out[str(h2)]={'first_depth':h1,'first_path':first_path,'first_answer':first_answer,'modes':stats,'wall_s':time.perf_counter()-start}
    return out

