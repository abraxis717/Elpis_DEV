"""Diagnostic task functions extracted unchanged from R65D; not production runtime."""
import hashlib,json,time
BATCH=8;EOS=257;PAD=258;CAP=10

def need(ok,msg):
    if not ok:raise RuntimeError(msg)


def population(torch,n,seed,style,kind,seen):
    import random
    from elpis_tower.components.harp import Index
    from elpis_tower.components.exact_selection import gather_pages
    need(n%2==0,'paired population');rng=random.Random(seed);rows=[];ident=[]
    def bank(dest,payload,order,q):
        def record(a):
            pre=b'REL: '+bytes([65+a])+(b' leads to ' if style==0 else b' connects ')
            return pre.ljust(26,b' ')+b'='+bytes([payload[a]])+b'  >'+bytes([65+dest[a]])
        raw=torch.tensor(list(b''.join(record(a) for a in order)),dtype=torch.long)[None,:];need(raw.shape==(1,512),'record geometry')
        idx=Index(raw,1048576);ids,_=idx.select(q[None,:],torch.empty((1,0),dtype=torch.long),eligible_end=512,ranked=False)
        need(torch.equal(ids,torch.arange(16)*32),'complete topic retrieval');p,m=gather_pages(ids,512,lambda pos:raw[0,pos]);need(torch.equal(p[:,2:].flatten(),raw[0]),'exact evidence payload');return p,m
    while len(rows)<n:
        chain=rng.sample(range(8),8);mid=rng.sample(range(8,16),8);order=rng.sample(range(16),16)
        dest=[0]*16;payload=[rng.randrange(48,52) for _ in range(16)]
        for i,a in enumerate(chain):dest[a]=mid[i];dest[mid[i]]=chain[(i+1)%8]
        key=tuple(dest)
        if key in seen:continue
        seen.add(key)
        if kind=='train':lengths=sorted(rng.sample(range(1,5),2))
        elif kind=='long':lengths=sorted(rng.sample(range(5,8),2))
        elif kind=='mixed':lengths=[rng.randrange(1,5),rng.randrange(5,8)]
        else:raise ValueError(kind)
        q=torch.tensor(list((b'REL: follow ' if style==0 else b'REL: trace  ')+bytes([65+chain[0]])),dtype=torch.long)
        for L in lengths:
            vals=payload.copy();vals[mid[L]]=ord('!');p,m=bank(dest,vals,order,q)
            targets=torch.full((8,),PAD,dtype=torch.long);paths=torch.full((8,2),-100,dtype=torch.long)
            for i in range(L+1):
                paths[i]=torch.tensor([order.index(chain[i]),order.index(mid[i])]);targets[i]=EOS if i==L else vals[mid[i]]
            rows.append((q,p,m,targets,paths,torch.tensor(L)));ident.append((dest,vals,order,chain[0],L,style))
    out=dict(zip(('active','pages','valid','target','path','length'),map(torch.stack,zip(*rows))));out['identities']=ident
    for i in range(0,n,2):
        a,b=out['length'][i:i+2].tolist();need(a<b and torch.equal(out['active'][i],out['active'][i+1]),'pair order/query')
        need(torch.equal(out['target'][i,:a],out['target'][i+1,:a]) and out['target'][i,a]==EOS and out['target'][i+1,a]!=EOS,'pair terminal distinction')
        need(torch.equal(out['path'][i,:a+1],out['path'][i+1,:a+1]),'pair same trajectory')
        need(int((out['pages'][i]!=out['pages'][i+1]).sum())==2,'pair byte isolation')
    return out


def digest_population(p):return hashlib.sha256(json.dumps(p['identities'],separators=(',',':')).encode()).hexdigest()


def digest_model(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fork_state(m,s,ids=None):
    t=m.new_state(s.batch if ids is None else len(ids));t.cells=[c if ids is None else c[ids] for c in s.cells];t.tails=[v if ids is None or v is None else v[ids] for v in s.tails];t.position=s.position
    for name in ('relational_address','query_anchor'):
        v=getattr(s,name);setattr(t,name,v if ids is None or v is None else v[ids])
    return t


def step(m,z,s,bank,first,commit,*,enroll=True,feedback=True,write=True,transition=True,carry=True,anchor=True,diagnostic_path=None):
    pos=s.position;tails=tuple(s.tails);lower=tuple(s.cells[:-1]);old=s.cells[-1]
    mode=m.continuity_mode
    if first:
        need(s.relational_address is None and s.query_anchor is None,'fresh reasoning context')
        if mode=='CARRY_ANCHOR' and anchor:s.query_anchor=z
    use_carry=mode!='COMMIT' and carry
    use_anchor=mode=='CARRY_ANCHOR' and anchor
    y,a,c,next_a=m.reason(z,s,bank,2,write=write,feedback=feedback,transition=transition,commit=commit,enroll_state=(not first and enroll and (not use_carry or s.relational_address is None)),carry_address=s.relational_address if use_carry else None,query_anchor=s.query_anchor if use_anchor else None,return_address=True,diagnostic_path=diagnostic_path)
    if use_carry:s.relational_address=next_a
    need((s.relational_address is None or s.relational_address.shape==(s.batch,m.rank)) and (s.query_anchor is None or s.query_anchor.shape==(s.batch,m.g.dim)),'bounded reasoning context')
    need(s.position==pos and all(x is y for x,y in zip(tails,s.tails)) and all(x is y for x,y in zip(lower,s.cells[:-1])),'inner hop mutated external state')
    need(s.cells[-1] is (c if write and commit else old),'commit identity');return y,a


def objective(torch,m,p,ids,commit,gradcheck=False):
    from torch.nn import functional as F
    L=int(p['length'][ids[0]]);need(bool((p['length'][ids]==L).all()),'uniform teacher batch')
    s=m.new_state(len(ids));z=m.encode(p['active'][ids],s)[:,-1];bank=m.enroll(p['pages'][ids],p['valid'][ids]);loss=0.
    for i in range(L+1):
        y,a=step(m,z,s,bank,i==0,commit,write=(not gradcheck or i==0))
        target=p['target'][ids,i];label=p['path'][ids,i]
        v=F.cross_entropy(y,target)+.5*F.cross_entropy(a.flatten(0,1),label.flatten())
        if not gradcheck or i==L:loss=loss+v
        if i<L:z=m.encode(target[:,None],s)[:,-1]
    return loss/(1 if gradcheck else L+1)


def gradient_check(torch,m,p):
    ids=(p['length']==2).nonzero().flatten()[:4];need(len(ids)>0,'gradient cohort')
    loss=objective(torch,m,p,ids,True,True);loss.backward();out={}
    for name in ('embed','blocks','page_net','bridge','cell_to_q','write_key','write_value','write_gate'):
        gs=[v.grad for k,v in m.named_parameters() if (k==name or k.startswith(name+'.')) and v.grad is not None];need(gs and all(bool(torch.isfinite(g).all()) for g in gs),'gradient '+name);out[name]=sum(float(g.square().sum()) for g in gs)**.5;need(out[name]>0,'zero late gradient '+name)
    m.zero_grad(set_to_none=True);return out


def evaluate(torch,m,p,commit,mode='full'):
    n=len(p['active']);out=[];m.eval();start=time.perf_counter()
    with torch.no_grad():
        for off in range(0,n,BATCH):
            ids=torch.arange(off,min(off+BATCH,n));s=m.new_state(len(ids));z=m.encode(p['active'][ids],s)[:,-1];bank=m.enroll(p['pages'][ids],p['valid'][ids]);live=torch.arange(len(ids));seq=[[] for _ in ids];paths=[[] for _ in ids]
            for i in range(CAP):
                y,a=step(m,z,s,bank,i==0,commit and mode!='no_commit',enroll=mode!='no_enrollment',feedback=mode!='no_feedback',write=mode!='no_write',transition=mode!='no_transition',carry=mode!='no_carry',anchor=mode!='no_anchor');pred=y.argmax(-1);ap=a.argmax(-1)
                for j,k in enumerate(live.tolist()):seq[k].append(int(pred[j]));paths[k].append(ap[j].tolist())
                keep=(pred!=EOS).nonzero().flatten()
                if not len(keep) or i+1==CAP:break
                s=fork_state(m,s,keep);bank=tuple(v[keep] for v in bank);live=live[keep];z=m.encode(pred[keep,None],s)[:,-1]
            for j,idx in enumerate(ids.tolist()):
                L=int(p['length'][idx]);target=p['target'][idx,:L+1].tolist();got=seq[j];terminal=got[-1]==EOS;P=p['path'][idx,:L+1].tolist();out.append((L,got==target,terminal,len(got)-int(terminal),got[:L]==target[:L],paths[j]==P))
    stats={}
    for L in sorted({v[0] for v in out}):
        rr=[v for v in out if v[0]==L];stats[str(L)]={'cases':len(rr),'exact':sum(v[1] for v in rr),'eos':sum(v[2] for v in rr),'correct_length':sum(v[2] and v[3]==L for v in rr),'early_eos':sum(v[2] and v[3]<L for v in rr),'late_eos':sum(v[2] and v[3]>L for v in rr),'no_eos':sum(not v[2] for v in rr),'payload_prefix':sum(v[4] for v in rr),'path':sum(v[5] for v in rr)}
    return {'by_length':stats,'both_pair_exact':sum(a[1] and b[1] for a,b in zip(out[::2],out[1::2])),'wall_s':time.perf_counter()-start}


def teacher_metrics(torch,m,p,commit,oracle=False):
    m.eval();stats={};positions={}
    with torch.no_grad():
        for L in sorted(set(p['length'].tolist())):
            pool=(p['length']==L).nonzero().flatten();r={k:0 for k in ('cases','payload_correct','payload_count','eos_correct','early_eos','path_correct','path_count','exact_teacher')};r['cases']=len(pool)
            for i in range(0,len(pool),BATCH):
                ids=pool[i:i+BATCH];state=m.new_state(len(ids));z=m.encode(p['active'][ids],state)[:,-1];bank=m.enroll(p['pages'][ids],p['valid'][ids]);allok=torch.ones(len(ids),dtype=torch.bool)
                for t in range(L+1):
                    y,a=step(m,z,state,bank,t==0,commit,diagnostic_path=p['path'][ids,t] if oracle else None);target=p['target'][ids,t];pred=y.argmax(-1);ok=pred==target;path=(a.argmax(-1)==p['path'][ids,t]).all(-1);allok &= ok;r['path_correct']+=int(path.sum());r['path_count']+=len(ids)
                    q=positions.setdefault(str(t),{'payload_correct':0,'payload_count':0,'eos_correct':0,'eos_count':0,'premature_eos':0,'path_correct':0,'path_count':0})
                    q['path_correct']+=int(path.sum());q['path_count']+=len(ids)
                    if t<L:
                        r['payload_correct']+=int(ok.sum());r['payload_count']+=len(ids);r['early_eos']+=int((pred==EOS).sum());q['payload_correct']+=int(ok.sum());q['payload_count']+=len(ids);q['premature_eos']+=int((pred==EOS).sum());z=m.encode(target[:,None],state)[:,-1]
                    else:r['eos_correct']+=int(ok.sum());q['eos_correct']+=int(ok.sum());q['eos_count']+=len(ids)
                r['exact_teacher']+=int(allok.sum())
            stats[str(L)]=r
    return {'by_length':stats,'by_position':positions}


def terminal_probe(torch,m,p,commit):
    # Equal emitted history; hold each row's state fixed, swap only its bank.
    r={k:0 for k in ('pairs','early_eos','late_payload','early_swap_payload','late_swap_eos','both_native','both_swap')};m.eval()
    with torch.no_grad():
        for i in range(0,len(p['active']),2):
            ids=torch.arange(i,i+2);L=int(p['length'][i]);s=m.new_state(2);z=m.encode(p['active'][ids],s)[:,-1];bank=m.enroll(p['pages'][ids],p['valid'][ids]);sw=tuple(v.flip(0) for v in bank)
            for t in range(L):
                step(m,z,s,bank,t==0,commit);x=p['target'][ids,t];need(x[0]==x[1],'teacher history mismatch');z=m.encode(x[:,None],s)[:,-1]
            a,_=step(m,z,fork_state(m,s),bank,False,commit);b,_=step(m,z,fork_state(m,s),sw,False,commit);late=int(p['target'][i+1,L]);a=a.argmax(-1).tolist();b=b.argmax(-1).tolist();r['pairs']+=1;r['early_eos']+=a[0]==EOS;r['late_payload']+=a[1]==late;r['early_swap_payload']+=b[0]==late;r['late_swap_eos']+=b[1]==EOS;r['both_native']+=a==[EOS,late];r['both_swap']+=b==[late,EOS]
    return r

