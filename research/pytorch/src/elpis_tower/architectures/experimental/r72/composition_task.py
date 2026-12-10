"""New held-out composition witness. No training on composed examples."""
import random,hashlib,json

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def population(torch,R,n,seed,style,long,seen_resume,seen_cont):
    from elpis_tower.components.harp import Index
    from elpis_tower.components.exact_selection import gather_pages
    p=R.population(torch,n,seed,style,seen_resume)
    rng=random.Random(seed+1);pages=[];valid=[];targets=[];paths=[];lengths=[];ident=[]
    for i in range(0,n,2):
        a,b=[int(x)-65 for x in p['answer1'][i:i+2,1]];need(a!=b,'distinct first outcomes')
        # Shared second graph: both starts lead to the SAME termination marker at distinct distances.
        while True:
            chain=[a,b]+rng.sample([j for j in range(8) if j not in (a,b)],6)
            if rng.randrange(2):chain[:2]=chain[:2][::-1]
            mid=rng.sample(range(8,16),8);order=rng.sample(range(16),16);dest=[0]*16
            for k,j in enumerate(chain):dest[j]=mid[k];dest[mid[k]]=chain[(k+1)%8]
            if tuple(dest) not in seen_cont:seen_cont.add(tuple(dest));break
        stop=rng.choice((6,7) if long else (2,3,4));payload=[rng.randrange(48,52) for _ in range(16)]
        # Require distinct first emitted bytes; no target or address passed to ordinary inference.
        payload[mid[1]]=48+(payload[mid[0]]-48+rng.randrange(1,4))%4;payload[mid[stop]]=33
        def record(j):
            pre=b'REL: '+bytes([65+j])+(b' leads to ' if style==0 else b' connects ')
            return pre.ljust(26,b' ')+b'='+bytes([payload[j]])+b'  >'+bytes([65+dest[j]])
        raw=torch.tensor(list(b''.join(record(j) for j in order)),dtype=torch.long)[None,:]
        q=p['active'][i];idx=Index(raw,1048576);ids,_=idx.select(q[None,:],torch.empty((1,0),dtype=torch.long),eligible_end=512,ranked=False)
        need(torch.equal(ids,torch.arange(16)*32),'complete HARP topic retrieval');pg,va=gather_pages(ids,512,lambda pos:raw[0,pos]);need(torch.equal(pg[:,2:].flatten(),raw[0]),'exact page bytes')
        for start in (a,b):
            at=chain.index(start);L=stop-at;need(L in (range(5,8) if long else range(1,5)),'length admission')
            # Diagnostic route labels extend around the cycle past EOS, so forced routing cannot encode gold stopping time.
            pp=[];yy=[]
            for k in range(10):
                j=(at+k)%8;pp.append([order.index(chain[j]),order.index(mid[j])]);yy.append(257 if payload[mid[j]]==33 else payload[mid[j]])
            pages.append(pg);valid.append(va);targets.append(torch.tensor(yy));paths.append(torch.tensor(pp));lengths.append(L);ident.append((dest,payload,order,start,L,style))
    p.update(pages=torch.stack(pages),valid=torch.stack(valid),target=torch.stack(targets),path=torch.stack(paths),length=torch.tensor(lengths))
    for k in ('active','pages','valid'):need(torch.equal(p[k][::2],p[k][1::2]),'common input '+k)
    need(bool((p['target'][::2,0]!=p['target'][1::2,0]).all()),'distinct first payload');need(bool((p['length'][::2]!=p['length'][1::2]).all()),'distinct termination length')
    p['composition_digest']=hashlib.sha256(json.dumps([p['identities'],ident],separators=(',',':')).encode()).hexdigest()
    return p

def evaluate(torch,m,p,R,D,mode):
    m.eval();rows=[];n=len(p['active']);first_correct=first_path=initial_native=initial_opposite=0
    with torch.no_grad():
        for off in range(0,n,16):
            ids=torch.arange(off,min(off+16,n));rev=torch.arange(len(ids))^1
            # Compute the common query once per pair, then fork exact sequence state.
            q=p['active'][ids[::2]];shared=m.new_state(len(q));z0=m.encode(q,shared)[:,-1];z=z0.repeat_interleave(2,0);s=D.fork_state(m,shared,torch.arange(len(q)).repeat_interleave(2));base=s.cells[-1]
            y,a,c=m.reason(z,s,m.enroll(p['pages1'][ids],p['valid1'][ids]),2,write=True,feedback=True,commit=mode not in ('no_first_commit','blind'))
            first_correct+=int((y.argmax(-1)==p['answer1'][ids,1]).sum());first_path+=int((a.argmax(-1)==p['path1'][ids]).all(-1).sum())
            need(torch.equal(z[::2],z[1::2]),'paired query latent');need(torch.equal(base[::2],base[1::2]),'paired precommit state');need(all(torch.equal(t[::2],t[1::2]) for t in s.cells[:-1]+[t for t in s.tails if t is not None]),'paired external state')
            if mode=='swap_cell':s.cells[-1]=s.cells[-1][rev]
            if mode=='direct_query':
                # Explicit oracle endpoint control: fresh query; not autonomous.
                q=p['active'][ids].clone();q[:,-1]=p['answer1'][ids,1];s=m.new_state(len(ids));z=m.encode(q,s)[:,-1]
            bank=tuple(t.repeat_interleave(2,0) for t in m.enroll(p['pages'][ids[::2]],p['valid'][ids[::2]]));need(all(torch.equal(t[::2],t[1::2]) for t in bank),'paired enrolled bank')
            live=torch.arange(len(ids));seq=[[] for _ in ids];route=[[] for _ in ids]
            for t in range(10):
                labels=p['path'][ids[live],t];pos=s.position;tails=tuple(s.tails);lower=tuple(s.cells[:-1]);old=s.cells[-1]
                y,a,c,addr=m.reason(z,s,bank,2,write=True,feedback=mode!='blind',transition=mode!='no_transition',commit=True,enroll_state=((t==0 and mode not in ('blind','direct_query')) or mode=='no_carry'),carry_address=s.relational_address if mode!='no_carry' else None,return_address=True,diagnostic_first=labels[:,0] if t==0 and mode=='forced_first' else None,diagnostic_path=labels if mode=='forced_route' else None)
                need(s.position==pos and all(x is y for x,y in zip(tails,s.tails)) and all(x is y for x,y in zip(lower,s.cells[:-1])) and s.cells[-1] is c,'internal position/commit contract')
                if mode!='no_carry':s.relational_address=addr
                ap=a.argmax(-1);pred=y.argmax(-1)
                if t==0:
                    initial_native+=int((ap[:,0]==labels[:,0]).sum());initial_opposite+=int((ap[:,0]==labels[rev,0]).sum())
                    if mode=='blind':need(torch.allclose(y[::2],y[1::2],atol=2e-6,rtol=1e-5) and torch.allclose(a[::2],a[1::2],atol=2e-6,rtol=1e-5),'blind sees state')
                for j,k in enumerate(live.tolist()):seq[k].append(int(pred[j]));route[k].append(ap[j].tolist())
                keep=(pred!=257).nonzero().flatten()
                if not len(keep) or t==9:break
                s=D.fork_state(m,s,keep);bank=tuple(v[keep] for v in bank);live=live[keep];z=m.encode(pred[keep,None],s)[:,-1]
            for j,k in enumerate(ids.tolist()):
                L=int(p['length'][k]);opp=k^1;O=int(p['length'][opp]);got=seq[j];target=p['target'][k,:L+1].tolist();other=p['target'][opp,:O+1].tolist();terminal=got[-1]==257
                rows.append(dict(exact=got==target,opposite_exact=got==other,eos=terminal,correct_length=terminal and len(got)==L+1,first_payload=got[0]==target[0],native_score_path=route[j]==p['path'][k,:L+1].tolist(),early_eos=terminal and len(got)<L+1,late_eos=terminal and len(got)>L+1,no_eos=not terminal))
    return {'cases':n,'first_answer':first_correct,'first_path':first_path,'native_initial_address':initial_native,'opposite_initial_address':initial_opposite,**{k:sum(r[k] for r in rows) for k in rows[0]},'both_pair_exact':sum(a['exact'] and b['exact'] for a,b in zip(rows[::2],rows[1::2])),'both_pair_opposite_exact':sum(a['opposite_exact'] and b['opposite_exact'] for a,b in zip(rows[::2],rows[1::2]))}
