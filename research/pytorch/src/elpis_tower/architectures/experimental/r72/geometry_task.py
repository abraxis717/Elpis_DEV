"""Variable-width role binding pilot; task harness only."""
import hashlib,random
from .composition_task import need
TRAIN_TEMPLATES=('REL: follow {x}', 'REL: {x} is the start.', 'REL: start at {x}; follow.', 'REL: ignore {d}; start at {x}.', 'REL: start at {x}; ignore {d}.', 'REL: follow {x}, not {d}.', 'REL: not {d}; follow {x}.', 'REL: from {x}, follow.')
TEST_TEMPLATES={'base':'REL: follow {x}', 'suffix':'REL: follow {x} now.', 'prefix_entity':'REL: {x}, follow from here.', 'target_first':'REL: follow {x}; ignore {d}.', 'target_last':'REL: ignore {d}; follow {x}.', 'longer':'REL: start at {x}; then follow.'}

def variants(torch,p,template,seed,swap=False):
    from elpis_tower.components.harp import Index
    rng=random.Random(seed);rows=[];decoys=[];starts=[]
    for i in range(0,len(p['active']),2):
        x=int(p['active'][i,-1]);d=65+((x-65+rng.randrange(1,8))%8)
        q=template.format(x=chr(d if swap else x),d=chr(x if swap else d)).encode('ascii')
        need(len(q)<=32 and x!=d,'query width/distinct identities');rows.extend([list(q)]*2);decoys.extend([d]*2);starts.extend([x]*2)
    q=torch.tensor(rows,dtype=torch.long);need(torch.equal(q[::2],q[1::2]),'pair input isolation')
    for key in ('pages1','pages'):
        for i in range(len(q)):
            raw=p[key][i,:,2:].reshape(1,-1).contiguous();idx=Index(raw,1048576);ids,_=idx.select(q[i:i+1],torch.empty((1,0),dtype=torch.long),eligible_end=raw.shape[1],ranked=False)
            need(torch.equal(ids,torch.arange(raw.shape[1]//32)*32),'query changed candidate set')
    return {**p,'active':q,'decoy':torch.tensor(decoys),'start':torch.tensor(starts)}

def make(torch,R,C,seen_r,seen_c,ntrain,ntest):
    train=C.population(torch,R,ntrain,680111,0,False,seen_r,seen_c);test=C.population(torch,R,ntest,680112,0,True,seen_r,seen_c)
    need(bool((train['length']<=4).all()) and bool((test['length']>=5).all()),'length partition')
    training=[variants(torch,train,t,680113) for t in TRAIN_TEMPLATES];panels={k:variants(torch,test,t,680114) for k,t in TEST_TEMPLATES.items()};swaps={k:variants(torch,test,TEST_TEMPLATES[k],680114,True) for k in ('target_first','target_last')}
    need(set(TRAIN_TEMPLATES).intersection(TEST_TEMPLATES.values())=={TRAIN_TEMPLATES[0]},'template leakage')
    def digest(p):
        h=hashlib.sha256(p['composition_digest'].encode());h.update(p['active'].numpy().tobytes());h.update(p['decoy'].numpy().tobytes());return {'cases':len(p['active']),'query_bytes':p['active'].shape[1],'sha256':h.hexdigest()}
    return train,training,panels,swaps,{'train':[digest(p) for p in training],'test':{k:digest(v) for k,v in panels.items()},'role_swap':{k:digest(v) for k,v in swaps.items()}}

def role_test(torch,m,p,swapped,D):
    need(torch.equal(p['pages1'],swapped['pages1']) and torch.equal(p['decoy'],swapped['decoy']),'role swap evidence isolation')
    out=dict(cases=len(p['active']),distinct_endpoint_cases=0,native_path=0,swapped_path=0,both_paths=0,native_answer=0,swapped_answer=0,both_distinct_answers=0);m.eval()
    with torch.no_grad():
        for off in range(0,len(p['active']),16):
            ids=torch.arange(off,min(off+16,len(p['active'])));actual=[];target=[]
            for i in ids.tolist():
                g,_,start,order,_=p['identities'][i];d=int(p['decoy'][i])-65;need(start==int(p['start'][i])-65 and start!=d,'role identity contract')
                target.append(([order.index(start),order.index(g[start])],65+g[g[start]]));actual.append(([order.index(d),order.index(g[d])],65+g[g[d]]))
            pred=[];bank=m.enroll(p['pages1'][ids],p['valid1'][ids])
            for panel in (p,swapped):
                q=panel['active'][ids[::2]];s0=m.new_state(len(q));z=m.encode(q,s0)[:,-1];rep=torch.arange(len(q)).repeat_interleave(2);s=D.fork_state(m,s0,rep);y,a,_=m.reason(z[rep],s,bank,2,write=True,feedback=True,commit=True);pred.append((a.argmax(-1),y.argmax(-1)))
            t0=torch.tensor([v[0] for v in target]);t1=torch.tensor([v[0] for v in actual]);y0=torch.tensor([v[1] for v in target]);y1=torch.tensor([v[1] for v in actual]);a=(pred[0][0]==t0).all(-1);b=(pred[1][0]==t1).all(-1);c=pred[0][1]==y0;d=pred[1][1]==y1;distinct=y0!=y1
            for k,v in [('distinct_endpoint_cases',distinct),('native_path',a),('swapped_path',b),('both_paths',a&b),('native_answer',c),('swapped_answer',d),('both_distinct_answers',c&d&distinct)]:out[k]+=int(v.sum())
    return out
