import json,time,hashlib,random,math
from dataclasses import replace
from pathlib import Path
import torch
from backend import HARP,digest
from reentry import Request

def need(ok,msg):
    if not bool(ok):raise AssertionError(msg)
def req(h,z,serial=1,target=0,length=16,nodes=40,pages=2,ms=1000):return Request(serial,h.snapshot(),z,target,length,h.snapshot().watermark,nodes,pages,16,1024,ms)
def quant(a):
    a=sorted(a);return {k:round(a[min(len(a)-1,math.ceil(p*len(a))-1)],3) for k,p in [('p50_us',.5),('p95_us',.95),('p99_us',.99),('max_us',1)]}
def timed(f):
    t=time.perf_counter_ns();v=f();return v,(time.perf_counter_ns()-t)/1000

def fresh(capacity):
    torch.manual_seed(46021);return HARP(capacity).eval()
def gradient():
    h=fresh(128);h.train();g=torch.Generator().manual_seed(7);ids=torch.randint(256,(4,32),generator=g);m=torch.ones_like(ids,dtype=torch.bool);z=torch.randn(1,128,generator=g)
    leaf=h.encode_page(ids,m);p=h.compose(leaf[None],torch.ones(1,4,dtype=torch.bool));q=h.project_query(z);scores=torch.nn.functional.normalize(leaf,dim=-1)@q.T;loss=torch.nn.functional.cross_entropy(scores.T,torch.tensor([2]))+(.3*(p-q).square().mean())+h.encode_evidence(ids[:,:16]).square().mean();loss.backward();grad={n:float(p.grad.abs().max()) if p.grad is not None else 0. for n,p in h.named_parameters()};need(all(math.isfinite(x) and x>0 for x in grad.values()),'functional gradient coverage');return {'tensors':len(grad),'nonzero':sum(v>0 for v in grad.values()),'loss':float(loss.detach()),'scope':'functional training graph only; no optimizer step or trained quality'}

def checks():
    h=fresh(160);oracle=bytearray();origins=[];g=torch.Generator().manual_seed(19);counts=0;z=torch.randn(1,128,generator=g);rng=random.Random(18)
    def ck(ok,msg):
        nonlocal counts;need(ok,msg);counts+=1
    for step in range(90):
        old=h.snapshot();external=step==0 or step%7==0;n=rng.randint(1,160) if external else 1;x=torch.randint(256,(1,n),generator=g);v=(h.full_prefill(x) if step==0 else h.append_external(x) if external else h.append_committed(x));oracle.extend(x[0].tolist());origins.extend([v.revision if external else -1]*n)
        floor=max(0,((len(oracle)+31)//32-h.n)*32);ck(v.floor==floor and v.watermark==len(oracle),'view oracle');ck(v.revision==old.revision+int(external),'revision');ck(h.read_exact(v.watermark-1,v.watermark)[0]==bytes(oracle[-1:]),'tail');ck(h.read_exact(v.watermark,v.watermark+1) is None,'future');
        if floor:ck(h.read_exact(floor-1,floor) is None,'eviction')
        for a in range(floor,v.watermark,32):
            b=min(a+32,v.watermark);r=h.read_exact(a,b);ck(r is not None and r[0]==bytes(oracle[a:b]) and r[1].tolist()==origins[a:b],'payload origin oracle')
        # Recompute every live leaf and internal representation independently after each update.
        for i in range(h.n):
            tag=int(h.tags[i]);valid=bool(h.valid(0)[i]);ck(valid==(tag>=0 and floor//32<=tag<math.ceil(v.watermark/32)),'tag audit')
            if valid:
                a=tag*32;b=min(a+32,v.watermark);m=torch.arange(32)[None,:]<b-a;ids=torch.tensor([list(oracle[a:b])+[0]*(32-b+a)]);want=h.encode_page(ids,m).detach()[0];ck(torch.allclose(want,h.bank(0)[i],atol=2e-6,rtol=2e-6),'leaf audit')
                if b-a<32:ck(not bool(h.raw[i*32+b-a:(i+1)*32].any()) and not bool(h.source[i*32+b-a:(i+1)*32].any()),'inactive tail scrub')
        for l in range(1,len(h.level_names)):
            for i in range(len(h.bank(l))):
                c=torch.arange(i*4,min(i*4+4,len(h.bank(l-1))));m=h.valid(l-1)[c];ck(bool(h.valid(l)[i])==bool(m.any()),'parent validity')
                if m.any():
                    want=h.compose(torch.nn.functional.pad(h.bank(l-1)[c],(0,0,0,4-len(c)))[None],torch.nn.functional.pad(m,(0,4-len(c)))[None]).detach()[0];ck(torch.allclose(want,h.bank(l)[i],atol=3e-6,rtol=3e-6),'parent audit')
        before=[digest(t) for t in h.buffers()];q=req(h,z,target=-900);r=h.query(q);ck(r.status=='FOUND' and r.nodes<=40 and r.pages==1 and h.validate(v,r.evidence),'query/validate');e=r.evidence;ck(e.payload==bytes(oracle[e.start:e.end]),'query raw oracle');ck(h.query(replace(q,target=1000000)).evidence.start==e.start,'scripted target independence');ck(not h.validate(v,replace(e,digest='0'*64)),'tamper digest');ck(not h.validate(v,replace(e,source='fake')),'tamper source');ck(not h.validate(v,replace(e,code=e.code+1)),'tamper code');ck(h.query(replace(q,remaining_nodes=0)).status=='BUDGET','node budget');ck(h.query(replace(q,remaining_pages=0)).status=='BUDGET','page budget');ck(h.query(replace(q,remaining_ms=0)).status=='BUDGET','time budget');ck([digest(t) for t in h.buffers()]==before,'read-only tensors');ck(h.snapshot()==v,'read-only view');s=h.seal();ck(s.tail==0 and s.watermark==v.watermark and not h.validate(v,e),'seal stale view')
    return {'checks':counts,'stats':h.stats,'tensor_bytes':h.tensor_bytes(),'scope':'independent exact bytes, provenance, all live tree tensors, rollover, bounds and stale view'}

def capacity(w,cap=10485760):
    h=fresh(cap);g=torch.Generator().manual_seed(11);x=torch.randint(256,(1,cap),generator=g);v,pre=timed(lambda:h.full_prefill(x));need(v.watermark==cap and v.floor==0,'populated capacity');need(bool(h.valid(0).all()),'all live');need(torch.equal(h.raw,x[0].to(torch.uint8)),'raw audit');
    # Model weights only, never archive state. Load into a fresh small module to verify strict portability.
    if w:
        torch.save(h.state_dict(),Path(w)/'harp_init.pt');small=fresh(128);small.load_state_dict(torch.load(Path(w)/'harp_init.pt',weights_only=True),strict=True);need(all(torch.equal(t,small.state_dict()[k]) for k,t in h.state_dict().items()),'strict checkpoint')
    z=torch.randn(1,128,generator=g);qs=[];vs=[];aps=[];nds=[];maxpages=0;exact=0;last=0
    for i in range(80):
        q=req(h,z if i%2 else torch.randn(1,128,generator=g),serial=i+1,target=-1);r,us=timed(lambda:h.query(q));need(r.status=='FOUND','capacity query');qs.append(us);nds.append(r.nodes);maxpages=max(maxpages,r.pages);ok,us=timed(lambda:h.validate(q.view,r.evidence));need(ok,'capacity validation');vs.append(us);e=r.evidence;need(e.payload==bytes(x[0,e.start:e.end].tolist()) if e.end<=cap else h.read_exact(e.start,e.end)[0]==e.payload,'capacity payload');exact+=1
        before=h.stats['page_encodes'];b=torch.tensor([[i%256]]);v,us=timed(lambda:h.append_committed(b));aps.append(us);need(h.stats['page_encodes']==before+1,'incremental changed page only');need(h.read_exact(v.watermark-1,v.watermark)==(bytes([i%256]),torch.tensor([-1])),'committed tail');last=v.watermark
    # External append crossing partial page and new revision; no rebuild.
    a=torch.tensor([[2,3,4,5]]);v=h.append_external(a);need(h.read_exact(last,last+4)[0]==b'\x02\x03\x04\x05','external append');need(v.revision==2 and h.stats['full_prefill']==1,'no rebuild');need(h.read_exact(0,1) is None,'evicted address');
    return {'capacity_bytes':cap,'populated_bytes':cap,'parameters':sum(p.numel() for p in h.parameters()),'parameter_tensors':len(list(h.parameters())),'tensor_bytes':h.tensor_bytes(),'geometry':{n:{'shape':list(t.shape),'dtype':str(t.dtype)} for n,t in h.named_buffers()},'prefill_s':pre/1e6,'prefill_bytes_per_s':cap/(pre/1e6),'query':quant(qs),'validate':quant(vs),'append':quant(aps),'max_nodes':max(nds),'max_pages':maxpages,'exact_payloads':exact,'stats':h.stats,'final_view':vars(v),'scope':'actual HARP CPU; not 10MiB OODA neural ingress; initialized weights'}
