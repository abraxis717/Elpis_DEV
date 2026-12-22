"""Controlled carrier coexistence diagnostic; captured TBCC coordinates are offline only."""
import ast,ctypes as ct,json,hashlib,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import diagnostic as diag
from fresh import fresh_population,need,sha

# Execute only the exact, pinned definition closure; no historical training entrypoint/import side effects.
NAMES={'address_key','orthogonal_keys','bool_tree','dependencies','possible_mask','reference_mask','derived_address','TypedBank','BindingError','bind_query','render_request','resolve_name','NativeClock','NativeLane','typed_payload','binding_snapshot','conditioned_forward','CarrierAuthority','carrier_forward'}
CONSTANTS={'TREES','EXTRA_TREES','CORE_NAMES','FORMS'}
def carrier_defs(path,device,expected):
    raw=Path(path).read_bytes();need(sha(raw)==expected,'carrier source hash');tree=ast.parse(raw,filename=str(path));nodes=[];found=set()
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in NAMES:
            nodes.append(node);found.add(node.name)
        elif isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in CONSTANTS:
            nodes.append(node);found.add(node.targets[0].id)
        elif isinstance(node,ast.Expr) and ast.unparse(node)=='TREES.update(EXTRA_TREES)':nodes.append(node)
    need(found==NAMES|CONSTANTS,'carrier definition closure')
    ns=dict(torch=torch,F=F,np=np,ct=ct,json=json,hashlib=hashlib,math=math,D=device,require=need)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns

def restore_fresh(prior,confirmed):
    _,old=__import__('fresh').training_capture(prior);rows=fresh_population(old);cases=confirmed['cases'];calls=confirmed['actual_forecasts']
    need(len(rows)==len(cases)==len(calls)==64 and confirmed['native_prepared_frames']==192,'fresh capture size')
    for r,c,f in zip(rows,cases,calls):
        for k in ('case','family','history_sha256','code','future','persistence'):need(r[k]==c[k],'capture '+k)
        need(list(r['labels'])==c['labels'] and f['history_sha256']==c['history_sha256'],'capture identity')
        v=c['native_temp'];need(math.isfinite(v) and abs(v)<=1 and v*4096==int(v*4096),'TEMP coordinate')
        r['coords']=[(1.,v)+tuple(1. if r['code']&(8>>k) else -1. for k in range(4))]*3
    return rows

def build_batch(builder,tok,context,query,device):
    return builder(tok,[dict(question=query,answer=None,task='_demo')],max_total_len=context,inference=True,device=device)

def mixed_forward(model,chain,batch,coords,w,proj,value,stage=2):
    # Deliberately test same-handoff superposition. Both terms use the same unedited latent RMS.
    # This is NOT a deployed joint ingress; maximum combined perturbation is 0.75 RMS.
    lp=batch['latent_positions'];ap=batch['answer_position'];n=int(batch['seq_lengths'].max());ids=batch['input_ids'][:,:n];mask=batch['attention_mask'][:,:n];device=ids.device
    d=torch.tensor(coords,device=device,dtype=torch.float32).reshape(1,6)@w/(6**.5);d=d/d.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt().clamp_min(1.)
    payload=torch.zeros(8,device=device);payload[value-1]=4096;sd=F.normalize(payload@proj,dim=-1,eps=1e-12)*math.sqrt(768)
    original=chain._forward_blocks;calls=0;ratios=[]
    def edit(m,x,am):
        nonlocal calls
        h=original(m,x,am);j=calls;calls+=1
        if j==stage:
            p=int(lp[0,j])-1;z=h[0,p,:];r=z.float().square().mean().sqrt();v=r*(.25*d[0]+.5*sd);ratios.append(float(v.square().mean().sqrt()/r.clamp_min(1e-12)));h=h.clone();h[0,p,:]=z+v.to(z.dtype)
        return h
    chain._forward_blocks=edit
    try:out=chain.v5_chain_forward(model,ids,latent_positions=lp,attention_mask=mask,k_steps=4)
    finally:chain._forward_blocks=original
    need(calls==5 and len(ratios)==1 and ratios[0]<=.750001,'combined injection bound')
    logits=out.final_logits[torch.arange(1,device=device),ap,:];need(bool(torch.isfinite(logits).all()),'mixed finite');return logits,ratios[0]

def panel(model,chain,builder,tok,context,w,proj,api,ns,rows,device,answer_ids):
    # Twelve fixed captured worlds, 3 per family. Three independently controlled typed masks.
    subset=[]
    for f in diag.FAMILIES:
        rr=sorted([r for r in rows if r['family']==f],key=lambda r:r['code']);need(len(rr)==16,'family geometry');subset.extend(rr[i] for i in (0,7,15))
    need(len(subset)==12,'subset');counts=dict(admitted=0,delayed_reads=0,read_immutable=0,scope_rejected=0,revision_rejected=0,expiry_rejected=0,scope_exact=0,expiry_exact=0,revision_exact=0);out=[]
    tree=ns['TREES']['AND']
    for i,r in enumerate(subset):
        queries=[f'Registered proposition {r["family"]} A is true.',f'Registered proposition {r["family"]} B is true.'];req=ns['render_request'](tree,queries,0)
        keys=ns['orthogonal_keys']([ns['address_key'](q,device) for q in queries],queries);dk=ns['derived_address'](keys,queries,device)
        for target,maskvals in ((1,(1,2)),(2,(2,2)),(3,(3,2))):
            owner=api.owner(40000+3*i+target)
            try:
                bank=ns['TypedBank'](dk);c=torch.zeros(1,4,32,32,device=device);mask=torch.tensor([maskvals],device=device,dtype=torch.long);ticket=bank.prepare('AND',mask)
                need(int(ticket[3][0])==target==ns['reference_mask'](tree,*maskvals),'controlled mask oracle');owner.advance();owner.feed(req.encode(),visible=False);owner.issue(ns['binding_snapshot'](req,ticket[2],mask[0],c[0]));owner.finish(ns['typed_payload'](int(ticket[3][0])),1);c,ok=bank.commit(c,ticket);need(ok,'typed commit')
                auth=ns['CarrierAuthority'](queries);a=auth.admit(bank,c,[owner],req,[owner.feed(req.encode())]);counts['admitted']+=1;before=c.clone();owner.advance()
                for variant in (0,1):
                    q=ns['render_request'](tree,queries,variant);owner.feed(q.encode());v=auth.read(a,bank,c,[owner],q);need(v is not None and int(v[0])==target,'delayed read');counts['delayed_reads']+=1
                    sem=ns['carrier_forward'](model,tok,context,chain,builder,q,auth,a,bank,c,[owner],0,proj,.5,2);need(sem[3]==1,'carrier edit');b=build_batch(builder,tok,context,q,device);mix,ratio=mixed_forward(model,chain,b,r['coords'][0],w,proj,int(v[0]));base=ns['conditioned_forward'](model,tok,context,chain,builder,q,ns['np'].zeros(8,np.int16),False,proj,0.,2)
                    def scores(l):return dict(pred=answer_ids.index(int(l.argmax()))+1 if int(l.argmax()) in answer_ids else 0,restricted=int(l[0,answer_ids].argmax())+1)
                    out.append(dict(case=r['case'],target=target,variant=variant,semantic=scores(sem[1]),mixed=scores(mix),unconditioned=scores(base[1]),mixed_max_logit_delta=float((sem[1]-mix).abs().max()),relative_rms=ratio))
                    need(torch.equal(before,c),'carrier read mutated cell');counts['read_immutable']+=1
                # The actual P2C3E authority rejects an unrelated TBCC task; zero semantic edits must leave native-only logits unchanged.
                q=diag.QUESTIONS[i%3];need(auth.read(a,bank,c,[owner],q) is None,'unrelated scope accepted');counts['scope_rejected']+=1
                b=build_batch(builder,tok,context,q,device);coord=torch.tensor([r['coords'][0]],device=device);ref=diag.forward(model,chain,b,coord,w,.25)
                # Scope adapter delegates exactly to native forward if the carrier is unavailable.
                got=diag.forward(model,chain,b,coord,w,.25) if auth.read(a,bank,c,[owner],q) is None else mixed_forward(model,chain,b,r['coords'][0],w,proj,target)[0]
                need(torch.equal(ref,got),'scope bypass changed native logits');counts['scope_exact']+=1
                if i%2:
                    c=bank.invalidate(c,0);need(auth.read(a,bank,c,[owner],req) is None,'revision accepted');owner.invalidate();owner.feed(req.encode(),visible=False);counts['revision_rejected']+=1;kind='revision'
                else:
                    owner.advance(8);need(auth.read(a,bank,c,[owner],req) is None,'expiry accepted');owner.live=None;owner.feed(req.encode(),visible=False);need(int(bank.read(c,'AND')[0])==target,'expiry erased typed value');counts['expiry_rejected']+=1;kind='expiry'
                off=ns['carrier_forward'](model,tok,context,chain,builder,req,auth,a,bank,c,[owner],0,proj,.5,2);baseline=ns['conditioned_forward'](model,tok,context,chain,builder,req,np.zeros(8,np.int16),False,proj,0.,2);need(off[3]==0 and all(torch.equal(x,y) for x,y in zip(off[:3],baseline[:3])),'revoked bypass');counts[kind+'_exact']+=1
            finally:owner.close()
    need(len(out)==72 and counts['admitted']==36 and counts['delayed_reads']==counts['read_immutable']==72 and counts['scope_exact']==36 and counts['expiry_exact']==counts['revision_exact']==18,'panel counts')
    return counts,out
