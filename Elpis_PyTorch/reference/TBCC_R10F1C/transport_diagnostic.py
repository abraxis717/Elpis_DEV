"""F0A: isolate source-stage geometry and amplitude on the reused F0 population.
No recurrent updates, learned mapping, or persisted residuals. Donor probes are offline interventions.
"""
import random,math
import torch
from recurrence import D,SEED,GROUPS,rms,bounded,residual,direct_dir,prediction,probe,stats
from original_science import need
from coexist import build_batch
from live_slots import TOL
ARMS=('base','direct','s2_to_s2','s3_to_s2_f0','s3_to_s2_normalized','s3_to_s3','s3_to_s3_normalized')
DONORS=ARMS[2:]

def unit(x):
    need(float(rms(x))>1e-8,'degenerate residual')
    return x/rms(x)

@torch.no_grad()
def capture(model,chain,b,stage=None,edit=None):
    n=int(b['seq_lengths'][0]);ids=b['input_ids'][:,:n];lp=b['latent_positions'];ap=int(b['answer_position'][0]);mask=b['attention_mask'][:,:n]
    need(ids.shape==(1,n) and lp.shape==(1,4) and n<=1024 and ap==n-1 and bool((mask==1).all()),'capture geometry')
    need((stage is None and edit is None) or (stage in (2,3) and edit.shape==(D,) and edit.dtype==torch.float32 and edit.device==ids.device and bool(torch.isfinite(edit).all()) and float(rms(edit))<=1.00001),'edit geometry')
    calls=0;hs={};orig=chain._forward_blocks
    def hook(m,x,am):
        nonlocal calls
        h=orig(m,x,am);j=calls;calls+=1
        if j in (2,3):
            p=int(lp[0,j])-1;z=h[0,p];hs[j]=z.clone()
            if stage==j:
                h=h.clone();h[0,p]=z+rms(z)*edit;hs[j]=h[0,p].clone()
        return h
    chain._forward_blocks=hook
    try:out=chain.v5_chain_forward(model,ids,latent_positions=lp,attention_mask=mask,k_steps=4)
    finally:chain._forward_blocks=orig
    l=out.final_logits[:,ap,:].clone();need(calls==5 and set(hs)=={2,3} and bool(torch.isfinite(l).all()) and all(bool(torch.isfinite(x).all()) for x in hs.values()),'capture finite');return l,hs

def relative(a,b):
    x=(a-b)/rms(b).clamp_min(1e-6);need(float(rms(x))<=1.00001,'raw residual outside diagnostic bound');return x

def cos(a,b):return float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-12))

def edit_for(arm,d2,d3):
    return {'s2_to_s2':(2,d2),'s3_to_s2_f0':(2,.5*bounded(d3)),'s3_to_s2_normalized':(2,.5*unit(d3)),'s3_to_s3':(3,d3),'s3_to_s3_normalized':(3,.5*unit(d3))}[arm]

@torch.no_grad()
def run(model,chain,builder,tok,context,proj,api,ns,device,ids,prior=None,groups=GROUPS):
    need(1<=groups<=GROUPS,'fixed population');rng=random.Random(SEED);rows=[]
    for g in range(groups):
        nonce=f'{rng.getrandbits(48):012x}';queries=[f'Registered proposition F0 {nonce} {letter} is true.' for letter in ('A','B')];tree=ns['TREES']['AND'];qs=[ns['render_request'](tree,queries,v) for v in (0,1)];other=ns['render_request'](ns['TREES']['OR'],queries,1);batch=[build_batch(builder,tok,context,q,device) for q in qs];keys=ns['orthogonal_keys']([ns['address_key'](q,device) for q in queries],queries);dk=ns['derived_address'](keys,queries,device)
        owners=[];lanes=[]
        try:
            base,h0=capture(model,chain,batch[0])
            for v in (1,2,3):
                owner=api.owner(74100+g*3+v);owners.append(owner);bank=ns['TypedBank'](dk);c=torch.zeros(1,4,32,32,device=device);mask=torch.tensor([((1,2),(2,2),(3,2))[v-1]],device=device);t=bank.prepare('AND',mask);need(int(t[3][0])==v,'typed oracle');owner.advance();owner.feed(qs[0].encode(),visible=False);owner.issue(ns['binding_snapshot'](qs[0],t[2],mask[0],c[0]));owner.finish(ns['typed_payload'](v),1);c,ok=bank.commit(c,t);need(ok,'bank commit');auth=ns['CarrierAuthority'](queries);ticket=auth.admit(bank,c,[owner],qs[0],[owner.feed(qs[0].encode())]);val=auth.read(ticket,bank,c,[owner],qs[0]);need(val is not None and int(val[0])==v,'actual acquisition')
                seed=direct_dir(proj,int(val[0]));l,h=capture(model,chain,batch[0],2,.5*seed);ref,z=probe(model,chain,batch[0],seed);need(float((l-ref).abs().max())<=TOL and int(l.argmax())==int(ref.argmax()) and torch.equal(h[3],z),'F0 acquisition capture parity')
                d2=relative(h[2],h0[2]);d3=relative(h[3],h0[3]);rt2,_=capture(model,chain,batch[0],2,d2);rt3,h_rt3=capture(model,chain,batch[0],3,d3)
                rt=[float((rt-l).abs().max()) for rt in (rt2,rt3)];need(rt[0]<=TOL and int(rt2.argmax())==int(l.argmax()),'same-prompt stage2 roundtrip');local_error=float(rms(h_rt3[3]-h[3])/rms(h[3]).clamp_min(1e-6));need(local_error<=1e-5,'stage3 local reconstruction')
                case=dict(group=g,nonce=nonce,target=v,ticket=ticket,acquisition=dict(base=prediction(base,ids),direct=prediction(l,ids),stage2=stats(d2),stage3=stats(d3),cosine=cos(d2,d3),roundtrip_errors=rt,stage3_local_error=local_error,stage3_same_prompt=prediction(rt3,ids),seed_delta=float(rms(d2-.5*seed))),events=[])
                if prior is not None:
                    old=prior[g*3+v-1];need((old['group'],old['nonce'],old['target'])==(g,nonce,v),'F0 population mismatch');need(old['acquisition']['state']['sha256']==stats(bounded(d3))['sha256'],'F0 residual reproduction');need(old['acquisition']['direct']['token']==int(l.argmax()),'F0 acquisition prediction')
                lanes.append((owner,bank,c,auth,ticket,d2,d3,case))
            for j in (1,2):
                q=qs[j%2];b=batch[j%2];bl,_=capture(model,chain,b)
                for i,(owner,bank,c,auth,ticket,d2,d3,case) in enumerate(lanes):
                    owner.advance();owner.feed(other.encode());need(not auth.valid(ticket,bank,[owner],other),'out-of-scope metadata');owner.feed(q.encode());need(auth.valid(ticket,bank,[owner],q),'delayed metadata authorization')
                    # No value read on the latent transport path. The direct baseline separately reads it.
                    result={'base':prediction(bl,ids)};donor={};foreign=lanes[(i+1)%3];s2_logits=None
                    for arm in DONORS:
                        stage,edit=edit_for(arm,d2,d3);l,_=capture(model,chain,b,stage,edit);result[arm]=prediction(l,ids)
                        if arm=='s2_to_s2':s2_logits=l.clone()
                        # Explicitly unauthorized counterfactual, never admitted or committed.
                        stage,edit=edit_for(arm,foreign[5],foreign[6]);l,_=capture(model,chain,b,stage,edit);donor[arm]=prediction(l,ids)
                    val=auth.read(ticket,bank,c,[owner],q);need(val is not None and int(val[0])==i+1,'direct control');l,_=probe(model,chain,b,direct_dir(proj,int(val[0])));result['direct']=prediction(l,ids);s2_err=float((s2_logits-l).abs().max());need(s2_err<=TOL and int(s2_logits.argmax())==int(l.argmax()),'delayed stage2 direct parity')
                    e=dict(stage2_direct_error=s2_err,epoch=j,variant=j%2,clock=owner.clock,scope_rejected=True,donor_target=(i+1)%3+1,donor_stage2=stats(foreign[5]),donor_stage3=stats(foreign[6]),scores=result,donor=donor)
                    if prior is not None:
                        old=prior[g*3+i]['events'][j-1]['static'];got=result['s3_to_s2_f0'];e['f0_static_replay_error']=max(abs(x-y) for x,y in zip(old['scores'],got['scores']));need(e['f0_static_replay_error']<=TOL and old['token']==got['token'],'F0 static replay')
                    else:e['f0_static_replay_error']=None
                    case['events'].append(e)
            for owner,bank,c,auth,ticket,d2,d3,case in lanes:
                need(case['acquisition']['stage2']==stats(d2) and case['acquisition']['stage3']==stats(d3),'static state mutation');rows.append(case)
        finally:
            for lane in lanes:
                lane[5].zero_();lane[6].zero_()
            for owner in owners:owner.close()
    return rows
