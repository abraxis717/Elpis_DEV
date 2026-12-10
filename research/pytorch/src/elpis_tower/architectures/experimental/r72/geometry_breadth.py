"""R72H: matched half-rate four/eight-template curriculum from R72D. No new parameters."""
import copy,re,time,collections
import torch
from . import binding as B
from . import record_binding as E
from . import payload_binding as P
from . import linguistic_transfer as T
from . import record_scale as RS
from . import language_task as L
from . import curriculum as J
from . import dynamics as Y
from . import fact_geometry as FG
from .composition_task import need

ARMS=('NARROW_HALF','WIDE_HALF')
FORMS=FG.FORMS
EXTRA={
 'keeps':('{n} keeps a {c} card.',r'([A-Za-z]+) keeps a ([a-z]+) card\.',False),
 'definite':('{n} has the {c} card.',r'([A-Za-z]+) has the ([a-z]+) card\.',False),
 'belongs':('A {c} card belongs to {n}.',r'A ([a-z]+) card belongs to ([A-Za-z]+)\.',True),
 'possessive':('The {c} card is {n}\'s.',r'The ([a-z]+) card is ([A-Za-z]+)\'s\.',True),
}
UNSEEN={
 'novel_shift':(*FG.NOVEL['novel_shift'],False),
 'novel_order':(*FG.NOVEL['novel_order'],False),
 'novel_for':('For {n}, the card is {c}.',r'For ([A-Za-z]+), the card is ([a-z]+)\.',False),
 'novel_named':('{n}: the card is {c}.',r'([A-Za-z]+): the card is ([a-z]+)\.',False),
}
LR=.00025

def render(rows,ft):
    if ft in FORMS:return FG.render(rows,ft)
    template,pat,reverse=({**EXTRA,**UNSEEN})[ft];out=[]
    for r in rows:
        fs,_=E.records(r);edges=[(f.split()[0],f.split()[3]) for f in fs];name=edges[r['route']][0]
        facts=[template.format(n=a,c=b) for a,b in edges];pre,suf=T.QUERIES['base'];prompt=' '.join(facts)+' '+pre+name+suf
        cursor=len(b'User: ');spans=[]
        for f in facts:
            end=cursor+len(f.encode());spans.append((cursor,end));cursor=end+1
        row=dict(r,prompt=prompt,facts=facts,spans=spans,anchor_ix=cursor+len(pre)+len(name))
        raw=L.wire(prompt).encode();decoded=[];pos=len(b'User: ')
        for f,(lo,hi) in zip(facts,spans):
            match=re.fullmatch(pat,f);need(match is not None and lo==pos and raw[lo:hi]==f.encode() and 3<=hi-lo<=32,'new record geometry')
            decoded.append(match.groups()[::-1] if reverse else match.groups());pos=hi+1
        q=re.fullmatch(r"What color is (\w+)'s card\?",prompt[pos-len(b'User: '):]);need(q is not None,'query grammar');q=q.group(1);ix=pos+len(pre)+len(q)
        need(ix==row['anchor_ix'] and raw[ix-len(q):ix]==q.encode() and len(raw)<=256,'anchor authority')
        need(set(decoded)=={tuple(e) for e in row['edges']} and decoded[row['route']]==(q,row['reference']) and decoded[1-row['route']][1]==row['other'],'semantic authority')
        out.append(row)
    need(len({r['prompt'] for r in out})==len(out),'duplicate rendering')
    for i in range(0,len(out),4):
        a,b,c,d=out[i:i+4];need(a['facts']==b['facts'] and c['facts']==d['facts'] and a['route']==c['route'] and b['route']==d['route'] and a['route']!=b['route'] and a['reference']==d['reference'] and b['reference']==c['reference'] and a['reference']!=b['reference'],'quartet authority')
    return out

def populations(pop,fresh,n):
    gtrain,old,gtest,gdesc=FG.populations(pop,fresh,n)
    # Generate raw familiar cases, not transformed metadata, before re-rendering.
    raw=T.fresh_groups({**pop,'r72f':old['BASE'],'r72g':gtest['base']},fresh,n)
    train={**gtrain,**{f:render(pop['train'],f) for f in EXTRA}}
    test={f:render(raw,f) for f in (*FORMS,*EXTRA,*UNSEEN)}
    used={T.group_key(rr[i:i+4]) for rr in [*pop.values(),fresh,old['BASE'],gtest['base']] for i in range(0,len(rr),4)}
    need(not any(T.group_key(raw[i:i+4]) in used for i in range(0,len(raw),4)),'new combination leakage')
    need(not ({r['prompt'] for rr in train.values() for r in rr}&{r['prompt'] for rr in test.values() for r in rr}),'training prompt leakage')
    return train,old,test,gdesc,{'training':T.describe(train),'fresh':T.describe(test)}

def wide_schedule(sched,cycles):
    common,order,work,desc=sched;need(cycles%2==0,'even cycles required'); extra=dict(zip(FORMS,EXTRA));wide=[]
    for j,batches in enumerate(work):
        wide.append([(extra[f] if (j+FORMS.index(f))%2 else f,ids) for f,ids in batches])
    counts=collections.Counter(f for batch in wide for f,ids in batch for _ in ids)
    need(dict(counts)=={f:2*cycles for f in (*FORMS,*EXTRA)},'wide exposure census')
    return common,order,wide,{**desc,'interleaved_binding_sha':L.digest(wide),'form_exposures':dict(counts)}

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
                if t=='binding':
                    loss,np,na,ne,al,rl=FG.objective(m,[train[ft][i] for i in ids]);forms[ft]+=len(ids)
                else:loss,np,na,ne=J.objective(m,[rows[i] for i in ids],'BALANCED')
                prompt+=np;response+=na;eos+=ne
            need(bool(torch.isfinite(loss)),'nonfinite geometry loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();counts[t]+=1;data['optimizer_updates']+=1;data['new_learning_updates']+=1;last[t]=float(loss.detach())
        if j==0 or (j+1)%8==0 or j+1==cycles:emit('GEOMETRY_BREADTH_TRAIN',{'seed':seed,'arm':arm,'cycle':j+1,'counts':counts,'last_loss':last})
    need(counts==dict(resume=cycles,continuity=cycles,revision=cycles,wording=cycles,language=4*cycles,binding=4*cycles) and eos==32*cycles,'geometry exposure census')
    need(dict(forms)==({f:4*cycles for f in FORMS} if arm=='NARROW_HALF' else {f:2*cycles for f in (*FORMS,*EXTRA)}),'form exposure census')
    return {'counts':counts,'forms':dict(forms),'positive_prompt_bytes':prompt,'positive_response_bytes':response,'eos_targets':eos,'last_loss':last,'seconds':time.monotonic()-ts,'final_sha':V.digest_model(m)}


def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224,strict=False):
    pop,desc=E.population(train_groups,test_groups);fresh,fd=P.fresh_population(pop,test_groups);train,old,test,gpd,pd=populations(pop,fresh,test_groups);data['binding_population']=desc;data['fresh_binding_population']=fd;data['geometry_transfer_population']=gpd;data['breadth_population']=pd
    if strict:need(gpd==FG.POP_AUTH and pd==POP_AUTH and gpd['r72f']==T.POP_AUTH,'geometry population authority')
    orig=P.schedule(A,p,cp,rows,pop,seed,cycles,0);new=P.schedule(A,p,cp,rows,pop,seed,cycles,720400);sched=FG.schedule(A,p,cp,rows,pop,seed,cycles);wide=wide_schedule(sched,cycles)
    out={'base_sha':V.digest_model(m),'replay_schedule':orig[-1],'continuation_schedule':new[-1],'geometry_schedule':sched[-1],'wide_schedule':wide[-1],'arms':{}};rec['binding']=out
    if strict:
        need(sched[-1]==SCHEDULE_AUTH[str(seed)],'R72G matched schedule authority');ref=A.R72A_REF[str(seed)];need(out['base_sha']==ref['base_sha'] and all(orig[-1][k]==ref[k] for k in orig[-1]),'R72C exact schedule authority');need(desc==A.R72C_POP and fd==A.R72D_FRESH and new[-1]==A.R72D_REF[str(seed)]['schedule'],'historical population/schedule authority')
    out['replay']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'ROUTE',orig,cycles,'route_replay')
    if strict:need(out['replay']['final_sha']==A.R72C_ROUTE_REF[str(seed)],'R72C ROUTE digest mismatch')
    out['selected']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'REPLAY',new,cycles,'payload')
    if strict:need(out['selected']['final_sha']==A.R72D_REF[str(seed)]['weight'],'R72D REPLAY digest mismatch')
    out['selected_verified']=bool(strict);base=E.assess(m,fresh);out['baseline_fresh']={k:base[k] for k in ('exact','route_correct','first_byte','eos','cases')}
    if strict:need(all(base[k]==(128 if seed==650101 else 127) for k in ('exact','route_correct','first_byte')) and base['eos']==128,'R72F baseline mismatch')
    # No historical training or evaluation branches are replayed beyond the selected path.
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict());start=data['new_learning_updates'];scale=RS.population(fresh)
    for arm in ARMS:
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['selected']['final_sha'],'fork mismatch')
        a=train_arm(A,m,opt,p,training,R,D,V,rows,train,seed,data,emit,arm,sched if arm=='NARROW_HALF' else wide,cycles);out['arms'][arm]=a
        a['r72f']=FG.evaluate(m,old,old['BASE'],emit,seed,arm,'R72F');a['fresh']=FG.evaluate(m,test,test['base'],emit,seed,arm,'FRESH')
        a['independent']=A.independent(torch,m,p,R,D,V,causal=True)
        a['composition']={k:C.evaluate(torch,m,panels[k],R,D,'full')['exact'] for k in ('long','fresh_long','fresh_wording')}
        a['causal']={iv:{'exact':v['exact'],'opposite_exact':v['opposite_exact']} for iv,v in ((iv,C.evaluate(torch,m,panels['fresh_long'],R,D,iv)) for iv in ('swap_cell','no_first_commit','no_carry'))}
        a['scale']={str(n):{iv:RS.assess(m,scale[n],iv) for iv in ('FULL','SWAP_BANK','ORACLE')} for n in (2,4,8)}
        a['natural']={k:Y.teacher(m,v) for k,v in [('historical',oldtest),('fresh',newtest)]}
        need(V.digest_model(m)==a['final_sha'],'evaluation mutated weights')
        # Novel templates are an independent extrapolation witness, not a required adaptation gate.
        a['adaptation_pass']=all(v['qualification']['pass'] for v in a['r72f'].values()) and all(a['fresh'][f]['qualification']['pass'] for f in (FORMS if arm=='NARROW_HALF' else (*FORMS,*EXTRA)))
        a['novel_pass']=all(a['fresh'][f]['qualification']['pass'] for f in UNSEEN)
        a['retention_pass']=all(a['independent'][k]>=.95*len(p['resume']['heldout']['active']) for k in ('resume','continuity','revision','revision_decision')) and all(v>=.95*len(panels[k]['active']) for k,v in a['composition'].items()) and all(q['FULL']['exact']>=.90*q['FULL']['cases'] and q['SWAP_BANK']['opposite_exact']>=.90*q['FULL']['cases'] for q in a['scale'].values()) and a['causal']['swap_cell']['opposite_exact']>=.90*len(panels['fresh_long']['active'])
        emit('GEOMETRY_BREADTH_RESULT',{'seed':seed,'arm':arm,'adaptation_pass':a['adaptation_pass'],'novel_pass':a['novel_pass'],'retention_pass':a['retention_pass']})
    out['new_learning_updates']=data['new_learning_updates']-start;need(out['new_learning_updates']==24*cycles,'new update census')

SCHEDULE_AUTH={'650101': {'common_order_sha': {'resume': '27928165b998046d228c02a3e1fd2b6fc0b945601593be07cdd56e5aaea81d7e', 'continuity': 'a4903961d24bb0bc3550420bed81c3c46d9f235984aa5d79b91c9b5b1b1a9082', 'revision': 'b109c18553a030d1230678a99db57b83a21b9aacaff5b493b78ecee075007c35', 'extra_resume': '4803691051548b2789a70847f2aecdb6369838a2a815e7e08a3a307bc4f7ecd8', 'enroll': '71bde84a04e5e77b6954d7a844b5a85b02f7ec26ae8b46d040b44cdff96e9937'}, 'natural_order_sha': '5381da15360efa99415daf7bacd9f1f0357e2072e8a06025faa46b15f25cef06', 'binding_order_sha': 'eb84165ffcc6eae3ee81b5c57dcc532bbbd9c0288cf097d62ec08fdfdc3628b6', 'interleaved_binding_sha': '47181ef1c52ad44d2c01cc5dde2264175a1cfc03f8ef6f5a3e8ae33f30d392bd', 'form_exposures': {'base': 256, 'lexical': 256, 'length': 256, 'order': 256}}, '650102': {'common_order_sha': {'resume': 'b1956f18da7b4b25b3096ca4d290a4603fb40fb92a7f32fa26e1957329705057', 'continuity': '79f459ddaf1e08e8667d4938292d635f02491a50c27402afa992f1803734b88b', 'revision': 'd58db7d210f5994f5c57a39dabdfcc8184deb1ef6e9b4a35659b9246a3cb880b', 'extra_resume': '06c1171af1b738b3ecbcb8e087a3de41322c0ba01fd360426fe4bc0b4d68dd71', 'enroll': '5e1057777b642ddb27102e92bc6954903e1f6e4ba232dda34cb9a90c21f892bf'}, 'natural_order_sha': '4dde9e59251022466dc3747edcd4d3ee1634f661021775217c3fe6a2446a1704', 'binding_order_sha': '371ff59db787612a43c5763cc41e7f2005f5fe263c820c03031eeda449544bb9', 'interleaved_binding_sha': '368ea87b94b89651b86bd4d1ab86dbb6be34627c582b7018c3b4680b9c23671b', 'form_exposures': {'base': 256, 'lexical': 256, 'length': 256, 'order': 256}}}

POP_AUTH={'training': {'base': {'cases': 256, 'groups': 64, 'sha256': 'e1ca058a2391ac711af224ba4778bd24c8724e0574a5e8d0f6ee0e22b4a6a386', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'lexical': {'cases': 256, 'groups': 64, 'sha256': 'b63f1fc07f5ea758a85314f36894d72e05f1fe848368d54b40be2e36cf730761', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'length': {'cases': 256, 'groups': 64, 'sha256': 'b5fba481bfbf061fe42f4fca8b2afb2937461751112d3ada2d3d08589223d25e', 'edges': 64, 'max_prompt_bytes': 90, 'max_record_bytes': 22}, 'order': {'cases': 256, 'groups': 64, 'sha256': 'c0c8fbc51ca8251c8e4b219b50ba696d5c661e00c48ab9a813d408c1562ad1c0', 'edges': 64, 'max_prompt_bytes': 86, 'max_record_bytes': 20}, 'keeps': {'cases': 256, 'groups': 64, 'sha256': '0a92a43672158042d77129c7d137bff8d2f2f5f15764bdcfbed5335d01dd8da7', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'definite': {'cases': 256, 'groups': 64, 'sha256': '27bba76aa1b8fe3d2bdf125104a5d2d419a5ca3ae194b25c73d9203000c9141a', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'belongs': {'cases': 256, 'groups': 64, 'sha256': '67e206c29ce3841766fb8af229b4a620bc9e12c6ebd25e6f134c4a0618cd73bd', 'edges': 64, 'max_prompt_bytes': 102, 'max_record_bytes': 28}, 'possessive': {'cases': 256, 'groups': 64, 'sha256': 'a1dbd3662fa5ac8634f48af70f5044c8589a23c4dd84049c2930543675483ef2', 'edges': 64, 'max_prompt_bytes': 94, 'max_record_bytes': 24}}, 'fresh': {'base': {'cases': 128, 'groups': 32, 'sha256': 'cf2e6ce6c386b3f946811275d58e95bc5caef56305ffb054cd32d72d05ae8803', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'lexical': {'cases': 128, 'groups': 32, 'sha256': '71aa402112863cbd27f584b3fda6368e55304bbf71d9b19e260180e239bb34be', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'length': {'cases': 128, 'groups': 32, 'sha256': '584efa80c6bfec48f03212ea66fb36544539907ad5d1812a247c3d5c1c16a28b', 'edges': 64, 'max_prompt_bytes': 90, 'max_record_bytes': 22}, 'order': {'cases': 128, 'groups': 32, 'sha256': '8509e7f1c13fa057540e256be0a2d4be63229577753ce194920c0bc6cc93838f', 'edges': 64, 'max_prompt_bytes': 86, 'max_record_bytes': 20}, 'keeps': {'cases': 128, 'groups': 32, 'sha256': '3d1e5c6cd21a1ec40c5abc2a22eda48abd7066a17b12b4cbeb7e82b82bcd4ed1', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'definite': {'cases': 128, 'groups': 32, 'sha256': '025d000f268da8cca2073a8da7a38cb8acb778129cd0af7d02f5ad23750926bd', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'belongs': {'cases': 128, 'groups': 32, 'sha256': '7d21192f79c59f59606a907c6ce58d8531d1f5254ced981d6ca2a23b76165ef6', 'edges': 64, 'max_prompt_bytes': 102, 'max_record_bytes': 28}, 'possessive': {'cases': 128, 'groups': 32, 'sha256': '721b24b04d8f1300fe83ec293f00cbb23c4c8c5c54ec5fd3380b21e4a465fc72', 'edges': 64, 'max_prompt_bytes': 94, 'max_record_bytes': 24}, 'novel_shift': {'cases': 128, 'groups': 32, 'sha256': '1a8a55ef6920006a3bd9f38620d6832633c2cc025f1f19fc8aaa44f517b93b52', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'novel_order': {'cases': 128, 'groups': 32, 'sha256': 'bd450980d93d0f84e8cc606bc83cd00a1482b6a9fd5416773e993cec5e3dcd3c', 'edges': 64, 'max_prompt_bytes': 96, 'max_record_bytes': 25}, 'novel_for': {'cases': 128, 'groups': 32, 'sha256': '96a640be96b60c89fa8509a179f59265e442eeb7b79bc60eb2f2f478247c5374', 'edges': 64, 'max_prompt_bytes': 100, 'max_record_bytes': 27}, 'novel_named': {'cases': 128, 'groups': 32, 'sha256': 'd64cd86f779ea56aa8b8463e016690e065ab8a07ca9e8c8f67a7eb7cf73bbe67', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}}}
