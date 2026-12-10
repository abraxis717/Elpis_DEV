"""R70C: exposure-matched comparison of repeated and novel authenticated rows.
All rows remain in RAM, no cache or output text corpus written. No runtime changes.
"""
import copy
from collections import Counter
import torch
from . import language_task as L
from . import curriculum as J
from . import conditional as P
from . import dynamics as Y
from .composition_task import need


def keys(rows):
    return ({L.norm(x['prompt']) for x in rows},{L.norm(x['reference']) for x in rows})


def acquire(train,test,fixture=None,reader=None):
    # Authenticated shards were already fully hash-verified by L.acquire.
    old=train+test;sp,sa=keys(old)
    sp.update(L.norm(x) for x in L.SPEECH);sa.update(L.norm(x) for x in L.LANG_REFS)
    for p,a,q,b in L.PROBES:sp.update((L.norm(p),L.norm(q)));sa.update((L.norm(a),L.norm(b)))
    stats={}
    if fixture is None:
        tr,te=L.data_files(L.DATA_ROOT);reader=reader or L.parquet_rows
        fresh=[];holdout=[]
        # Admit fresh official-test cases first so their normalized contents cannot be admitted for training.
        for files,out,quota,split in ((te,holdout,len(test)//len(te),'test'),(tr,fresh,len(train)//len(tr),'train')):
            for f in files:
                previous=[x['row'] for x in old if x['source']==f.name];need(bool(previous),'historical shard row authority')
                start=max(previous)+1;count=Counter();it=iter(reader(f))
                try:
                    for i,row in enumerate(it):
                        if i>=100000:break
                        if i<start:continue
                        count['scanned']+=1;x=L.row_case(row)
                        if x is None:count['rejected']+=1;continue
                        p,a=L.norm(x['prompt']),L.norm(x['reference'])
                        if p in sp or a in sa:count['duplicate']+=1;continue
                        sp.add(p);sa.add(a);out.append({**x,'source':f.name,'row':i,'split':split});count['accepted']+=1
                        if count['accepted']==quota:break
                finally:
                    if hasattr(it,'close'):it.close()
                stats[f.name]={'start_row':start,**dict(count)};L.emit('DIVERSITY_ADMISSION',{'file':f.name,**stats[f.name]});need(count['accepted']==quota,'fresh bounded shard scan exhausted: '+f.name)
    else:
        fresh,holdout=fixture
        for x in holdout+fresh:
            p,a=L.norm(x['prompt']),L.norm(x['reference']);need(p not in sp and a not in sa,'mock cohort leakage');sp.add(p);sa.add(a)
    need(len(fresh)==len(train) and len(holdout)==len(test),'matched cohort size')
    cohorts={'historical_train':train,'historical_test':test,'fresh_train':fresh,'fresh_test':holdout}
    for i,(name,rows) in enumerate(cohorts.items()):
        p,a=keys(rows);need(len(p)==len(a)==len(rows),'within-cohort exact duplicates '+name)
        for other,rr in list(cohorts.items())[:i]:
            pp,aa=keys(rr);need(not(p&pp or a&aa),'cross-cohort exact normalized duplicate '+name+'/'+other)
    meta={k:{'cases':len(rows),'sha256':L.digest(rows),'prompt_bytes':sum(len(L.wire(x['prompt']).encode()) for x in rows),'response_bytes':sum(len(x['reference'].encode()) for x in rows),'prompt_length_bins':dict(sorted(Counter(str(len(L.wire(x['prompt']).encode())//32) for x in rows).items())),'response_length_bins':dict(sorted(Counter(str(len(x['reference'].encode())//32) for x in rows).items()))} for k,rows in cohorts.items()}
    return fresh,holdout,{'cohorts':meta,'admission':stats,'authority':'mock' if fixture is not None else 'same authenticated shards; rows after original accepted maxima','scan_cap_per_shard':100000,'normalized_prompt_and_response_disjoint':True}


def run(A,m,opt,p,cp,training,panels,geometry,fresh,R,D,V,C,train,test,newtrain,newtest,seed,data,emit):
    n=len(train);width=min(8,n//4);need(n% (4*width)==0,'diversity schedule');cycles=n//(4*width)
    # New schedule seed, same index permutations and reasoning batches for each cohort.
    newseed=seed+700300
    out={'base_sha':V.digest_model(m),'baseline':{'fresh_test':Y.evaluate(m,newtest,seed,full=False),'fresh_attribution':P.attribution(m,newtest)},'arms':{}}
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict())
    for label,rows in (('REPEAT',train),('DIVERSE',newtrain)):
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['base_sha'],'matched diversity fork')
        counters={'optimizer_updates':0,'curriculum_updates':0,'curriculum_language_updates':0}
        def tagged(event,metrics):
            emit(event,{**metrics,'seed':seed,'diversity_arm':label,'schedule_seed':newseed})
        try:
            rec=J.run(A,m,opt,p,cp,training,panels,geometry,fresh,R,D,V,C,rows,test,newseed,counters,tagged,epochs=1,arms=('BALANCED',))
        finally:
            data['optimizer_updates']+=counters['optimizer_updates'];data['diversity_updates']+=counters['optimizer_updates'];data['diversity_language_updates']+=counters['curriculum_language_updates']
        need(counters['optimizer_updates']==n//4+4*cycles and counters['curriculum_language_updates']==n//4,'diversity update census')
        rec['fresh_test']=Y.evaluate(m,newtest,seed,full=False);rec['fresh_attribution']=P.attribution(m,newtest);need(V.digest_model(m)==rec['arms']['BALANCED']['final_sha'],'evaluation mutated weights')
        out['arms'][label]=rec
        emit('DIVERSITY_RESULT',{'seed':seed,'arm':label,'fresh_test_bpb':rec['fresh_test']['teacher']['response_bpb'],'old_test_bpb':rec['arms']['BALANCED']['snapshots']['1']['heldout']['teacher']['response_bpb']})
    a,b=out['arms'].values();need(all(a[k]==b[k] for k in ('base_sha','language_order_sha','common_order_sha','train_probe_sha')),'diversity schedule mismatch')
    return out
