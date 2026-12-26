"""One fixed candidate, fresh crossed population; no test-driven tuning."""
from diagnostic import *
PASS='PASS_FRESH_NATIVE_INGRESS_UTILITY_SAMPLE'
HOLD='HOLD_FRESH_NATIVE_INGRESS_UTILITY_SAMPLE'
FRESH_SEED=SEED+200003
ARMS=('none','fixed','fixed25','learned','temp_only','chx_only','shuffled','routed')

def training_capture(d):
    cases=d['cases'];calls=d['actual_forecasts'];need(len(cases)==len(calls)==64 and d['native_prepared_frames']==192,'capture geometry')
    need([c['history_sha256'] for c in cases]==[c['history_sha256'] for c in calls] and len({c['history_sha256'] for c in cases})==64 and len({h for c in cases for h in c['frame_sha256']})==192,'capture identity')
    rows=population('train')
    for r,c in zip(rows,cases[:32]):
        for k in ('case','family','history_sha256','code','future','persistence'):need(r[k]==c[k],'training capture '+k)
        need(list(r['labels'])==c['labels'],'labels');v=float(c['native_temp']);need(math.isfinite(v) and abs(v)<=1 and v*4096==int(v*4096),'quantized TEMP')
        r['coords']=[(1.,v)+tuple(1. if r['code']&(8>>k) else -1. for k in range(4))]*3
    return rows,{c['history_sha256'] for c in cases}

def fresh_population(old_hashes):
    rng=random.Random(FRESH_SEED);rows=[];seen=set(old_hashes)
    for family in FAMILIES:
        # Every code occurs in every family; exactly four positives per half of code space.
        pos=set(rng.sample(list(range(8)),4)+rng.sample(list(range(8,16)),4))
        for code in range(16):
            sign=1 if code in pos else -1
            # Independent draw per case, no mirrored copies or future numerical value in prompt.
            x=[sign*v for v in trajectory(rng,family)]
            raw=struct.pack('<512f',*x[:512]);h=sha(raw);mirror=sha(struct.pack('<512f',*(-v for v in x[:512])))
            need(h not in seen and mirror not in seen,'history or mirror reused');seen.update((h,mirror))
            y=int(x[517]>0);b=int(bool(code&8));rows.append(dict(split='fresh',family=family,case=f'fresh:{family}:{code}',history=raw,history_sha256=h,future=x[517],code=code,labels=(y,b,y&b),persistence=int(x[511]>0)))
    rng.shuffle(rows);need(len(rows)==64 and len({r['history_sha256'] for r in rows})==64,'fresh count')
    for f in FAMILIES:
        rr=[r for r in rows if r['family']==f];need({r['code'] for r in rr}==set(range(16)) and [sum(r['labels'][j] for r in rr) for j in range(3)]==[8,8,4],'crossed population')
    return rows

def eval_panel(model,chain,builder,tok,context,test,w,token_ids,device):
    fixed=walsh(device);m={};raw={};pairs={}
    for arm in ARMS:
        raw[arm]=score(model,chain,builder,tok,context,test,fixed if arm in ('none','fixed','fixed25') else w,.125 if arm in ('none','fixed') else .25,arm,token_ids,device)
        m[arm]={t:summarize(raw[arm][t],test) for t in TASKS}
    for t in TASKS:
        y=raw['learned'][t]['labels'];a=[int(x>0) for x in raw['learned'][t]['margins']];pairs[t]={}
        for arm in ARMS:
            if arm=='learned':continue
            b=[int(x>0) for x in raw[arm][t]['margins']];pairs[t][arm]=dict(wins=sum(x==g and z!=g for x,z,g in zip(a,b,y)),losses=sum(x!=g and z==g for x,z,g in zip(a,b,y)))
    # Routed is strictly secondary. It uses no new parameters and cannot rescue primary gates.
    need(all(raw['routed'][t]==raw[a][t] for t,a in zip(TASKS,('temp_only','chx_only','learned'))),'routed ablation identity')
    return m,raw,pairs

def fresh_gates(m):
    g=science_gates(m)
    g['calibration_gain_over_gain_matched_fixed']=sum(m['learned'][t]['balanced_accuracy']-m['fixed25'][t]['balanced_accuracy'] for t in TASKS)/3>=.05
    return g
