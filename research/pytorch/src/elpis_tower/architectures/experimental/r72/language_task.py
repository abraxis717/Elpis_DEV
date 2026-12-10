"""Native byte-language acquisition over the previously admitted read-only SmolTalk corpus.
Historical admission logic reproduced, no historical model or adapter loaded.
"""
import hashlib,json,math,re,os
from collections import Counter,defaultdict
from pathlib import Path
from .composition_task import need
import torch
from torch.nn import functional as F

def emit(k,v):print(k,json.dumps(v,allow_nan=False),flush=True)

SPEECH=('Hello! How are you today?','Explain why the sky appears blue in two sentences.','Write a friendly message thanking a colleague for their help.','Explain the difference between a list and a dictionary in Python.','Tell a short story about a lost key.','What would you say to someone learning a new skill?')

POP_SHA='fb210b8f072d819a14f1a220a387a1d190a48b6b687d254b814e28f6d9967aa6'

CORPUS_SHA={'train-00000-of-00004.parquet': '498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856', 'train-00001-of-00004.parquet': '5412c03df579fc7dd7d06c7f5249627d99d0621882fb8f2cd5c13582eb2a80f6', 'train-00002-of-00004.parquet': 'aefcac6571abf275b4e1629baa01f326c0fe279d35cd0349b7439319923815a7', 'train-00003-of-00004.parquet': 'c15edfca888c9924a626dad7b7f4e9f08d8f406f997ac13be46bc9be0a6192db', 'test-00000-of-00001.parquet': 'be6773dcce145f3918ff14237b1f765affa427b0b13f6a02d397e665ac908b9a'}

TRAIN_N=1024

TEST_N=64

MAX_QUERY=256

MAX_ANSWER=192

# Corpus access is opt-in. The original shard and population pins are unchanged.
DATA_ROOT=Path(os.environ['ELPIS_SMOLTALK_ROOT']) if os.environ.get('ELPIS_SMOLTALK_ROOT') else None

LANG_REFS=('I am doing well, thank you for asking.','The sky appears blue because air molecules scatter shorter blue wavelengths of sunlight more strongly.','Thank you for your help. I really appreciate your time and support.','A list is an ordered sequence of items, while a dictionary stores key-value pairs.','I lost my key on the way home, but a neighbor found it near the gate.','Keep practicing, ask questions, and learn from your mistakes.')

PROBES=(
 ('Is the Sun a star? Answer only yes or no.','yes','Is the Sun a planet? Answer only yes or no.','no'),
 ('Which is larger, 7 or 3? Answer with a single digit.','7','Which is smaller, 7 or 3? Answer with a single digit.','3'),
 ('What is the opposite of hot? Answer with one word.','cold','What is the opposite of cold? Answer with one word.','hot'),
 ('What color is fresh grass usually? Answer with one word.','green','What color is a ripe banana usually? Answer with one word.','yellow'),
 ('How many sides does a triangle have? Answer with a single digit.','3','How many sides does a square have? Answer with a single digit.','4'),
 ('Is water normally liquid at room temperature? Answer only yes or no.','yes','Is water normally solid at room temperature? Answer only yes or no.','no'),
 ('Which animal meows, a cat or a dog? Answer with one word.','cat','Which animal barks, a cat or a dog? Answer with one word.','dog'),
 ('Write the word red, and nothing else.','red','Write the word blue, and nothing else.','blue'),
)

def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def norm(s):return ' '.join(s.casefold().split())

def wire(s):return 'User: '+s+'\nAssistant: '

def row_case(row):
    msgs=row.get('messages') if isinstance(row,dict) else None
    if not isinstance(msgs,list) or len(msgs)!=2:return None
    if not all(isinstance(m,dict) for m in msgs) or [m.get('role') for m in msgs]!=['user','assistant']:return None
    p,a=(m.get('content') for m in msgs)
    if not isinstance(p,str) or not isinstance(a,str) or not p.strip() or not a.strip():return None
    # Do not silently truncate or remove content. Reject non-single-turn role markers/control bytes.
    if any(ord(c)<32 and c not in '\n\r\t' for c in p+a):return None
    if any(re.search(r'(?im)^\s*(?:user|assistant|system):',s) for s in (p,a)):return None
    try:pb,ab=wire(p).encode('utf-8','strict'),a.encode('utf-8','strict')
    except UnicodeError:return None
    if not 16<=len(pb)<=MAX_QUERY or not 16<=len(ab)<=MAX_ANSWER:return None
    return {'prompt':p,'reference':a}

def parquet_rows(p):
    import pyarrow.parquet as pq
    f=pq.ParquetFile(p);need('messages' in f.schema_arrow.names,'SmolTalk messages column missing: '+str(p))
    for batch in f.iter_batches(batch_size=32,columns=['messages'],use_threads=False):
        yield from batch.to_pylist()

def data_files(root):
    need(root is not None,'set ELPIS_SMOLTALK_ROOT to the exact pinned local corpus directory')
    train=sorted(root.glob('train-*.parquet'));test=sorted(root.glob('test-*.parquet'))
    need(len(train)==4 and len(test)==1,'expected four local train shards and one official test shard: '+str(root))
    need(all(p.is_file() and p.resolve().is_relative_to(root.resolve()) and 0<p.stat().st_size<=2*1024**3 for p in train+test),'corpus path/size admission')
    need(sum(p.stat().st_size for p in train+test)<=3*1024**3,'corpus total size bound')
    return train,test

def admit(train_files,test_files,reader=parquet_rows,train_n=TRAIN_N,test_n=TEST_N):
    need(train_n%len(train_files)==0 and test_n%len(test_files)==0,'shard allocation')
    # Exclude exact normalized sampled holdout prompt/answer and our manual probe panel from adapter training.
    seen_p={norm(p) for p in SPEECH};seen_a={norm(a) for a in LANG_REFS}
    for p,a,q,b in PROBES:seen_p.update((norm(p),norm(q)));seen_a.update((norm(a),norm(b)))
    # Short probe answers may match other rows; the min response length precludes them anyway.
    stats={};train=[];test=[]
    for files,out,quota,split in [(test_files,test,test_n//len(test_files),'test'),(train_files,train,train_n//len(train_files),'train')]:
        for p in files:
            count=Counter();it=iter(reader(p))
            try:
                for i,row in enumerate(it):
                    if i>=100000:break
                    count['scanned']+=1;x=row_case(row)
                    if x is None:count['rejected']+=1;continue
                    k,a=norm(x['prompt']),norm(x['reference'])
                    if k in seen_p or a in seen_a:count['duplicate']+=1;continue
                    seen_p.add(k);seen_a.add(a);out.append({**x,'source':p.name,'row':i,'split':split});count['accepted']+=1
                    if count['accepted']==quota:break
            finally:
                if hasattr(it,'close'):it.close()
            stats[p.name]=dict(count);emit('ADMISSION',{'file':p.name,**dict(count)})
            need(count['accepted']==quota,'bounded shard scan exhausted: '+p.name)
    need(len(train)==train_n and len(test)==test_n,'population census')
    return train,test,stats

def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()

def acquire(data,fixture=None):
    if fixture is None:
        try:import pyarrow.parquet as pq
        except ImportError as e:raise RuntimeError('Pinned Python lacks pyarrow; no installation attempted') from e
        tr,te=data_files(DATA_ROOT)
        hashes={}
        for p in tr+te:
            hashes[p.name]=file_sha(p);need(hashes[p.name]==CORPUS_SHA[p.name],'SmolTalk shard hash mismatch: '+p.name);emit('CORPUS_HASH',{'file':p.name,'sha256':hashes[p.name]})
        need(hashes==CORPUS_SHA,'historical corpus authority')
        train,test,stats=admit(tr,te);pop=digest([train,test]);need(pop==POP_SHA,'historical R62A admission mismatch')
        data['corpus']={'authority':'R62A exact admitted population','sha256':hashes,'population_sha':pop,'admission':stats}
    else:
        train,test=fixture;data['corpus']={'authority':'LOCAL MOCK ONLY','population_sha':digest([train,test])}
    need(not ({norm(x['prompt']) for x in train}&{norm(x['prompt']) for x in test}),'prompt overlap')
    need(not ({norm(x['reference']) for x in train}&{norm(x['reference']) for x in test}),'response overlap')
    data['corpus'].update(train_cases=len(train),test_cases=len(test),train_prompt_bytes=sum(len(wire(x['prompt']).encode()) for x in train),train_response_bytes=sum(len(x['reference'].encode()) for x in train),test_prompt_bytes=sum(len(wire(x['prompt']).encode()) for x in test),test_response_bytes=sum(len(x['reference'].encode()) for x in test))
    counts=Counter(b for x in train for b in x['reference'].encode());den=sum(counts.values())+256
    data['corpus']['response_unigram_bpb']=sum(-math.log2((counts[b]+1)/den) for x in test for b in x['reference'].encode())/data['corpus']['test_response_bytes']
    return train,test

def pack(rows):
    p=[list(wire(x['prompt']).encode()) for x in rows];a=[list(x['reference'].encode()) for x in rows];n=max(len(x)+len(y)+1 for x,y in zip(p,a));x=torch.full((len(rows),n),258,dtype=torch.long);y=x.clone();pm=torch.zeros_like(x,dtype=torch.bool);am=pm.clone();em=pm.clone()
    for i,(u,v) in enumerate(zip(p,a)):
        seq=[256,*u,*v,257];L=len(seq)-1;x[i,:L]=torch.tensor(seq[:-1]);y[i,:L]=torch.tensor(seq[1:]);pm[i,:len(u)]=True;am[i,len(u):len(u)+len(v)]=True;em[i,L-1]=True
    need(torch.equal(pm|am|em,y.ne(258)) and not bool((pm&am).any()),'language target masks');return x,y,pm,am,em

def forward(m,x,s=None):
    if s is None:s=m.new_state(len(x))
    z=[m.encode(c,s) for c in x.split(m.g.chunk,1)];return m.readout(torch.cat(z,1)),s

def objective(m,rows):
    x,y,pm,am,em=pack(rows);z,s=forward(m,x);need(s.position==x.shape[1],'real byte position');loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
    # Balanced prompt and answer objectives, EOS included in answer supervision.
    return .5*loss[pm].mean()+.5*loss[am|em].mean(),int((pm|am).sum()),int(em.sum())

def causality_check(m,rows):
    x,y,pm,am,em=pack(rows)
    cut=min(17,x.shape[1]-1);other=x.clone();other[:,cut:]=(other[:,cut:]+73)%256
    with torch.no_grad():
        a,_=forward(m,x);b,_=forward(m,other)
    d=float((a[:,:cut]-b[:,:cut]).abs().max());need(torch.allclose(a[:,:cut],b[:,:cut],atol=2e-5,rtol=2e-5),'future input affected prior byte logits');return d

def score_answer(m,row,mode='FULL',donor=None):
    p=[256,*wire((donor or row)['prompt']).encode()];a=list(row['reference'].encode());s=m.new_state(1)
    for c in torch.tensor([p[:-1]]).split(m.g.chunk,1):m.encode(c,s)
    if mode in ('ZERO_CELL','RESET'):
        blank=m.new_state(1);s.cells=blank.cells
        if mode=='RESET':s.tails=blank.tails
    logits,_=forward(m,torch.tensor([[p[-1],*a]]),s);target=torch.tensor([*a,257]);loss=F.cross_entropy(logits[0],target,reduction='none');return loss[:-1],int(logits[0,-1].argmax()==257),float(loss[-1])

def greedy(m,row,cap=96):
    p=torch.tensor([[256,*wire(row['prompt']).encode()]]);s=m.new_state(1)
    for c in p.split(m.g.chunk,1):z=m.encode(c,s)
    out=[];eos=False;invalid=False
    for _ in range(cap+1):
        k=int(m.readout(z[:,-1]).argmax(-1))
        if k==257:eos=True;break
        if not 0<=k<256:invalid=True;break
        if len(out)==cap:break
        out.append(k);z=m.encode(torch.tensor([[k]]),s)
    b=bytes(out);grams=[b[i:i+8] for i in range(max(0,len(b)-7))]
    try:b.decode('utf-8','strict');valid_utf8=True
    except UnicodeError:valid_utf8=False
    return {'bytes':len(b),'eos':eos,'invalid_special':invalid,'utf8':valid_utf8,'cap':len(b)==cap and not eos,'exact':eos and b==row['reference'].encode(),'repeat8':1-len(set(grams))/len(grams) if grams else 0.,'repeat8_eligible':bool(grams),'preview':b[:64].decode('utf-8','replace')}

def evaluate(m,rows):
    m.eval();n=0;prompt_n=0;prompt_loss=0.;full=zero=reset=first=first_zero=first_reset=eos_loss=0.;first_n=eos=0;pos_zero=pos_reset=0;bylen=defaultdict(list)
    for i,x in enumerate(rows):bylen[len(wire(x['prompt']).encode())].append(i)
    donors={i:ids[(j+1)%len(ids)] for ids in bylen.values() if len(ids)>1 for j,i in enumerate(ids)}
    swap=swap_full=0.;swap_n=swap_pos=0;g=[]
    with torch.no_grad():
        for off in range(0,len(rows),4):
            x,y,pm,am,em=pack(rows[off:off+4]);z,_=forward(m,x);l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y);prompt_loss+=float(l[pm].sum());prompt_n+=int(pm.sum())
        for i,row in enumerate(rows):
            a,e,el=score_answer(m,row);b,_,_=score_answer(m,row,'ZERO_CELL');c,_,_=score_answer(m,row,'RESET');k=min(16,len(a));n+=len(a);first_n+=k;full+=float(a.sum());zero+=float(b.sum());reset+=float(c.sum());first+=float(a[:k].sum());first_zero+=float(b[:k].sum());first_reset+=float(c[:k].sum());eos+=e;eos_loss+=el;pos_zero+=int(b.mean()>a.mean());pos_reset+=int(c.mean()>a.mean())
            if i in donors:
                d=rows[donors[i]];need(len(wire(d['prompt']).encode())==len(wire(row['prompt']).encode()) and norm(d['prompt'])!=norm(row['prompt']),'matched wrong prompt');w,_,_=score_answer(m,row,donor=d);swap+=float(w.sum());swap_full+=float(a.sum());swap_n+=len(a);swap_pos+=int(w.mean()>a.mean())
        for row in rows[:16]:g.append(greedy(m,row))
    f=math.log(2);ng=len(g);elig=sum(x['repeat8_eligible'] for x in g)
    return {'cases':len(rows),'response_bytes':n,'prompt_bpb':prompt_loss/prompt_n/f,'answer_bpb':full/n/f,'zero_cells_bpb':zero/n/f,'reset_bpb':reset/n/f,'first16_bytes':first_n,'first16_bpb':first/first_n/f,'first16_zero_cells_bpb':first_zero/first_n/f,'first16_reset_bpb':first_reset/first_n/f,'positive_zero_cell_gain_cases':pos_zero,'positive_reset_gain_cases':pos_reset,'same_length_wrong_prompt_cases':len(donors),'wrong_prompt_bytes':swap_n,'matched_correct_bpb':swap_full/swap_n/f if swap_n else None,'matched_wrong_bpb':swap/swap_n/f if swap_n else None,'positive_wrong_prompt_gain_cases':swap_pos,'eos_top1_teacher':eos,'eos_nll':eos_loss/len(rows),'greedy':{'cases':ng,'mean_bytes':sum(x['bytes'] for x in g)/ng,'repeat8_eligible':elig,'mean_repeat8':sum(x['repeat8'] for x in g)/elig if elig else None,**{k:sum(x[k] for x in g) for k in ('eos','invalid_special','utf8','cap','exact')},'bounded_output_previews':[x['preview'] for x in g[:2]]}}
