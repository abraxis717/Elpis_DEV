"""Bounded full-fixture snapshot and original-objective verifier.
The caller supplies immutable trusted bytes, not neural/parser-generated facts.
No claim of arbitrary language semantics or live-context authentication.
"""
import re, hashlib
from collections import defaultdict
from elpis_tower.components.proof_kernel import ProofKernel

PAGE=32; MAX_PAGES=16; MAX_HOPS=8
QUERY=re.compile(rb'Key ([A-Z]{5}) ([a-z]+): ')

def need(ok,msg):
    if not ok: raise ValueError(msg)

def handle(s):
    need(type(s) is str and len(s)==5 and all('A'<=c<='Z' for c in s),'identity handle')
    a=0
    for c in s:a=26*a+ord(c)-65
    return a+1

class Snapshot:
    def __init__(self, raw, query, parse):
        need(type(raw) is bytes and 0<len(raw)<=PAGE*MAX_PAGES and len(raw)%PAGE==0,'snapshot geometry')
        need(type(query) is bytes and len(query)<=32,'query geometry')
        q=QUERY.fullmatch(query);need(q is not None,'query grammar')
        self.root,self.field=(x.decode('ascii') for x in q.groups())
        self.raw=raw;self.query=query;self.parse=parse
        self.records={a:parse(raw[a:a+PAGE],a) for a in range(0,len(raw),PAGE)}
        self.ids=defaultdict(list)
        for r in self.records.values():
            if r['kind'] in ('REFERENCE','TERMINAL'):self.ids[r['identity']].append(r)
        # Collision-free field handles scoped to this snapshot AND independent query.
        fields=sorted({self.field}|{b['field'] for r in self.records.values() for b in r['bindings']})
        self.fields={f:i+1 for i,f in enumerate(fields)}
        self.digest=hashlib.sha256(raw).hexdigest();self.query_digest=hashlib.sha256(query).hexdigest()
    def record_matches(self,r):
        return type(r) is dict and type(r.get('record')) is int and r['record'] in self.records and self.records[r['record']]==r
    def trace_matches(self,row):
        path=row['path'];obs=row['observations'];attr=row['attribution']
        if len(path)!=len(obs) or len(path)>MAX_HOPS or len(set(path))!=len(path):return False
        if not all(type(a) is int and self.record_matches(o['record']) and o['record']['record']==a for a,o in zip(path,obs,strict=True)):return False
        for i,x in enumerate(attr):
            if i>=len(path) or not self.record_matches(x['source']) or x['source']['record']!=path[i]:return False
            c=x['candidates'];addrs=[r['record'] for r in c]
            if not 1<=len(c)<=32 or len(addrs)!=len(set(addrs)) or not all(self.record_matches(r) for r in c) or x['winner'] not in addrs:return False
            if x.get('followed') is True and (i+1>=len(path) or x['winner']!=path[i+1]):return False
        return True
    def resolve(self):
        # Unknown grammar anywhere prevents a full-snapshot uniqueness claim.
        if any(r['kind']=='UNRESOLVED' for r in self.records.values()):return 'UNRESOLVED_SOURCE_GRAMMAR',[],None
        expected=self.root;seen=set();path=[]
        for _ in range(MAX_HOPS):
            if expected in seen:return 'CYCLE',path,None
            choices=self.ids.get(expected,[])
            if len(choices)!=1:return ('IDENTITY_ABSENT' if not choices else 'IDENTITY_AMBIGUOUS'),path,None
            r=choices[0];seen.add(expected);path.append(r['record'])
            if r['kind']=='REFERENCE':expected=r['reference'];continue
            b=[b for b in r['bindings'] if b['field']==self.field]
            if len(b)!=1:return ('FIELD_ABSENT' if not b else 'FIELD_AMBIGUOUS'),path,None
            lo,hi=b[0]['value'];op=b[0]['gap'].strip()
            if not r['record']<=lo<hi<=r['record']+PAGE:return 'WITNESS_GEOMETRY',path,None
            explicit=op in ('=',':')
            if not explicit and op not in ('','-'):return 'UNRESOLVED_OPERATOR',path,None
            return ('EXPLICIT' if explicit else 'WEAK'),path,dict(absolute_start=lo,absolute_end=hi,bytes=list(self.raw[lo:hi]),tentative=False)
        return 'BUDGET',path,None
    def certificate(self,row):
        if not self.trace_matches(row):return None,'TRACE_SOURCE_MISMATCH'
        e=row['outcome']['emission'];status,path,w=self.resolve()
        if e is None:return None,status
        if w is None:return None,status
        if row['path']!=path:return None,'OBJECTIVE_PATH_MISMATCH'
        if len(row['attribution'])!=len(path)-1 or any(x.get('followed') is not True for x in row['attribution']):return None,'TRACE_EDGE_GEOMETRY'
        if e.get('tentative') or any(e.get(k)!=w[k] for k in ('absolute_start','absolute_end','bytes')):return None,'OBJECTIVE_WITNESS_MISMATCH'
        facts=[]
        for a in path:
            r=self.records[a]
            facts.append([handle(r['identity']),handle(r['reference']) if r['reference'] else 0,a,1 if r['kind']=='REFERENCE' else 2,0,0,0])
        # Field is read from the independently parsed source binding, goal from the query.
        terminal=self.records[path[-1]]
        b=[b for b in terminal['bindings'] if b['value']==[e['absolute_start'],e['absolute_end']]]
        if len(b)!=1:return None,'WITNESS_BINDING_AMBIGUOUS'
        facts[-1][4:]=[self.fields[b[0]['field']],1,int(status=='EXPLICIT')]
        return (facts+[[0]*7 for _ in range(MAX_HOPS-len(facts))],len(facts),[handle(self.root),self.fields[self.field]]),status

