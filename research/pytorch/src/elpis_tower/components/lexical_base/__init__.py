"""Append-only volatile trigram index with immutable sorted runs. No eviction policy."""
import numpy as np
import torch
from elpis_tower.config import CONTEXT_CAPACITIES, CONTEXT_RESERVE
PAGE=32; LIMIT=32; SHIFT=17; MASK=(1<<SHIFT)-1; RESERVE=CONTEXT_RESERVE

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def grams(a):
    a=np.asarray(a,dtype=np.uint32)
    return (a[..., :-2]*259+a[...,1:-1])*259+a[...,2:]

def posting_shift(capacity):
    need(capacity in CONTEXT_CAPACITIES,'capacity')
    return max(SHIFT,(capacity//PAGE-1).bit_length())

def packed(a,first,shift=SHIFT):
    ids=np.arange(first,first+len(a),dtype=np.uint64)
    return np.unique((grams(a).astype(np.uint64)<<shift)|ids[:,None])

class Budget:
    def __init__(self,capacity,instructions,history,*,pinned=False):
        need(capacity in CONTEXT_CAPACITIES,'reserve requires supported capacity')
        need(instructions>=0 and history>=0 and instructions%PAGE==history%PAGE==0,'aligned initial regions')
        self.capacity=capacity;self.instructions=instructions;self.history=history;self.origin=instructions if pinned else 0
        self.rolling_capacity=capacity-(instructions if pinned else 0)
        self.free_floor=max(0,RESERVE-instructions);self.end=instructions+history
        self.check(self.end)
    def check(self,end):
        need(self.origin<=end<=self.origin+self.rolling_capacity-self.free_floor,'PROTECTED_RESERVE: explicit capacity action required')
    def plan(self,count,sealed_end):
        """Smallest page-aligned eviction that admits count; no state mutation."""
        need(type(count) is int and count>0,'positive admission length')
        need(type(sealed_end) is int and self.origin<=sealed_end<=self.end and sealed_end%PAGE==0,'sealed extent')
        target=max(self.origin,((self.end+count+self.free_floor-self.rolling_capacity+PAGE-1)//PAGE)*PAGE)
        need(target<=sealed_end and target<self.end,'insufficient sealed history for requested budget')
        return target
    def admit(self,position,count):
        need(position==self.end and count>0,'nonsequential budget');self.check(position+count)
    def commit(self,position,count):
        self.admit(position,count);self.end+=count

class Index:
    def __init__(self,initial,capacity):
        need(capacity in CONTEXT_CAPACITIES,'capacity');self.capacity=capacity;self.end=0;self.shift=posting_shift(capacity);self.mask=(1<<self.shift)-1
        self.base=np.empty(0,np.uint64);self.runs={};self.append(initial,initial=True)
    def append(self,x,*,initial=False):
        need(x.device.type=='cpu' and x.dtype==torch.long and x.ndim==2 and x.shape[0]==1 and x.shape[1]%PAGE==0,'aligned pages')
        n=x.shape[1];need(self.end+n<=self.capacity,'index capacity');need(not n or (int(x.min())>=0 and int(x.max())<259),'token range')
        if not n:return
        a=x.numpy().reshape(-1,PAGE);first=self.end//PAGE
        if initial:
            need(self.end==0 and not self.runs,'initial index only');self.base=np.concatenate([packed(a[i:i+4096],first+i,self.shift) for i in range(0,len(a),4096)]);self.base.sort()
        else:
            for i in range(len(a)):
                run=packed(a[i:i+1],first+i,self.shift);level=0
                while level in self.runs:
                    run=np.concatenate((self.runs.pop(level),run));run.sort();level+=1
                self.runs[level]=run
        self.end+=n
    @property
    def nbytes(self):return self.base.nbytes+sum(a.nbytes for a in self.runs.values())
    def select(self,query,oldest=0):
        need(query.dtype==torch.long and query.device.type=='cpu' and query.ndim==2 and query.shape[0]==1,'query')
        first=min(self.end//PAGE,max(0,(int(oldest)+PAGE-1)//PAGE));live=self.end//PAGE-first
        if not live:return torch.empty(0,dtype=torch.long),0
        scores=np.zeros(self.end//PAGE,np.float64);visits=0;arrays=[self.base,*self.runs.values()]
        for k in np.unique(grams(query[0].numpy())):
            low=int(k)<<self.shift;high=(int(k)+1)<<self.shift;hits=[]
            for a in arrays:
                l,r=np.searchsorted(a,[low,high]);p=(a[l:r]&self.mask).astype(np.int64);visits+=len(p);p=p[p>=first]
                if len(p):hits.append(p)
            if hits:
                ids=np.concatenate(hits);scores[ids]+=np.log1p(live/len(ids))
        ids=np.flatnonzero(scores>0);order=np.lexsort((ids,-scores[ids]));ids=ids[order[:LIMIT]]
        return torch.from_numpy(np.sort(ids)*PAGE),visits

