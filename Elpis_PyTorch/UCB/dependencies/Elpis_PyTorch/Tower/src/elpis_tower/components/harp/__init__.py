"""R9K: right-owned boundary trigrams; partial tail is read from raw authority on demand."""
import numpy as np
import torch
from elpis_tower.components.lexical_base import Budget, grams, need, PAGE, LIMIT, SHIFT, MASK, RESERVE, posting_shift
from elpis_tower.config import CONTEXT_CAPACITIES

class Index:
    def __init__(self,x,capacity):
        need(capacity in CONTEXT_CAPACITIES,'capacity');self.capacity=capacity;self.end=0;self.shift=posting_shift(capacity);self.mask=(1<<self.shift)-1
        self.base=np.empty(0,np.uint64);self.runs={};self.last=np.empty(0,np.uint32)
        self.append(x,initial=True)
    def append(self,x,*,initial=False):
        need(x.device.type=='cpu' and x.dtype==torch.long and x.ndim==2 and x.shape[0]==1 and x.shape[1]%PAGE==0,'aligned index append')
        n=x.shape[1];need(self.end+n<=self.capacity,'capacity');need(not n or (int(x.min())>=0 and int(x.max())<259),'token range')
        if not n:return
        a=x.numpy().reshape(-1).astype(np.uint32);first=self.end//PAGE
        # All grams are owned by the page containing their last byte.
        def pack(lo,hi):
            v=a[max(0,lo*PAGE-2):hi*PAGE]
            if lo==0:v=np.concatenate((self.last,v))
            g=grams(v).astype(np.uint64)
            start=lo*PAGE-(len(self.last) if lo==0 else 2)
            ids=(np.arange(start+2,hi*PAGE,dtype=np.int64)//PAGE+first).astype(np.uint64)
            need(len(ids)==len(g),'posting geometry');return np.unique((g<<self.shift)|ids)
        if initial:
            need(self.end==0 and not self.runs,'initial');self.base=np.concatenate([pack(i,min(i+4096,n//PAGE)) for i in range(0,n//PAGE,4096)]);self.base.sort()
        else:
            for i in range(n//PAGE):
                run=pack(i,i+1);level=0
                while level in self.runs:
                    run=np.concatenate((self.runs.pop(level),run));run.sort();level+=1
                self.runs[level]=run
        self.end+=n;self.last=a[-2:].copy()
    @property
    def nbytes(self):return self.base.nbytes+self.last.nbytes+sum(a.nbytes for a in self.runs.values())
    def select(self,query,tail,oldest=0,*,eligible_end=None,exclude=(),ranked=False):
        need(query.dtype==tail.dtype==torch.long and query.device.type==tail.device.type=='cpu' and query.ndim==tail.ndim==2 and query.shape[0]==tail.shape[0]==1,'query/tail geometry')
        need(0<=tail.shape[1]<PAGE and self.end+tail.shape[1]<=self.capacity,'tail boundary')
        need(oldest==0,'append-only index requires no eviction')
        live=self.end//PAGE+bool(tail.numel());scores=np.zeros(live,np.float64);visits=0
        if not live:return torch.empty(0,dtype=torch.long),0
        overlay=np.unique(grams(np.concatenate((self.last,tail.numpy().reshape(-1).astype(np.uint32))))) if tail.numel() else np.empty(0,np.uint32)
        arrays=[self.base,*self.runs.values()]
        keys=np.unique(grams(query[0].numpy())).astype(np.uint64)
        # Match posting dtype; batch all search bounds once per sorted run.
        bounds=np.stack((keys<<np.uint64(self.shift),(keys+np.uint64(1))<<np.uint64(self.shift)),axis=1)
        ranges=[np.searchsorted(a,bounds) for a in arrays]
        for i,k in enumerate(keys):
            hits=[]
            for a,locations in zip(arrays,ranges):
                l,r=locations[i];p=(a[l:r]&self.mask).astype(np.int64);visits+=len(p)
                if len(p):hits.append(p)
            if len(overlay) and k in overlay:hits.append(np.array([live-1],dtype=np.int64));visits+=1
            if hits:
                ids=np.concatenate(hits);scores[ids]+=np.log1p(live/len(ids))
        if eligible_end is not None:
            need(type(eligible_end) is int and 0<=eligible_end<=self.end and eligible_end%PAGE==0,'eligible archive extent')
            scores[eligible_end//PAGE:]=0
        for at in exclude:
            need(type(at) is int and 0<=at<self.end and at%PAGE==0,'excluded address')
            scores[at//PAGE]=0
        ids=np.flatnonzero(scores>0);order=np.lexsort((ids,-scores[ids]));ids=ids[order[:LIMIT]]
        return torch.from_numpy((ids if ranked else np.sort(ids))*PAGE),visits



def select_regions(query, regions, *, exclude=(), ranked=False):
    """One exact lexical ranking across disjoint absolute regions, no cross-gap trigrams.
    regions: (index, tail, absolute origin, local eligible end).
    """
    keys=np.unique(grams(query[0].numpy())).astype(np.uint64)
    counts=[idx.end//PAGE+bool(tail.numel()) for idx,tail,_,_ in regions]
    live=sum(counts);scores=np.zeros(live,np.float64);visits=0;offset=0;spec=[];absolute=[]
    for (idx,tail,origin,eligible),n in zip(regions,counts):
        arrays=[idx.base,*idx.runs.values()]
        bounds=np.stack((keys<<np.uint64(idx.shift),(keys+np.uint64(1))<<np.uint64(idx.shift)),axis=1)
        ranges=[np.searchsorted(a,bounds) for a in arrays]
        overlay=np.unique(grams(np.concatenate((idx.last,tail.numpy().reshape(-1).astype(np.uint32))))) if tail.numel() else np.empty(0,np.uint32)
        spec.append((idx,arrays,ranges,overlay,offset,n,eligible))
        absolute.append(origin+np.arange(n,dtype=np.int64)*PAGE);offset+=n
    for i,k in enumerate(keys):
        hits=[]
        for idx,arrays,ranges,overlay,off,n,_ in spec:
            for a,locations in zip(arrays,ranges):
                l,r=locations[i];p=(a[l:r]&idx.mask).astype(np.int64);visits+=len(p)
                if len(p):hits.append(p+off)
            if len(overlay) and k in overlay:hits.append(np.array([off+n-1],dtype=np.int64));visits+=1
        if hits:
            ids=np.concatenate(hits);scores[ids]+=np.log1p(live/len(ids))
    addresses=np.concatenate(absolute)
    for _,_,_,_,off,n,eligible in spec:
        if eligible is not None:scores[off+eligible//PAGE:off+n]=0
    if exclude:scores[np.isin(addresses,exclude)]=0
    ids=np.flatnonzero(scores>0);order=np.lexsort((addresses[ids],-scores[ids]));out=addresses[ids[order[:LIMIT]]]
    return torch.from_numpy(out if ranked else np.sort(out)),visits
