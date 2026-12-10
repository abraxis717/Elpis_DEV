"""Exact stable top-k, no approximation. Vectorized authenticated gather geometry.
Serial use only, no out-of-band storage mutation guarantee.
"""
import torch
from elpis_tower.interfaces.candidates import PAGE,OVERLAP,LIMIT

def exact_topk(scores,eligible,k=LIMIT):
    if scores.ndim!=1 or eligible.shape!=scores.shape or eligible.dtype!=torch.bool or k<0:raise ValueError('rank geometry')
    if not bool(torch.isfinite(scores).all()):raise ValueError('nonfinite address scores')
    k=min(k,int(eligible.sum()))
    if k==0:return torch.empty(0,dtype=torch.long,device=scores.device)
    masked=scores.masked_fill(~eligible,-torch.inf)
    vals,ids=torch.topk(masked,k,sorted=False)
    cutoff=vals.min()
    # topk does not promise stable ties: recover the lowest absolute ids at cutoff.
    above=ids[vals>cutoff]
    tied=torch.nonzero(eligible & (scores==cutoff),as_tuple=True)[0][:k-len(above)]
    small=torch.cat((above,tied)).sort().values
    return small[torch.argsort(scores[small],descending=True,stable=True)]

def gather_pages(ids,end,read,*,oldest=0):
    if ids.device.type!='cpu' or ids.ndim!=1 or ids.dtype!=torch.long or type(oldest)!=int or oldest<0 or oldest%PAGE or end<oldest or end%PAGE or len(ids)>LIMIT:raise ValueError('batch address geometry')
    if not len(ids):
        return torch.empty((0,PAGE+OVERLAP),dtype=torch.long),torch.empty((0,PAGE+OVERLAP),dtype=torch.bool)
    if not bool(((ids>=oldest)&(ids%PAGE==0)&(ids+PAGE<=end)).all()) or len(ids.unique())!=len(ids):raise ValueError('batch address extent')
    pos=ids[:,None]+torch.arange(-OVERLAP,PAGE)
    valid=pos>=oldest
    tokens=read(pos.clamp_min(oldest))
    if tokens.shape!=pos.shape or tokens.dtype!=torch.long:raise ValueError('batch read geometry')
    return tokens.masked_fill(~valid,258),valid

