"""Bounded exact typed-chain checker. Conditional on independently supplied typed facts.
No semantic parser, search, or source authentication inside tensor operator.
Columns: identity, reference (0 terminal), physical offset, role (1 link,2 terminal),
field handle (0 absent), witness_ok (0/1), explicit_operator (0/1).
All inactive rows must be zero. Goal [root handle, field handle].
"""
import torch
from torch import nn

class ProofKernel(nn.Module):
    def forward(self, facts, length, goal):
        n=facts.shape[1]
        i=torch.arange(n,device=facts.device)[None,:]
        active=i<length[:,None]
        last=i==length[:,None]-1
        link=active & ~last
        ident,ref,at,role,field,witness,explicit=facts.unbind(-1)
        bound=(length>=1)&(length<=n)&(goal[:,0]>0)&(goal[:,1]>0)
        valid_rows=(~active | ((ident>0)&(at>=0)&(at%32==0))).all(1)
        padding=(active[:,:,None] | (facts==0)).all(2).all(1)
        root=ident[:,0]==goal[:,0]
        links=(~link | ((role==1)&(ref>0)&(field==0)&(witness==0)&(explicit==0))).all(1)
        adjacency=(~link[:,:-1] | (ref[:,:-1]==ident[:,1:])).all(1)
        pairs=active[:,:,None]&active[:,None,:]&(i[:,:,None]!=i[:,None,:])
        unique=(~pairs | ((ident[:,:,None]!=ident[:,None,:])&(at[:,:,None]!=at[:,None,:]))).all(2).all(1)
        terminal=(~last | ((role==2)&(ref==0)&(field==goal[:,1,None])&(witness==1)&((explicit==0)|(explicit==1)))).all(1)
        structural=bound&valid_rows&padding&root&links&adjacency&unique&terminal
        strong=structural & (last & (explicit==1)).any(1)
        return structural,strong

def reference(rows,length,goal):
    if not 1<=length<=len(rows) or min(goal)<=0:return False,False
    a=rows[:length]
    if any(any(r) for r in rows[length:]):return False,False
    if any(r[0]<=0 or r[2]<0 or r[2]%32 for r in a):return False,False
    if a[0][0]!=goal[0] or len({r[0] for r in a})!=length or len({r[2] for r in a})!=length:return False,False
    for r,s in zip(a,a[1:]):
        if r[1]<=0 or r[1]!=s[0] or r[3:]!=[1,0,0,0]:return False,False
    r=a[-1]
    ok=r[1]==0 and r[3:6]==[2,goal[1],1] and r[6] in (0,1)
    return ok,ok and r[6]==1

