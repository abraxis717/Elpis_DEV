from dataclasses import dataclass
import torch

PAGE=32
LIMIT=32
OVERLAP=2

@dataclass(frozen=True)
class Candidates:
    # Absolute owned page starts; [N,34] raw windows with left overlap.
    starts: torch.Tensor
    tokens: torch.Tensor
    valid: torch.Tensor
    oldest: int=0
    pinned_end: int=0
    def check(self,position,vocab):
        n=self.starts.numel()
        if not (type(self.oldest)==int and self.oldest>=0 and self.oldest%PAGE==0 and self.oldest<=position and self.starts.dtype==torch.long and self.starts.ndim==1 and 0<=n<=LIMIT and self.tokens.dtype==torch.long and self.tokens.shape==(n,PAGE+OVERLAP) and self.valid.dtype==torch.bool and self.valid.shape==self.tokens.shape and self.starts.device==self.tokens.device==self.valid.device):
            raise ValueError('candidate geometry')
        if type(self.pinned_end)!=int or not 0<=self.pinned_end<=self.oldest or self.pinned_end%PAGE:raise ValueError("pinned extent")
        if n:
            if not (bool(((self.starts>=self.oldest)|((self.starts>=0)&(self.starts+PAGE<=self.pinned_end))).all()) and bool((self.starts%PAGE==0).all()) and bool((self.starts+PAGE<=position).all()) and self.starts.unique().numel()==n and bool(self.valid[:,OVERLAP:].all()) and bool(((self.tokens>=0)&(self.tokens<vocab)).all())):raise ValueError('invalid/causally ineligible candidate')
            lower=torch.where(self.starts<self.pinned_end,0,self.oldest)
            expected=self.starts[:,None]+torch.arange(-OVERLAP,PAGE,device=self.starts.device)[None,:]>=lower[:,None]
            if not torch.equal(self.valid,expected):raise ValueError('invalid overlap mask')
        return self
    def without(self,visited):
        keep=torch.ones_like(self.starts,dtype=torch.bool)
        for at in visited:keep &= self.starts!=at
        return Candidates(self.starts[keep],self.tokens[keep],self.valid[keep],self.oldest,self.pinned_end)
    def to(self,device):return Candidates(self.starts.to(device),self.tokens.to(device),self.valid.to(device),self.oldest,self.pinned_end)

