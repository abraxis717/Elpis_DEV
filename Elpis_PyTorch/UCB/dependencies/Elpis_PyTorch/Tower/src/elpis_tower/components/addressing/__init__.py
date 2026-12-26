"""Bounded learned address proposal bank. Four anchors/page, no lexical admission requirement.
Not qualified semantic recall, full HARP, native APRA parity, or a production index.
"""
import torch
from torch import nn
from torch.nn import functional as F
from elpis_tower.config import MAX_CONTEXT, CONTEXT_RESERVE, AddressGeometry
from torch.utils.checkpoint import checkpoint
from elpis_tower.interfaces.candidates import Candidates, PAGE, OVERLAP, LIMIT
from elpis_tower.components.exact_selection import exact_topk, gather_pages

ANCHORS=4
KEY=64
CHUNK=512
TRAIN_MAX_PAGES=(MAX_CONTEXT-CONTEXT_RESERVE)//PAGE
CHECKPOINT_THRESHOLD=512

class Addressing(nn.Module):
    def __init__(self,dim,geometry=None):
        super().__init__()
        self.geometry=geometry if geometry is not None else AddressGeometry()
        g=self.geometry
        if PAGE%g.anchors:raise ValueError('anchors must divide PAGE')
        self.token=nn.Linear(dim,g.token_width,bias=False)
        self.order=nn.Parameter(torch.ones(PAGE//g.anchors,g.token_width))
        self.page=nn.Sequential(nn.Linear(g.token_width,g.page_hidden),nn.SiLU(),nn.Linear(g.page_hidden,g.key_width))
        self.query=nn.Sequential(nn.Linear(dim+g.token_width+16,g.query_hidden),nn.SiLU(),nn.Linear(g.query_hidden,g.key_width))
    @torch.no_grad()
    def reset_from_seed(self,seed):
        gen=torch.Generator(device=self.order.device).manual_seed(seed)
        for name,p in self.named_parameters():
            if name=='order':p.normal_(1.,.1,generator=gen)
            elif name.endswith('bias'):p.zero_()
            else:p.normal_(0.,.02,generator=gen)
    def table(self,embedding):return self.token(embedding.weight)
    def encode_pages(self,archive,table):
        if archive.ndim!=2 or archive.shape[0]!=1 or archive.numel()%PAGE or archive.dtype!=torch.long or archive.numel()>MAX_CONTEXT:raise ValueError('archive geometry')
        if archive.numel() and not (0<=int(archive.min())<=int(archive.max())<table.shape[0]):raise ValueError('archive range')
        g=self.geometry
        pages=archive.reshape(-1,PAGE)
        if not len(pages):return table.new_empty((0,g.anchors,g.key_width),dtype=torch.float32)
        def encode_chunk(p,table):
            x=table[p.to(table.device)].reshape(-1,g.anchors,PAGE//g.anchors,g.token_width)
            anchors=(x*self.order).mean(2)+x.mean((1,2))[:,None,:]
            return F.normalize(self.page(anchors).float(),dim=-1,eps=1e-8)
        # Store only anchor outputs and replay bounded encoder chunks on backward.
        # All eligible pages participate; no gold-page substitution or detached negatives.
        replay=torch.is_grad_enabled() and len(pages)>CHECKPOINT_THRESHOLD
        out=[checkpoint(encode_chunk,p,table,use_reentrant=False) if replay else encode_chunk(p,table) for p in pages.split(CHUNK)]
        return torch.cat(out,0)
    def score(self,z,address,seed,table,bank):
        if z.ndim!=3 or z.shape[:2]!=(1,1) or address.shape!=(1,1,16) or seed.ndim!=1 or not 1<=seed.numel()<=256:raise ValueError('query geometry')
        summary=table[seed.to(table.device)].mean(0)[None,None]
        q=F.normalize(self.query(torch.cat((z,summary.to(z.dtype),address.to(z.dtype)),-1)).float(),dim=-1,eps=1e-8).reshape(self.geometry.key_width)
        return (bank@q).amax(-1)

class AddressProvider:
    latent_aware=True
    def __init__(self,model,archive,query,read,lexical,*,read_many=None):
        self.model=model;self.query=query;self.read=read;self.lexical=lexical;self.read_many=read_many
        self.origin=0;self.pinned_end=0;self.end=archive.numel();self.table=model.addressing.table(model.embed)
        self.bank=model.addressing.encode_pages(archive,self.table)
        self.ids=torch.arange(len(self.bank),device=self.bank.device,dtype=torch.long)*PAGE
        self.builds=1;self.calls=0
        self.stamp=self._stamp()
    def _stamp(self):return (self.origin,self.pinned_end,self.end,tuple((id(x),x.data_ptr(),x._version) for x in (self.table,self.bank,self.ids)))
    def contains(self,at):
        return at%PAGE==0 and (0<=at<self.pinned_end or self.origin<=at<self.end)
    def row(self,at):
        if not self.contains(at):raise ValueError("address extent")
        return at//PAGE if at<self.pinned_end else (at-self.origin+self.pinned_end)//PAGE
    def __call__(self,seed,visited,z,address):
        if self._stamp()!=self.stamp:raise RuntimeError("STALE_ADDRESS_BANK")
        self.calls+=1
        q=self.query().reshape(-1) if seed is None else seed
        scores=self.model.addressing.score(z,address,q,self.table,self.bank) if len(self.bank) else self.bank.new_empty((0,))
        eligible=torch.ones(len(self.bank),device=self.bank.device,dtype=torch.bool)
        for at in visited:
            eligible[self.row(at)]=False
        lex=self.lexical(q[None].cpu(),visited).tolist()
        if len(lex)!=len(set(lex)) or any(not self.contains(at) or at in visited for at in lex):raise RuntimeError('invalid lexical shortlist')
        # Reserve half the candidate budget for nonlexical proposals, then fill unused slots.
        rank=exact_topk(scores.detach(),eligible,LIMIT)
        semantic=self.ids[rank[:LIMIT]].cpu().tolist()
        selected=list(lex[:LIMIT//2]);used=set(selected)
        for at in semantic:
            if at not in used:selected.append(at);used.add(at)
            if len(selected)==LIMIT:break
        if len(selected)<LIMIT:
            for at in lex:
                if at not in used:selected.append(at);used.add(at)
                if len(selected)==LIMIT:break
        selected.sort(); ids=torch.tensor(selected,dtype=torch.long)
        if self.read_many is not None:
            tokens,valid=self.read_many(ids)
        else:
            tokens=torch.full((len(ids),PAGE+OVERLAP),258,dtype=torch.long);valid=torch.zeros_like(tokens,dtype=torch.bool)
            for i,at in enumerate(selected):
                lo=max(0 if at<self.pinned_end else self.origin,at-OVERLAP);part=self.read(lo,at+PAGE-lo).reshape(-1)
                tokens[i,-len(part):]=part;valid[i,-len(part):]=True
        self.prior=scores[torch.tensor([self.row(at) for at in selected],dtype=torch.long,device=scores.device)]
        self.semantic_trace=dict(lexical_count=len(lex),semantic_only_count=len(set(selected)-set(lex)))
        if torch.is_grad_enabled():self.semantic_trace.update(retrieval_logits=scores,retrieval_ids=self.ids,retrieval_eligible=eligible)
        return Candidates(ids,tokens,valid,self.origin,self.pinned_end)

