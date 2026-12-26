"""Serial typed evidence commitment over actual G4 raw storage. Restricted G3 grammar.
Verifier is a consumer of the chosen trace, never a provider of routing labels.
Ordinary LM logits are not certified. No concurrent or out-of-band storage safety.
"""
import re, torch
from elpis_tower.interfaces.snapshot_contract import Snapshot, QUERY, MAX_PAGES, MAX_HOPS, PAGE
from elpis_tower.interfaces.role_contract import record
from elpis_tower.components.proof_kernel import ProofKernel

class LiveCommit:
    def __init__(self,session):
        self.s=session; self.raw=session.raw; self.index=session.index
        self.query=session.query.clone(); self.stamp=self._stamp()
        self.snapshot=None; self.outcome=dict(status='UNVERIFIED',emission=None)
        q=self._bytes(self.query)
        if q is None or QUERY.fullmatch(q) is None or session.raw.oldest!=0 or session.evidence_end!=session.offset or not 0<session.offset<=PAGE*MAX_PAGES:
            self.outcome['status']='UNSUPPORTED_TYPED_GEOMETRY';return
        archive=self._bytes(self.raw.read(0,session.offset))
        # Query must actually be the active suffix at initial admission, not a caller label.
        if archive is None or session.raw.position!=session.offset+self.query.numel() or not torch.equal(self.raw.read(session.offset,self.query.numel()),self.query):
            self.outcome['status']='UNSUPPORTED_TYPED_SOURCE';return
        self.snapshot=Snapshot(archive,q,record);self._check()
    @staticmethod
    def _bytes(x):
        v=x.flatten().tolist()
        return bytes(v) if all(0<=i<=127 for i in v) else None
    def _stamp(self):
        s=self.s;s.check()
        return (id(s.raw),id(s.raw.tokens),s.raw.tokens.data_ptr(),s.raw.tokens._version,s.raw.position,s.raw.oldest,id(s.index),s.index.end,s.offset,s.evidence_end,tuple(s.roles))
    def _check(self):
        if self._stamp()!=self.stamp or not torch.equal(self.s.query,self.query):raise RuntimeError('STALE_LIVE_COMMIT')
    def verify(self,steps,*,proposal=None):
        self._check()
        if self.snapshot is None:return dict(self.outcome)
        if not 1<=len(steps)<=MAX_HOPS:return dict(status='TRACE_BUDGET',emission=None)
        snap=self.snapshot; path=[step['selected'] for step in steps];obs=[];attr=[]
        for i,step in enumerate(steps):
            ids=step['candidate_ids'].detach().cpu().tolist();at=path[i]
            if not 1<=len(ids)<=32 or len(ids)!=len(set(ids)) or at not in ids or any(x not in snap.records for x in ids) or set(ids)&set(path[:i]):return dict(status='TRACE_CANDIDATES',emission=None)
            if at not in snap.records:return dict(status='TRACE_ADDRESS',emission=None)
            # Re-read physical owned bytes, check both chosen and considered records.
            for x in ids:
                if self._bytes(self.raw.read(x,PAGE))!=snap.raw[x:x+PAGE]:raise RuntimeError('LIVE_SOURCE_MISMATCH')
            obs.append(dict(record=snap.records[at]))
            if i:attr.append(dict(source=snap.records[path[i-1]],candidates=[snap.records[x] for x in ids],winner=at,followed=True))
        # Candidate span arises from the actual selected token pointer, not from resolving the objective.
        # Explicit proposal is only exposed for the verifier test/API, never used in model execution.
        if proposal is None:
            w=steps[-1]['span_weights'].detach().cpu().reshape(-1)
            if w.numel()!=PAGE+1 or not bool(torch.isfinite(w).all()):return dict(status='POINTER_GEOMETRY',emission=None)
            p=int(w.argmax());at=path[-1]
            if p==PAGE:return dict(status='NULL_POINTER',emission=None)
            spans=[m.span() for m in re.finditer(rb'[A-Za-z0-9_]+',snap.raw[at:at+PAGE]) if m.start()<=p<m.end()]
            if len(spans)!=1:return dict(status='NO_POINTER_SPAN',emission=None)
            lo,hi=spans[0];proposal=dict(absolute_start=at+lo,absolute_end=at+hi,bytes=list(snap.raw[at+lo:at+hi]),tentative=False)
        cert,status=snap.certificate(dict(path=path,observations=obs,attribution=attr,outcome=dict(emission=proposal)))
        self._check()
        if cert is None:return dict(status=status,emission=None)
        valid,strong=ProofKernel()(*(torch.tensor([x],dtype=torch.int64) for x in cert))
        if not bool(valid.item()) or bool(strong.item())!=(status=='EXPLICIT'):raise RuntimeError('PROOF_KERNEL_MISMATCH')
        # Weak evidence never grants commitment or early stopping.
        return dict(status='VERIFIED_EXPLICIT' if bool(strong.item()) else 'VERIFIED_WEAK',emission=dict(proposal) if bool(strong.item()) else None)
    def observe(self,steps):
        self.outcome=self.verify(steps)
        return self.outcome['status']=='VERIFIED_EXPLICIT'
    def commitment(self):
        self._check()
        # Fresh copy; only expose the actual verified result, not a hypothesis.
        import copy
        return copy.deepcopy(self.outcome)

