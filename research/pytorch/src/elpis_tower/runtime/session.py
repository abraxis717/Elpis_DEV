"""Direct serial session; one raw/index authority and one recurrent state.
No adapter inheritance. Explicit completed-page sealing and archive-only scrolling between turns.
Revision checks at transaction boundaries; tracked raw/bank checks within reads.
"""
import copy
import torch
from elpis_tower.components.memory.history import TokenHistory
from elpis_tower.runtime.revision import model_revision
from elpis_tower.config import need, CONTEXT_CAPACITIES, MAX_CONTEXT, DEFAULT_CONTEXT, MAX_REASONING_HOPS, CONTEXT_RESERVE
from elpis_tower.components.harp import Index, Budget, PAGE, LIMIT, select_regions
from elpis_tower.components.addressing import AddressProvider
from elpis_tower.components.exact_selection import gather_pages
from elpis_tower.components.commitment import LiveCommit
from elpis_tower.components.apra import StopPolicy
from elpis_tower.components.reuse import ReusePolicy, ReasoningCarry, typed_query

class Session:
    def __init__(self,m,history,active,capacity=DEFAULT_CONTEXT,*,hops=4,stop_policy=None,instruction_positions=0,reuse_policy=None):
        need(not m.training and not torch.is_grad_enabled() and m.embed.weight.device.type=='cpu','frozen CPU address session')
        need(capacity in CONTEXT_CAPACITIES,'canonical context capacity')
        need(type(hops)==int and 1<=hops<=MAX_REASONING_HOPS,'session hop geometry')
        need(stop_policy is None or (isinstance(stop_policy,StopPolicy) and stop_policy.min_hops<=hops),'session stop policy')
        need(reuse_policy is None or isinstance(reuse_policy,ReusePolicy),"invalid reuse policy")
        self.reuse_policy=reuse_policy;self.carry=None;self.reasoning_refreshes=0;self.reasoning_reuses=0
        self.stop_policy=stop_policy
        self.m=m;self.closed=False;self.rev=model_revision(m);self.pred=None;self._in_cycle=False
        self.validate(history,allow_empty=True);self.validate(active)
        need(history.numel()%PAGE==0,'aligned archived history')
        need(type(instruction_positions)==int and 0<=instruction_positions<=min(history.numel(),CONTEXT_RESERVE) and instruction_positions%PAGE==0,"aligned instruction prefix")
        self.pin_end=instruction_positions;self.pin=history[:,:self.pin_end].to(torch.int32).clone();self.pin_version=(id(self.pin),self.pin.data_ptr(),self.pin._version)
        self.offset=history.numel();self.evidence_end=self.offset;self.scrolls=0
        self.budget=Budget(capacity,self.pin_end,self.offset-self.pin_end,pinned=True);self.budget.admit(self.offset,active.numel())
        self.raw=TokenHistory(1,capacity-self.pin_end,origin=self.pin_end);self.index=Index(history[:,self.pin_end:],capacity);self.pin_index=Index(history[:,:self.pin_end],capacity) if self.pin_end else None;self.s=m.new_state();self.roles=[];self.hops=hops
        self.query=active[:,-256:].clone();self.trace=None;self.ingress_calls=1;self.query_reads=0
        self.anchor_updates=0;self.revision_checks=0
        if self.pin_end:self.roles.append((0,self.pin_end,'INSTRUCTION'))
        if self.offset>self.pin_end:self.raw.append(history[:,self.pin_end:]);self.roles.append((self.pin_end,self.offset,'HISTORY'))
        self._raw_version=self.raw.tokens._version
        self.address_provider=AddressProvider(m,history,lambda:self.query,self._read_address,self._lexical_address,read_many=self._read_many_address)
        self.address_provider.origin=self.pin_end;self.address_provider.pinned_end=self.pin_end;self.address_provider.stamp=self.address_provider._stamp()
        try:
            if self.pin_end:self._encode(history[:,:self.pin_end])
            z=self._encode(active);self._publish(active,'USER');self.pred=0
            self.initial,self.trace=self._interpret(z[:,-1:]);self.pred=int(self.initial.argmax(-1).item());self.check()
        except BaseException:self.close();raise
    def validate(self,x,allow_empty=False):
        need(x.dtype==torch.long and x.device.type=='cpu' and x.ndim==2 and x.shape[0]==1 and (allow_empty or x.numel()>0),'token geometry')
        need(not x.numel() or 0<=int(x.min())<=int(x.max())<self.m.g.vocab,'token range')
    def check(self):
        need(not self.closed and not torch.is_grad_enabled() and not self.m.training,'closed or stale')
        if not self._in_cycle:
            self.revision_checks+=1;need(self.rev==model_revision(self.m),'closed or stale')
        need(self.raw.oldest==self.budget.origin and self.raw.position==self.budget.end==self.offset+self.s.position-self.pin_end and self._index_end()==self.raw.position//PAGE*PAGE,'context accounting')
        rolling=self.roles[bool(self.pin_end):]
        need(rolling and rolling[0][0]==self.raw.oldest and rolling[-1][1]==self.raw.position,'role coverage')
        need(not self.pin_end or self.roles[0]==(0,self.pin_end,'INSTRUCTION'),'instruction provenance')
        need((id(self.pin),self.pin.data_ptr(),self.pin._version)==self.pin_version and self.pin.shape==(1,self.pin_end),'STALE_INSTRUCTION_RAW')
        need(self.raw.tokens._version==self._raw_version,'STALE_ADDRESS_RAW')
        need(self.address_provider.pinned_end==self.pin_end and self.address_provider.origin==self.raw.oldest<=self.address_provider.end==self.evidence_end<=self._index_end(),'archive accounting')
        need(self.address_provider._stamp()==self.address_provider.stamp,'STALE_ADDRESS_BANK')
    def _index_end(self):return self.raw.oldest+self.index.end
    def _encode(self,x):
        z=None
        for part in x.split(self.m.g.chunk,1):z=self.m.encode(part,self.s)
        return z
    def _publish(self,x,role):
        need(self.raw.tokens._version==self._raw_version,'STALE_ADDRESS_RAW')
        start=self.raw.position;n=x.shape[1];self.budget.admit(start,n);self.raw.append(x);self.budget.commit(start,n)
        end=self.raw.position//PAGE*PAGE
        if end>self._index_end():self.index.append(self.raw.read(self._index_end(),end-self._index_end()))
        if self.roles and self.roles[-1][2]==role:
            a,_,r=self.roles[-1];self.roles[-1]=(a,start+n,r)
        else:self.roles.append((start,start+n,role))
        self._raw_version=self.raw.tokens._version
    def _stamp(self):
        return (self.pin_end,id(self.pin),self.pin.data_ptr(),self.pin._version,id(self.pin_index),id(self.raw),id(self.raw.tokens),self.raw.tokens.data_ptr(),self.raw.tokens._version,self.raw.position,self.raw.oldest,id(self.index),self.index.end,self.evidence_end,self.s.position,tuple(self.roles),self.address_provider._stamp())
    def _read_address(self,at,n):
        self.check();need(n>=0 and (0<=at<self.pin_end and at+n<=self.pin_end or self.raw.oldest<=at<=at+n<=self.evidence_end),'archived address extent');return self.pin[:,at:at+n].long() if at<self.pin_end else self.raw.read(at,n)
    def _read_many_address(self,ids):
        self.check();stamp=self._stamp()
        if not self.pin_end:tokens,valid=gather_pages(ids,self.evidence_end,lambda pos:self.raw.gather(pos)[0],oldest=self.raw.oldest)
        else:
            need(ids.ndim==1 and len(ids)<=LIMIT and len(ids.unique())==len(ids),'batch pinned geometry')
            mask=ids<self.pin_end;tokens=torch.empty((len(ids),PAGE+2),dtype=torch.long);valid=torch.empty_like(tokens,dtype=torch.bool)
            tokens[mask],valid[mask]=gather_pages(ids[mask],self.pin_end,lambda pos:self.pin[0,pos].long(),oldest=0)
            tokens[~mask],valid[~mask]=gather_pages(ids[~mask],self.evidence_end,lambda pos:self.raw.gather(pos)[0],oldest=self.raw.oldest)
        self.check()
        need(stamp==self._stamp(),'STALE_BATCH_READ');return tokens,valid
    def _lexical_address(self,q,visited):
        self.check();self.query_reads+=1
        origin=self.raw.oldest;end=self._index_end();tail=self.raw.read(end,self.raw.position-end)
        if self.pin_end:
            return select_regions(q,[(self.pin_index,self.pin[:,:0].long(),0,self.pin_end),(self.index,tail,origin,self.evidence_end-origin)],exclude=visited,ranked=True)[0] if q.numel()>=3 else torch.empty(0,dtype=torch.long)
        return self.index.select(q,tail,eligible_end=self.evidence_end-origin,exclude=tuple(x-origin for x in visited),ranked=True)[0]+origin if q.numel()>=3 else torch.empty(0,dtype=torch.long)
    def _interpret(self,z):
        self.check();before=self._stamp();need(not self._in_cycle,'nested cycle')
        self._in_cycle=True
        try:
            self.commit_gate=LiveCommit(self)
            control=self.commit_gate.observe if self.commit_gate.snapshot is not None else None
            if self.reuse_policy is None:
                logits,trace=self.m.interpret(z,self.address_provider,self.raw.position,hops=self.hops,control=control,stop_policy=self.stop_policy)
            else:
                refined,trace=self.m.refine(z,self.address_provider,self.raw.position,hops=self.hops,control=control,stop_policy=self.stop_policy)
                logits=self.m.readout(refined)
                self.carry=None if control is not None or typed_query(self.query) or not trace["path"] else ReasoningCarry(refined-z,trace["path"],self.raw.position,self._reuse_authority())
            self.reasoning_refreshes+=1
            trace['commitment']=self.commit_gate.commitment()
            if trace['termination']=='CONTROL_STOP':
                need(trace['commitment']['status']=='VERIFIED_EXPLICIT','unverified stop')
                trace.update(termination='VERIFIED_COMMIT',proof_status='VERIFIED_EXPLICIT')
            need(before==self._stamp(),'APRA mutated context');need(bool(torch.isfinite(logits).all()),'finite logits')
        finally:self._in_cycle=False
        self.check();self._committed=copy.deepcopy(trace['commitment']);return logits,trace
    def _reuse_authority(self):
        return (self.rev,self.address_provider._stamp(),id(self.query),self.query.data_ptr(),self.query._version,self.hops,self.stop_policy,self.reuse_policy)
    def _predict(self,z,x,role):
        c=self.carry
        if self.reuse_policy is not None and role=="GENERATED" and c is not None and c.authority==self._reuse_authority() and self.raw.position==c.position+c.age+1 and not self.reuse_policy.refresh(c.age,int(x.item())):
            self.check();before=self._stamp()
            logits,trace=c.predict(self.m,z)
            need(before==self._stamp() and bool(torch.isfinite(logits).all()),"invalid reused prediction")
            self.commit_gate=None;self._committed=None;self.reasoning_reuses+=1
            return logits,trace
        self.carry=None
        return self._interpret(z)
    def typed_commit(self):
        need(self.commit_gate is not None,"NO_FRESH_TYPED_COMMIT");self.commit_gate._check();return copy.deepcopy(self._committed)
    def consume(self,x,role='USER'):
        need(x.shape==(1,1),'one position');return self.ingest(x,role,reset_query=False)
    def ingest(self,x,role='USER',*,reset_query=True):
        """New input only; one interpretation at end. Generated positions must be serial."""
        try:
            self.check();self.validate(x);need(role in ('USER','GENERATED','TOOL'),'decode role')
            need(role!='GENERATED' or (x.shape==(1,1) and int(x.item())==self.pred),'generation provenance')
            self.budget.admit(self.raw.position,x.numel());z=self._encode(x);self._publish(x,role)
            if role in ('USER','TOOL'):self.query=(x if reset_query else torch.cat((self.query,x),1))[:,-256:].clone()
            p,self.trace=self._predict(z[:,-1:],x,role);self.pred=int(p.argmax(-1).item());self.check();return p
        except BaseException:self.close();raise
    def seal_archive(self):
        """Explicit turn boundary. Promote only completed pages, never re-encode old pages or ERSA state.
        Generated history stays provenance-labelled; it is not external truth.
        """
        try:
            self.check();end=self._index_end()
            if end==self.evidence_end:return 0
            p=self.address_provider;old=self.evidence_end;n=end-old
            new=self.m.addressing.encode_pages(self.raw.read(old,n),p.table)
            # No old page encoding. Concatenation copies stored anchors once per seal.
            p.bank=torch.cat((p.bank,new),0);p.ids=torch.cat((p.ids,torch.arange(old,end,PAGE,device=p.bank.device,dtype=torch.long)))
            p.end=end;p.stamp=p._stamp();self.evidence_end=end;self.anchor_updates+=1;self.carry=None
            self.check();return n//PAGE
        except BaseException:self.close();raise
    def plan_admission(self, count):
        """Read-only plan for prompt + requested output; never evict automatically.
        Caller may explicitly scroll to required_oldest before supplying new input.
        """
        self.check()
        origin=self.budget.plan(count, self.evidence_end)
        return dict(required_oldest=origin, eviction_positions=origin-self.raw.oldest,
                    retained_history=self.evidence_end-origin,
                    **({"pinned_instructions":self.pin_end} if self.pin_end else {}),
                    requested_positions=count,
                    free_after=self.raw.capacity-self.budget.free_floor-(self.raw.position-origin+count))
    def scroll_archive(self,new_oldest):
        """Explicit page-aligned eviction of sealed archive only. Absolute positions never reset.
        Retained raw bytes and learned anchors stay exact. Rebuild lexical postings from retained
        raw bytes (no cross-boundary grams). ERSA state is intentionally NOT reset or replayed.
        This is not equivalence to a clean neural prefill of the truncated sequence.
        """
        self.check();old=self.raw.oldest
        need(not self._in_cycle and type(new_oldest)==int and old<=new_oldest<=self.evidence_end and new_oldest%PAGE==0,'invalid sealed archive scroll')
        if new_oldest==old:return 0
        before=self._stamp();end=self._index_end();p=self.address_provider
        # Prepare before publication. Keep the existing raw ring and copy only retained anchors.
        idx=Index(self.raw.read(new_oldest,end-new_oldest),self.budget.capacity)
        n=(new_oldest-old)//PAGE;pn=self.pin_end//PAGE;bank=torch.cat((p.bank[:pn],p.bank[pn+n:]),0);ids=torch.cat((p.ids[:pn],p.ids[pn+n:]),0)
        roles=[(a,b,r) if r=="INSTRUCTION" else (max(a,new_oldest),b,r) for a,b,r in self.roles if r=="INSTRUCTION" or b>new_oldest]
        # At least one active position must remain, or role coverage and query provenance would be lost.
        need(bool(roles) and new_oldest<self.raw.position,'scroll would remove active context')
        self.check();need(before==self._stamp(),'STALE_SCROLL_PREPARE')
        try:
            self.raw.origin=new_oldest;self.budget.origin=new_oldest;self.index=idx;self.roles=roles
            p.origin=new_oldest;p.bank=bank;p.ids=ids;p.stamp=p._stamp();self.scrolls+=1
            # A prediction computed over evicted evidence cannot authorize a generated byte.
            self.pred=None;self.trace=None;self.carry=None
            self.check();return n
        except BaseException:self.close();raise
    def select(self,q):
        self.check();self.validate(q);need(3<=q.numel()<=256,'bounded query')
        end=self._index_end();origin=self.raw.oldest;tail=self.raw.read(end,self.raw.position-end);before=self._stamp()
        if self.pin_end:ids,visits=select_regions(q,[(self.pin_index,self.pin[:,:0].long(),0,None),(self.index,tail,origin,None)])
        else:ids,visits=self.index.select(q,tail);ids=ids+origin
        records=[]
        for a in ids.tolist():
            if a<self.pin_end:records.append((a,self.pin[:,max(0,a-2):a+PAGE].long()))
            else:records.append((a,self.raw.read(max(origin,a-2),min(a+PAGE,self.raw.position)-max(origin,a-2))))
        need(len(records)<=LIMIT and before==self._stamp(),'read-only context');self.check();return ids,visits,records
    def close(self):
        self.closed=True;self.pin=None;self.pin_index=None;self.raw=None;self.index=None;self.s=None;self.roles=[];self.pred=None;self.address_provider=None
        self.commit_gate=None;self.trace=None;self._committed=None;self.carry=None
