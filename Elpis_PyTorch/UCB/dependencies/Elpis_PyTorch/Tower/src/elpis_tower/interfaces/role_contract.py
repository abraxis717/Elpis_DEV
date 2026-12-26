"""Restricted fixture record grammar, not semantic grounding or a general prover.
No expected-path/depth/value input. Exact byte identity; no alias authorization.
"""
import re
TOKEN=re.compile(rb'[A-Za-z0-9_]+')
ID=re.compile(rb'[A-Z]{5}')
FIELD=re.compile(rb'[a-z]+')
VALUE=re.compile(rb'[A-Z0-9_]+')
LINK=re.compile(rb'\s*Key ([A-Z]{5}) links to ([A-Z]{5})(?![A-Za-z0-9_])')
LOCAL_GAP={b'',b'=',b':',b'-'}

def record(raw,at):
    if not isinstance(raw,bytes) or not 1<=len(raw)<=32 or not isinstance(at,int) or at<0:raise ValueError('owned geometry')
    if not raw.isascii():raise ValueError('non-ASCII fixture record')
    spans=list(TOKEN.finditer(raw)); roles={ (at+m.start(),at+m.end()):'UNRESOLVED_ROLE' for m in spans}
    def mark(m,role):roles[(at+m.start(),at+m.end())]=role
    def result(kind,identity=None,reference=None,bindings=()):
        return dict(kind=kind,identity=identity.decode('ascii') if identity else None,reference=reference.decode('ascii') if reference else None,bindings=list(bindings),roles=[dict(span=list(k),role=v) for k,v in roles.items()],record=at,raw=raw.decode('ascii','backslashreplace'))
    match=LINK.match(raw)
    if match:
        tail=raw[match.end():]; ts=list(TOKEN.finditer(tail))
        # Allow punctuation padding, or a single explicit local decoy field. No ambiguous suffix.
        if ts and not (len(ts)==2 and FIELD.fullmatch(ts[0].group()) and VALUE.fullmatch(ts[1].group()) and tail[ts[0].end():ts[1].start()].strip() in (b'=',b':')):
            return result('UNRESOLVED')
        for m in spans:
            if m.span()==match.span(1):mark(m,'IDENTITY_DECLARATION')
            elif m.span()==match.span(2):mark(m,'OUTGOING_REFERENCE')
            elif m.start()<match.end():mark(m,'SYNTAX')
            elif ts and m.start()==match.end()+ts[0].start():mark(m,'LOCAL_FIELD_LABEL')
            elif ts and m.start()==match.end()+ts[1].start():mark(m,'LOCAL_FIELD_VALUE')
        return result('REFERENCE',match.group(1),match.group(2))
    # Declared synthetic terminal format: exactly one five-uppercase entity token
    # and two adjacent label/value pairs. Do not equate absence of a link with terminality.
    candidates=[]
    for i,m in enumerate(spans):
        if not ID.fullmatch(m.group()) or len(spans)!=5 or i not in (0,2,4):continue
        rest=spans[:i]+spans[i+1:]; pairs=[]
        for x,y in zip(rest[::2],rest[1::2]):
            if raw[x.end():y.start()].strip() not in LOCAL_GAP:break
            if FIELD.fullmatch(x.group()) and VALUE.fullmatch(y.group()):pairs.append((x,y))
            elif VALUE.fullmatch(x.group()) and FIELD.fullmatch(y.group()):pairs.append((y,x))
            else:break
        if len(pairs)==2:candidates.append((m,pairs))
    if len(candidates)!=1:return result('UNRESOLVED')
    m,pairs=candidates[0];mark(m,'IDENTITY_DECLARATION')
    for label,value in pairs:mark(label,'LOCAL_FIELD_LABEL');mark(value,'LOCAL_FIELD_VALUE')
    return result('TERMINAL',m.group(),bindings=[dict(field=label.group().decode('ascii'),label=[at+label.start(),at+label.end()],value=[at+value.start(),at+value.end()],gap=raw[min(label.end(),value.end()):max(label.start(),value.start())].decode('ascii')) for label,value in pairs])

def attribute(source,candidates,proposals,visited,winner,summary):
    if not 1<=len(candidates)<=32 or len(visited)>8:raise ValueError('inspection bound')
    by={x['record']:x for x in candidates}
    if len(by)!=len(candidates):raise ValueError('duplicate candidates')
    def role(rec,span):return next((r['role'] for r in rec['roles'] if r['span']==span),'UNRESOLVED_ROLE')
    rr=[]
    for p in proposals:
        a=role(source,p['source']);b=role(by[p['record']],p['destination'])
        exact=p['view']=='EXACT' and p['source_identity']==p['destination_identity']
        typed=exact and a=='OUTGOING_REFERENCE' and b=='IDENTITY_DECLARATION' and p['source_identity']==source['reference']
        rr.append(dict(p,source_role=a,destination_role=b,role_reference=typed))
    # Destination authority from exact declared identity, not from novelty or rank margin.
    targets=[x['record'] for x in candidates if source['kind']=='REFERENCE' and x['identity']==source['reference'] and x['kind'] in ('REFERENCE','TERMINAL')]
    return dict(source=source,candidates=candidates,proposals=rr,winner=winner,summary=summary,targets=targets,actionable=[a for a in targets if a not in visited])

class RoleController:
    """Strict root/reference/terminal witness chain. Never interprets shortlist exhaustion as proof.
    A verified chain is conditional on the restricted grammar and retrieved evidence;
    it does not certify corpus-wide uniqueness or natural language truth.
    """
    def __init__(self,anchor,field,budget=8):
        if not ID.fullmatch(anchor) or not FIELD.fullmatch(field) or not 1<=budget<=8:raise ValueError('objective geometry')
        self.expected=anchor.decode('ascii');self.field=field.decode('ascii');self.budget=budget;self.path=[];self.events=[];self.outcome=None;self.chain=[];self.current=None
    def end(self,reason,kind=None,e=None):
        if self.outcome is not None:raise RuntimeError('double termination')
        self.outcome=dict(action='EMIT' if e is not None else 'ABSTAIN',reason=reason,kind=kind,emission=e)
        self.events.append(dict(hop=len(self.path),**self.outcome));return True
    def observe_evidence(self,at,relation,rec):
        if self.outcome is not None or at in self.path or len(self.path)>=self.budget:raise RuntimeError('observation bound')
        self.path.append(at);self.current=rec
        self.events.append(dict(action='OBSERVE',hop=len(self.path),record=at,status=relation['status']))
        if rec['record']!=at or rec['identity']!=self.expected or rec['kind'] not in ('REFERENCE','TERMINAL'):return self.end('UNRESOLVED_IDENTITY_OR_ROLE')
        self.chain.append(dict(record=at,identity=rec['identity'],reference=rec['reference'],kind=rec['kind']))
        if rec['kind']=='REFERENCE':
            if rec['reference'] in {x['identity'] for x in self.chain}:return self.end('CYCLE_REFERENCE')
            self.expected=rec['reference'];return False
        e=relation.get('supported');kind='SUPPORTED'
        if e is None:e=relation.get('hypothesis');kind='HYPOTHESIS'
        if e is None:return self.end('TERMINAL_UNRESOLVED_FIELD')
        bindings=[b for b in rec['bindings'] if b['field']==self.field]
        if len(bindings)!=1 or bindings[0]['value']!=[e['absolute_start'],e['absolute_end']]:return self.end('UNRESOLVED_FIELD_WITNESS')
        if kind=='SUPPORTED' and bindings[0]['gap'].strip() not in ('=',':'):return self.end('UNRESOLVED_OPERATOR_WITNESS')
        # Physical span, exact byte payload, and local semantic tag must agree.
        start=e['absolute_start']-at;end=e['absolute_end']-at;raw=rec['raw'].encode('ascii')
        if not 0<=start<end<=len(raw) or list(raw[start:end])!=e['bytes'] or e.get('tentative') or not any(r['role']=='LOCAL_FIELD_VALUE' and r['span']==[at+start,at+end] for r in rec['roles']):return self.end('UNRESOLVED_VALUE_WITNESS')
        return self.end('RESTRICTED_TERMINAL_WITNESS',kind,e)
    def inspect_evidence(self,at,t,a):
        if self.outcome is not None or not self.path:raise RuntimeError('inspection lifecycle')
        self.events.append(dict(action='INSPECT',hop=len(self.path),candidate=at,eligible=t['eligible_records'],supported=t['selected_supported'],ambiguous=t['ambiguous'],visited=at in self.path))
        if self.current['kind']!='REFERENCE':return self.end('UNRESOLVED_REFERENCE')
        if len(a['targets'])!=1:return self.end('REFERENCE_ABSENT_OR_AMBIGUOUS')
        if at not in a['actionable'] or len(a['actionable'])!=1:return self.end('REFERENCE_RANK_OR_VISIT_FAILURE')
        if len(self.path)>=self.budget:return self.end('BUDGET_EXHAUSTED')
        self.events.append(dict(action='FOLLOW',hop=len(self.path),candidate=at));return False
    def empty_shortlist(self):return self.end('EMPTY_SHORTLIST_UNRESOLVED')
    def finish(self):
        if self.outcome is None:self.end('UNRESOLVED_EXECUTION_END')
        return self.outcome

