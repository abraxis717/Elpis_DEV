"""Authenticated resident-hot-path diagnostic. Initial publication is informational."""
import hashlib,json,os,signal,subprocess,sys,tempfile,time,traceback,zipfile
from pathlib import Path
ROOT=Path('/mnt/primesauce');DEV=ROOT/'Elpis_Experiments/ELPIS_AAC_DEV/research';DL=ROOT/'Downloads'
OODA=ROOT/'Elpis_PyTorch/OODA';PY=ROOT/'models/Sophontic_AI/runtime/torch28-cu128-uy3gy4rv/bin/python'
PHASE='HARP_R11B_RESIDENT_HOTPATH'
P=DEV/'HARP_R11A_SHARED_STATE_ACCESS_20261217T200914Z.llnme9b2'
PR='e2dd27799172e74756d93e1edea768633f1ec46493e267e0a06673aad7c1f43d'
PM='738226cf3a6ad503e9bfd25636126ef45ff6b5bd19dfa6225a827a8a9a3ac911'
CAP=10485760;ARCHIVE='0e2ba02c3159b838d8091b6cc725ee482a6d14b13f1f5a95c4b319473b2a70ad';N=128;STEPS=256
FILES=('harp_r11b.py','panel_r11b.py','resident_r11b.py','test_r11b.py','R11B_PROTOCOL.md','local_r11b.log')
SOURCE_PINS={'harp_r11a.py':'0a18e0dcf46a8781df7d35edc05fb50544c0ffdc6db50855c9bdcbe3afc51b83',
 'shared_r11a.py':'60935c550c210f6e87d9f8ab64c96d13365afd77ffdbe385fec52140da66e6e2',
 'panel_r11a.py':'995b6ffd8ec81d4b6bc593b8e06ba8405b63bb20b6f135a289949b524640d983',
 'R11A_PROTOCOL.md':'261d05c8d46da3d8e2c62f2d05bc07b50a34ef7bca27f48c138748d0ace0ad30',
 'staged_r9o.py':'b14177593d961191efaf1a6ab8b2c0e5a9473e045c2f7e1978384477fcc969cf',
 'tail_r9n.py':'eb41f9d37a7ef2a310263c765bb95aa5aec88fc4ea5dca4870782a2b1b29566e',
 'bulk_content.py':'843ecbc5aa1adc453482cca7775f143282e80f9693c569d5b6c10f68b4e0f9c8',
 'reentry.py':'d7a8c325400438f928888145c759de4c6b028e87552805eece36c230d6dde6dd'}
P_FAIL={'append_under_1ms','initial_publication_under_1s','literal_group_under_1ms','literal_single_under_1ms','native_group_under_1ms','native_single_under_1ms','selected_teacher_under_1ms'}
ARMS=('bulk_reference','bulk_resident','staged_resident')
FAULTS={'wrong_consumer','forged_reply','mutated_tensor','isolated_other','replay','closed_scope','raw_version','old_view','old_ticket_after_rebase','external_revision','external_rebase_rejected'}

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def load(p):return json.loads(Path(p).read_text())
def dump(p,r):Path(p).write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
def out(k,v):print(k+'='+json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False),flush=True)
def hexhash(h):return isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h)
def auth(pins,p,h):
    p=Path(p);need(hexhash(h) and p.is_file(),'missing pin '+str(p));need(str(p) not in pins or pins[str(p)]==h,'pin conflict '+str(p))
    if str(p) not in pins:need(sha(p)==h,'pin mismatch '+str(p));pins[str(p)]=h
def authority(pins,root,report,manifest):
    auth(pins,root/'report.json',report);auth(pins,root/'SHA256SUMS',manifest);entries={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,k=line.split('  ',1);need(Path(k).name==k and k not in ('','.','..','SHA256SUMS') and k not in entries and hexhash(h),'manifest entry');entries[k]=h;auth(pins,root/k,h)
    r=load(root/'report.json');need(all(entries.get(k)==h for k,h in r['sources'].items()),'source manifest mismatch');return r
def disposition(r,gates):
    need(r['phase']=='HARP_R11A_SHARED_STATE_ACCESS' and r['status']=='PASS_SHARED_STATE_DIAGNOSTIC_RETAIN_BULK' and r['worker_exit']==0 and r['blocker'] is None and r['diagnostic_completed'],'R11A disposition')
    need(r['authenticated_pins']==2077 and r['parent_authenticated'] and r['post_pins_unchanged'] and r['source_files_unchanged'] and r['canonical_core_session_executed'] and r['full_capacity_harp_executed'],'R11A lineage')
    need(all(r[k] is False for k in ('candidate_adopted','canonical_mutation','performance_qualified','actual_parallel_execution','actual_session_executed','actual_scheduler_executed','predictive_utility_pass','production_evidence_abi_qualified','shared_screen_pass')) and r['selected_base']=='bulk','parent selection')
    g=r['gates'];need(set(g)==gates and len(g)==21 and all(type(v) is bool for v in g.values()) and {k for k,v in g.items() if not v}==P_FAIL,'R11A gate disposition')
    need(r['archive_sha256']==ARCHIVE and all(r['sources'].get(k)==v for k,v in SOURCE_PINS.items()),'source lineage')
def rowid(x):return tuple(x[k] for k in ('status','slot','payload_sha256','code_sha256','designated','nodes','pages'))
def evidenceid(x):return tuple(x[k] for k in ('status','slot','payload_sha256','code_sha256','designated'))
def validate(r,exit_code,parent,previous):
    need(exit_code==0 and r.get('completed') and not r.get('blocker') and r['torch']=='2.8.0+cu128' and r['cuda_initialized'] is False,'worker incomplete/runtime mismatch')
    need(r['geometry']==previous['geometry'] and r['geometry']['archive_sha256']==ARCHIVE and r['trace_prepares']==4096,'geometry lineage')
    need(r['core_state_sha256']==parent['core_state_sha256'] and r['adapter_state_sha256']==previous['adapter_state_sha256'] and abs(r['base_nll']-previous['utility']['base']['mean_nll'])<1e-8,'Core lineage')
    a=r['arms'];need(set(a)==set(ARMS),'arms')
    for k,b in a.items():
        need(b['mode']==k and b['final_view']['watermark']==CAP+STEPS and b['final_view']['floor']==STEPS and b['final_view']['tail']==0 and b['old_lane_rejected']==STEPS-1,'commit lineage')
        need(b['ledger']==a['bulk_reference']['ledger'] and b['final_view']==a['bulk_reference']['final_view'],'paired raw/provenance/clock parity')
        for label,count in (('static',N),('dynamic',STEPS)):
            rows=b[label+'_rows'];s=b[label]
            need(len(rows)==s['n']==count and s['designated']==sum(x['designated'] for x in rows) and s['found']==sum(x['status']=='FOUND' for x in rows) and s['max_nodes']==max(x['nodes'] for x in rows)<=40 and s['max_pages']==max(x['pages'] for x in rows)<=2,'bounded row accounting')
        for key,num in {'fresh':N,'warm':N,'group':N,'append':STEPS,'byte_read':STEPS,'byte_step':STEPS}.items():
            raw=b['lat_raw'][key];q=b['lat'][key];need(len(raw)==q['n']==num and min(raw)>=0 and q['max_us']==max(raw) and q['ge_1ms']==sum(x>=1000 for x in raw),'time accounting '+key)
        need(len(b['lat_raw']['byte_retained'])==b['retained_count'] and len(b['lat_raw']['byte_fresh'])+b['retained_count']==STEPS,'retention accounting')
        need(b['independent_validations']==6*b['static']['found']+b['dynamic']['found'] and b['fanout']==b['static']['found'],'independent validation/fanout accounting')
        need(b['utility']['n']==1024 and abs(b['utility']['gain_nats']-(r['base_nll']-b['utility']['nll']))<1e-12,'utility accounting')
        if k.startswith('bulk'):
            need(all(rowid(x)==rowid(y) for x,y in zip(b['static_rows'],previous['rows']['native_group'])),'R11A native row lineage')
            need(abs(b['utility']['nll']-previous['arms']['native_group']['nll'])<1e-8,'native utility lineage')
        if k.endswith('resident'):
            need(set(b['controls'])==FAULTS and all(v is True for v in b['controls'].values()) and b['advances']==224,'receipt/advance mechanics')
        else:need(b['controls']=={} and b['advances']==b['retained_count']==0,'reference policy')
    ref=a['bulk_reference'];bulk=a['bulk_resident'];stage=a['staged_resident']
    need(all(rowid(x)==rowid(y) for x,y in zip(ref['dynamic_rows'],bulk['dynamic_rows'])),'retained native dynamic parity')
    # Each candidate judged on critical-path wall times, not first publication.
    gates={'bulk_exact_static_and_dynamic':True,'raw_provenance_clock_parity':True,'receipt_faults_exact':True,'bounded_actual_validation':True,
           'bulk_carrier_reuse':bulk['retained_count']==224,
           'staged_carrier_reuse':stage['retained_count']==224,
           'staged_static_recall':stage['static']['designated']>=.9*N,
           'staged_dynamic_recall':stage['dynamic']['designated']>=.9*STEPS and stage['dynamic']['designated']>=ref['dynamic']['designated']-.05*STEPS,
           'staged_utility_noninferior':stage['utility']['nll']<=ref['utility']['nll']+.003 and stage['utility']['gain_nats']>=.01}
    for k in ('bulk_resident','staged_resident'):
        for label in ('fresh','warm','group','append','byte_read','byte_step'):
            gates[k+'_'+label+'_under_1ms']=a[k]['lat'][label]['max_us']<1000
    return gates

def main():
    need(DEV.is_dir() and DL.is_dir() and os.path.ismount(ROOT),'workstation mount')
    w=Path(tempfile.mkdtemp(prefix=PHASE+'_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.',dir=DEV));pins={};sources={};worker={};exit_code=None
    r=dict(phase=PHASE,status='HOLD_RESIDENT_HOTPATH',workspace=str(w),parent_report_sha256=PR,parent_manifest_sha256=PM,blocker=None,parent_authenticated=False,diagnostic_completed=False,canonical_core_session_executed=False,actual_session_executed=False,actual_scheduler_executed=False,actual_parallel_execution=False,actual_ooda_carrier_integration_qualified=False,actual_multi_component_readers_executed=False,autonomous_observe_policy_qualified=False,query_abi_agreed=False,production_evidence_abi_qualified=False,performance_qualified=False,predictive_utility_pass=False,canonical_mutation=False,gpu_used=False,retrained=False,residual_stimulation_executed=False,candidate_adopted=False,student_adopted=False,full_capacity_harp_executed=False,full_capacity_ooda_replayed=False,selected_base='bulk',gates={},initial_publication_gate_enabled=False)
    try:
        with zipfile.ZipFile(sys.argv[1]) as z:
            need(z.testzip() is None and len(z.namelist())==len(FILES) and set(z.namelist())==set(FILES),'delivery members')
            for k in FILES:(w/k).write_bytes(z.read(k));sources[k]=sha(w/k)
        parent=authority(pins,P,PR,PM)
        auth(pins,P/'harp_r11a.py',SOURCE_PINS['harp_r11a.py'])
        pns={'__name__':'authenticated_parent'};exec(compile((P/'harp_r11a.py').read_bytes(),str(P/'harp_r11a.py'),'exec'),pns)
        disposition(parent,pns['GATES'])
        inherited=load(P/'authenticated_pins.json');need(len(inherited)==2077,'inherited count')
        for p,h in inherited.items():auth(pins,p,h)
        # Revalidate prior mechanical panel from its authenticated ancestors.
        ep=pns['P'];bp=pns['B'];ap=pns['A']
        er=authority(pins,ep,pns['PR'],pns['PM']);br=authority(pins,bp,pns['BR'],pns['BM']);pns['parent_disposition'](er,br)
        pns['validate_worker'](load(P/'panel.json'),0,er,load(ep/'panel.json'),load(bp/'panel.json'))
        ar=authority(pins,ap,pns['AR'],pns['AM']);auth(pins,ap/'harp_r10a.py','2bfbf209002d42503277baa4a0aa2e6aa51826076afc67d7e588e6aef90c4d2d')
        ns={'__name__':'authenticated_ancestor'};exec(compile((ap/'harp_r10a.py').read_bytes(),str(ap/'harp_r10a.py'),'exec'),ns)
        required=dict(ns['RUNTIME_PINS']);required.update({k:parent['sources'][k] for k in ('residual_r10a.py','task_r10c.py','scale_r10e.py','fingerprint_r10e.py','shared_r11a.py')})
        for k,h in required.items():
            need(parent['sources'].get(k)==h,'runtime lineage '+k);auth(pins,P/k,h);(w/k).write_bytes((P/k).read_bytes());need(sha(w/k)==h,'copy mismatch '+k);sources[k]=h
        for p,h in load(w/'authority.json').items():auth(pins,p,h)
        for k,h in [('WEIGHTS','WEIGHT'),('DATA','DATA_SHA'),('ALIGN','ALIGN_SHA'),('CORE','CORE_SHA')]:auth(pins,ns[k],ns[h]);r[k.lower()+'_sha256']=ns[h]
        st=ns['L']/'student.pt';auth(pins,st,parent['student_checkpoint_sha256'])
        for k in ('bulk_report_sha256','bulk_manifest_sha256','staged_report_sha256','student_report_sha256','student_checkpoint_sha256','student_state_sha256','core_state_sha256','split'):r[k]=parent[k]
        r['parent_authenticated']=True;need(PY.is_file(),'pinned interpreter missing')
        available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
        r['admission_available_kib']=available;need(available>=4*1024*1024,'RAM admission <4 GiB')
        with (w/'worker.log').open('w') as log:
            proc=subprocess.Popen([str(PY),'-B',str(w/'panel_r11b.py'),*map(str,(w,ns['WEIGHTS'],ns['DATA'],ns['ALIGN'],OODA,ap,st,P))],env=pns['env_for'](w),cwd=w,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:exit_code=proc.wait(timeout=360)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise RuntimeError('worker timeout 360s')
        if (w/'panel.json').is_file():worker=load(w/'panel.json')
        r['gates']=validate(worker,exit_code,parent,load(P/'panel.json'))
        r['diagnostic_completed']=True;r['full_capacity_harp_executed']=True;r['canonical_core_session_executed']=True;r['archive_sha256']=worker['geometry']['archive_sha256'];r['status']='PASS_RESIDENT_HOTPATH_DIAGNOSTIC_RETAIN_BULK'
        r['bulk_hotpath_screen_pass']=all(v for k,v in r['gates'].items() if k.startswith('bulk_'))
        r['staged_hotpath_screen_pass']=all(v for k,v in r['gates'].items() if k.startswith('staged_'))
    except Exception as e:r['blocker']=str(e);r['trace']=traceback.format_exc()[-2000:]
    r['worker_exit']=exit_code;r['authenticated_pins']=len(pins);r['sources']=sources
    r['post_pins_unchanged']=bool(pins) and all(Path(k).is_file() and sha(k)==v for k,v in pins.items());r['source_files_unchanged']=bool(sources) and all((w/k).is_file() and sha(w/k)==v for k,v in sources.items())
    if not r['post_pins_unchanged'] or not r['source_files_unchanged']:r['status']='HOLD_INTEGRITY';r['diagnostic_completed']=False;r['bulk_hotpath_screen_pass']=False;r['staged_hotpath_screen_pass']=False
    dump(w/'authenticated_pins.json',pins);dump(w/'report.json',r);(w/'SHA256SUMS').write_text(''.join(f'{sha(x)}  {x.name}\n' for x in sorted(w.iterdir()) if x.is_file() and x.name!='SHA256SUMS'))
    review=DL/(w.name+'.review.zip')
    with zipfile.ZipFile(review,'x',zipfile.ZIP_DEFLATED) as z:
        for x in sorted(w.iterdir()):
            if x.is_file():z.write(x,x.name)
    print('=== SEND BACK: HARP R11B ===')
    rec={k:v for k,v in r.items() if k not in ('sources','trace','gates','split')};rec.update(report_sha256=sha(w/'report.json'),manifest_sha256=sha(w/'SHA256SUMS'),gate_pass_n=sum(r['gates'].values()),gate_fail_n=sum(not v for v in r['gates'].values()),failed_gates=[k for k,v in r['gates'].items() if not v],critical_sources={k:sources[k] for k in ('harp_r11b.py','resident_r11b.py','panel_r11b.py','R11B_PROTOCOL.md','shared_r11a.py','staged_r9o.py','tail_r9n.py','reentry.py') if k in sources},split={k:v for k,v in r.get('split',{}).items() if k.endswith('_sha256')});out('RECEIPT',rec)
    out('HOST',{k:worker.get(k) for k in ('torch','cuda_initialized','peak_rss_kib','total_wall_s')})
    if r['diagnostic_completed']:
        out('PANEL',{'geometry':worker['geometry'],'trace_prepares':worker['trace_prepares'],'base_nll':worker['base_nll']})
        print('LAT_FIELDS=[n,p50_us,p99_us,max_us,ge_1ms]')
        for k,a in worker['arms'].items():
            vals={name:[q[f] for f in ('n','p50_us','p99_us','max_us','ge_1ms')] for name,q in a['lat'].items()}
            phases={name:[q[f] for f in ('n','p50_us','p99_us','max_us','ge_1ms')] for name,q in a['append_phases'].items()}
            out('ARM',dict(arm=k,**{j:a[j] for j in ('publication_us','static','dynamic','utility','final_view','retained_count','advances','independent_validations','old_lane_rejected','fanout')},faults=sum(a['controls'].values()),captures=a['counts']['captures'],lat=vals,append_phases=phases))
    if r['blocker']:out('FAILURE',{'blocker':r['blocker'],'trace':r.get('trace'),'worker_blocker':worker.get('blocker'),'worker_trace':worker.get('trace','')[-1600:],'log_tail':(w/'worker.log').read_text(errors='replace')[-1200:] if (w/'worker.log').is_file() else ''})
    out('REVIEW',{'path':str(review),'sha256':sha(review)});print('=== END SEND BACK ===')
    return 0 if r['diagnostic_completed'] else 1
if __name__=='__main__':sys.exit(main())
