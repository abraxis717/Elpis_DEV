#define _POSIX_C_SOURCE 200809L
#include "bound_task_simd.c"
#include <pthread.h>
#include <sched.h>
#include "stream_prefill.inc"
/* Reuse independently qualified scalar, causal, and publication oracles. */
#include "continuous_helpers.inc"
#include "binding.h"
#include <stdlib.h>
static void *candidate_spine,*binding_mem;
static uint64_t frame_checks,policy_bytes_checks,control_checks;
static void check_candidate(const spine_frame*f,const float*z){
 session*x=dual_owner(&s[0].d);mr_state*m=dual_base(&s[0].d);rt_frame*r=&x->s.f;
 assert(f->abi==SPINE_ABI&&f->availability==avail8(z)&&!memcmp(f->feature,z,sizeof f->feature));
 assert(f->protocol.base.epoch==r->base.epoch&&f->protocol.base.tick==r->base.tick&&!memcmp(f->protocol.base.local,r->base.local,sizeof r->base.local)&&!memcmp(f->protocol.base.pub,r->base.pub,sizeof r->base.pub)&&!memcmp(f->protocol.rel,r->rel,sizeof r->rel)&&!memcmp(f->protocol.valid,r->valid,sizeof r->valid));
 assert(f->clock[0]==r->base.tick&&f->clock[1]==m->clock[1]&&f->clock[2]==m->clock[2]&&!memcmp(f->revision,m->revision,sizeof f->revision));
 for(unsigned d=1;d<3;d++){mr_request zero={0};assert(samekey(f->lineage+d-1,r->base.pub[d].id?&m->pub[d].key:&zero));}
 frame_checks++;
}
static void candidate_block(const uint8_t*b,const rt_event*e,size_t n,float*zs,float*ls,unsigned*ms){
 /* Compare against a separately prepared reference before commitment. The
  * original scalar/annotated-prefill comparison remains in match_observed. */
 spine_frame f[32];assert(spine_ingest(candidate_spine,b,e,n,f)==1);
 for(size_t i=0;i<n;i++){float z[79],l[8];unsigned mask,calls;uint64_t t=tri_tick(s);assert(tri_prepare(s,t,1,l,z,&mask,&calls));check_candidate(f+i,z);memcpy(zs+79*i,z,316);memcpy(ls+8*i,l,32);ms[i]=mask;assert(tri_commit(s,t,b[i],e[2*i].kind,e[2*i].value,e[2*i+1].kind,e[2*i+1].value));}
}
static void candidate_observed(oracle*o,pubs*p,const uint8_t*b,const rt_event*e,size_t n){
 /* R9E scalar side is advanced above; run the unchanged annotated prefill
  * on the other reference, then retain independent oracle/state checks. */
 float z[32*79],l[32*8],zs[32*79],ls[32*8];unsigned m[32],ms[32];uint64_t a=now_ns();candidate_block(b,e,n,zs,ls,ms);scalar_ns+=now_ns()-a;a=now_ns();assert(stream_prefill(s+1,b,e,n,z,l,m)==1);prefill_ns+=now_ns()-a;assert(!memcmp(z,zs,n*316)&&!memcmp(l,ls,n*32)&&!memcmp(m,ms,n*sizeof(unsigned)));
 for(size_t i=0;i<n;i++){oracle_check(o,z+79*i);publication_check(p,z+79*i);oracle_append(o,e+2*i);}ticks+=n;checks+=88*n;relations+=40*n;pub_checks+=6*n;state_equal();state_checks++;
}
static void candidate_generated(oracle*o,pubs*p){
 spine_frame f;float z[2][79],l[2][8];unsigned m[2],c;uint8_t b[2];double u[8]={.5,.5,.5,.5,.5,.5,.5,.5};rt_event e[2];for(unsigned d=0;d<2;d++)e[d]=(rt_event){(o->tracks&(1u<<d))?RT_UNKNOWN:RT_INACTIVE,0};
 uint64_t t=spine_tick(candidate_spine);assert(spine_prepare(candidate_spine,t,&f));
 for(unsigned i=0;i<2;i++){double sc[8][8];uint64_t counts[8],obs=s[i].observations;memcpy(sc,s[i].scores,sizeof sc);memcpy(counts,s[i].counts,sizeof counts);assert(tri_prepare(s+i,t,0,l[i],z[i],m+i,&c)&&c==1);if(!i)check_candidate(&f,z[i]);assert(tri_sample(s+i,t,u,b+i)&&tri_commit(s+i,t,b[i],e[0].kind,e[0].value,e[1].kind,e[1].value));assert(!memcmp(sc,s[i].scores,sizeof sc)&&!memcmp(counts,s[i].counts,sizeof counts)&&obs==s[i].observations);feedback++;}
 assert(!memcmp(z[0],z[1],316)&&!memcmp(l[0],l[1],32)&&m[0]==m[1]&&b[0]==b[1]);assert(!r10b_advance(binding_mem,1,p->clock[0]+1)&&!r10b_invalidate(binding_mem,2)&&!spine_commit(candidate_spine,f.protocol.base.epoch,t+1,b[0],e));control_checks+=3;
 assert(spine_commit(candidate_spine,f.protocol.base.epoch,t,b[0],e));oracle_check(o,z[1]);publication_check(p,z[1]);oracle_append(o,e);generated++;state_equal();state_checks++;
}
typedef int (*forecast_fn)(const float*,double*);
typedef struct {forecast_fn f;double q[48];unsigned calls;} captured;
static int capture(void*p,const float*x,double*q){captured*c=p;if(c->calls++||!c->f(x,q))return 0;memcpy(c->q,q,sizeof c->q);return 1;}
typedef struct {atomic_uint phase;unsigned domain,cycle,skip,corrupt,fresh;forecast_fn forecast;uint8_t packet[32],snapshot[2048];size_t length;int16_t result[8];mr_request key[2];void*ports[2];uint64_t compute_ns,begin,end;} live_job;
static bound_policy bp[2];
static void set_phase(live_job*j,unsigned n){atomic_store_explicit(&j->phase,n,memory_order_release);}
static void* work(void*arg){live_job*j=arg;for(;;){unsigned ph;do{ph=atomic_load_explicit(&j->phase,memory_order_acquire);if(!ph||ph==4)sched_yield();}while(!ph||ph==4);if(ph==5)return NULL;assert(ph==1);
 uint8_t copy[2][2048];size_t n;for(unsigned i=0;i<2;i++){assert(concurrent_worker_claim(j->ports[i],j->key+i,copy[i],sizeof copy[i],&n)&&n==j->length&&!memcmp(copy[i],j->snapshot,n));}assert(samekey(j->key,j->key+1));
 uint64_t start=now_ns();j->begin=start;memset(j->result,0,sizeof j->result);
 r10b_result actual;captured cap={.f=j->forecast};assert(r10b_work(binding_mem,j->domain,capture,&cap,j->skip,j->corrupt,&actual)==1&&samekey(&actual.key,j->key));
 if(j->domain==1){int f=bp_start(bp,j->key);assert(f>=0&&bp_start(bp+1,j->key+1)==f);j->fresh=(unsigned)f;double q[48];float history[512];memcpy(history,copy[0],sizeof history);if(f&&!j->skip){assert(cap.calls==1&&!memcmp(history,j->snapshot,sizeof history));memcpy(q,cap.q,sizeof q);for(unsigned i=0;i<2;i++)assert(bp_complete(bp+i,q));}double v[2],raw[2];int age[2];for(unsigned i=0;i<2;i++)assert(bp_predict(bp+i,v+i,age+i,raw+i));assert(v[0]==v[1]&&age[0]==age[1]&&raw[0]==raw[1]);j->result[1]=(int16_t)nearbyint(fmax(-1.,fmin(1.,v[0]/3.))*4096.);for(unsigned i=0;i<2;i++)assert(bp_finish(bp+i,j->key+i,j->skip));assert(actual.fresh==f&&actual.age==age[0]&&actual.value==v[0]&&actual.raw==raw[0]&&actual.success==!j->skip&&cap.calls==(unsigned)(f&&!j->skip));}
 else {uint8_t code[2];for(unsigned i=0;i<2;i++)assert(cognitive_query(copy[i],n,code+i)&&verify_relation(j->packet,code[i]));assert(code[0]==code[1]);unsigned r=code[0]^(j->corrupt?8u:0u);int valid=verify_relation(j->packet,r);assert(valid==!j->corrupt);j->result[2]=(int16_t)((r*8192+7)/15-4096);for(unsigned k=0;k<4;k++)j->result[3+k]=(r&(8u>>k))?4096:-4096;for(unsigned i=0;i<2;i++)assert(concurrent_worker_finish(j->ports[i],j->key+i,valid?j->result:NULL));}
 assert(!memcmp(actual.result,j->result,sizeof j->result));assert(actual.success==(j->domain==1?!j->skip:!j->corrupt));
 j->end=now_ns();j->compute_ns+=j->end-start;set_phase(j,4);
 }}
static int surrogate(const float*x,double*q){struct timespec pause={0,1000000};nanosleep(&pause,NULL);for(unsigned i=0;i<16;i++){q[3*i]=x[511]-.5;q[3*i+1]=x[511];q[3*i+2]=x[511]+.5;}return 1;}
/* One owner, two independent lanes. No claim/finish barriers; no waiting in
 * the expressive loop. TEMP source is pull-driven, one consecutive history
 * per available mailbox. Cognitive clock advances independently every four
 * observed blocks; occupied cognitive slots apply bounded backpressure.
 * This is a bounded paired qualification scheduler, not a production API. */
#define MAX_BLOCKS 16384u
#define MAX_COG 256u
static unsigned phase(live_job*j){return atomic_load_explicit(&j->phase,memory_order_acquire);}
int continuous_run(unsigned tracks,unsigned seed,unsigned cycles,const float*history,forecast_fn forecast,uint64_t*out){
 if(tracks>3||!cycles||cycles>64||cycles%32||!history||!forecast||!out)return 0;
 ticks=checks=relations=pub_checks=state_checks=generated=feedback=scalar_ns=prefill_ns=0;init_pair(tracks,seed);(void)match_observed;(void)match_generated;frame_checks=policy_bytes_checks=control_checks=0;candidate_spine=calloc(1,spine_bytes());binding_mem=calloc(1,r10b_bytes());assert(candidate_spine&&binding_mem&&spine_align()<=_Alignof(max_align_t)&&r10b_align()<=_Alignof(max_align_t));assert(r10b_init(binding_mem,r10b_bytes(),candidate_spine,spine_bytes(),seed+1,tracks));for(unsigned i=0;i<2;i++)assert(bp_init(bp+i,sizeof bp[i],s+i));
 live_job jobs[2]={0};pthread_t th[2];for(unsigned d=0;d<2;d++){jobs[d].domain=d+1;jobs[d].forecast=forecast;for(unsigned i=0;i<2;i++){jobs[d].ports[i]=tri_port(s+i,d+1);assert(jobs[d].ports[i]);}atomic_init(&jobs[d].phase,0);assert(!pthread_create(th+d,NULL,work,jobs+d));}
 oracle o={.tracks=tracks};pubs p={0};uint64_t count[2][4]={{0}},issued[2]={0},fresh=0,forecast_rows=0,skips=0,policy_checks=0,overlap[2]={0},pending_blocks[2]={0},done_blocks[2]={0},both=0,cog_busy=0,temp_busy=0,hop_counts[8]={0},max_pending[2]={0},gen_pending[2]={0},collect_delay[2]={0};uint8_t bytes[32];rt_event events[64];unsigned blocks=0;uint64_t start=now_ns();mailbox_safe=0;
 for(;;){
  /* Collect only at the beginning of a block. Phase 4 is worker-owned
   * release, after both mailbox finishes and job metadata writes. */
  for(unsigned d=0;d<2;d++)if(phase(jobs+d)==4){live_job*j=jobs+d;assert(s[0].d.active[d]&&s[1].d.active[d]);uint64_t t=now_ns();collect_delay[d]+=t-j->end;
   unsigned invalidated=d?((issued[d]-1)%4==3):((issued[d]-1)%32==16||j->skip);uint64_t age=p.clock[d]-j->key[0].origin;unsigned expected=(d?j->corrupt:j->skip)?3:(invalidated||age>=(d?5u:6u))?2:1;
   for(unsigned i=0;i<2;i++){int rc=d?tri_collect(s+i,2):bp_collect(bp+i,s+i);assert(rc==(int)expected);if(!d)assert(bp_last(bp+i)==rc);}
   assert(r10b_collect(binding_mem,d+1)==(int)expected);assert(!r10b_collect(binding_mem,d+1));control_checks++;count[d][expected]++;if(expected==1){p.present[d]=1;p.origin[d]=j->key[0].origin;p.published[d]=j->result[d+1];}
   if(!d){assert(!memcmp(&bp[0].storage,&bp[1].storage,sizeof(policy)));assert(bp[0].storage.finalized==(int64_t)issued[0]&&!bp[0].storage.staged);if(expected!=1){assert(!bp[0].storage.pending[(issued[0]-1)%6].mask&&!bp[0].storage.has);}policy actual_policy;assert(r10b_policy_copy(binding_mem,&actual_policy,sizeof actual_policy)&&!memcmp(&actual_policy,&bp[0].storage,sizeof actual_policy));policy_bytes_checks+=sizeof actual_policy;policy_checks++;fresh+=j->fresh;forecast_rows+=j->fresh&&!j->skip;skips+=j->skip;assert(!j->skip||j->fresh);}
   assert(j->end>=j->begin&&j->begin>=start);overlap[d]+=j->end-j->begin;set_phase(j,0);
  }
  if(issued[0]==cycles&&!s[0].d.active[0]&&issued[1]>=16&&!s[0].d.active[1])break;
  assert(blocks<MAX_BLOCKS);
  /* TEMP pulls next observed history only when previous policy finalized.
   * Busy time is recorded as backpressure, never skipped history ticks. */
  if(issued[0]<cycles){if(!s[0].d.active[0]){live_job*j=jobs;assert(phase(j)==0);unsigned t=(unsigned)issued[0];advance_domain(&p,1,t+1);assert(r10b_advance(binding_mem,1,t+1));j->skip=t%32==8;j->length=2048;memcpy(j->snapshot,history+t,2048);
    for(unsigned i=0;i<2;i++){assert(tri_issue(s+i,1,j->snapshot,j->length)&&bp_arm(bp+i,s+i));}float history_copy[512];memcpy(history_copy,j->snapshot,sizeof history_copy);float bad[512];memcpy(bad,history_copy,sizeof bad);bad[0]=NAN;assert(!r10b_issue_temp(binding_mem,t+1,bad)&&!r10b_issue_temp(binding_mem,t+2,history_copy));control_checks+=2;assert(r10b_issue_temp(binding_mem,t+1,history_copy)&&!r10b_issue_temp(binding_mem,t+1,history_copy));control_checks++;if(j->skip||t%32==16){invalidate_pair(&p,1);assert(r10b_invalidate(binding_mem,1));}issued[0]++;set_phase(j,1);
   }else temp_busy++;}
  if(blocks%4==0){advance_domain(&p,2,p.clock[1]+1);assert(r10b_advance(binding_mem,2,p.clock[1]));if(issued[1]<MAX_COG&&(issued[0]<cycles||s[0].d.active[0]||issued[1]<16)){
    if(!s[0].d.active[1]){live_job*j=jobs+1;assert(phase(j)==0);unsigned t=(unsigned)issued[1];j->corrupt=t%4==2;j->length=1027;memset(j->packet,0,32);unsigned hops=1+t%8;j->packet[1]=(uint8_t)hops;j->packet[2]=(uint8_t)hops;j->packet[30]=63;j->packet[31]=58;
     for(unsigned k=0;k<9;k++){j->packet[3+3*k]=(uint8_t)k;j->packet[4+3*k]=(uint8_t)(k+1);j->packet[5+3*k]=(uint8_t)((t+k)%16);}assert(parse_prompt(j->packet,j->snapshot));for(unsigned i=0;i<2;i++){assert(tri_issue(s+i,2,j->snapshot,j->length));}uint8_t bad[32];memcpy(bad,j->packet,32);bad[2]=0;assert(!r10b_issue_cog(binding_mem,p.clock[1],bad)&&!r10b_issue_cog(binding_mem,p.clock[1]+1,j->packet));control_checks+=2;assert(r10b_issue_cog(binding_mem,p.clock[1],j->packet)&&!r10b_issue_cog(binding_mem,p.clock[1],j->packet));control_checks++;if(t%4==3){invalidate_pair(&p,2);assert(r10b_invalidate(binding_mem,2));}issued[1]++;hop_counts[hops-1]++;set_phase(j,1);
    }else cog_busy++;
   }}
  unsigned active[2]={s[0].d.active[0],s[0].d.active[1]};if(active[0]&&active[1])both++;for(unsigned d=0;d<2;d++){assert(active[d]==s[1].d.active[d]&&active[d]<=1);if(active[d]){pending_blocks[d]++;max_pending[d]=1;}}
  input(tracks,bytes,events,32);candidate_observed(&o,&p,bytes,events,32);blocks++;
  /* Count whole blocks with a DONE completion at the end but not yet
   * collected. This is not a claim that DONE held for the whole block. */
  for(unsigned d=0;d<2;d++)if(active[d]&&phase(jobs+d)==4)done_blocks[d]++;
  if(blocks%4==0){for(unsigned d=0;d<2;d++)gen_pending[d]+=s[0].d.active[d];candidate_generated(&o,&p);}
 }
 uint64_t wall=now_ns()-start;mailbox_safe=1;state_equal();for(unsigned i=0;i<2;i++)assert(tri_drained(s+i));for(unsigned d=0;d<2;d++){assert(phase(jobs+d)==0);set_phase(jobs+d,5);assert(!pthread_join(th[d],NULL));assert(overlap[d]==jobs[d].compute_ns&&overlap[d]<=wall&&count[d][1]+count[d][2]+count[d][3]==issued[d]);}
 assert(r10b_drained(binding_mem)&&spine_tick(candidate_spine)==ticks+generated&&frame_checks==ticks+generated&&policy_bytes_checks==cycles*sizeof(policy));free(binding_mem);free(candidate_spine);
 assert(issued[0]==cycles&&policy_checks==cycles&&bp[0].storage.finalized==(int64_t)cycles&&issued[1]>=16&&issued[1]<=MAX_COG&&blocks<=MAX_BLOCKS&&ticks==32u*blocks&&generated==blocks/4);
 uint64_t v[]={ticks,checks,relations,pub_checks,state_checks,generated,feedback,count[0][1],count[0][2],count[0][3],count[1][1],count[1][2],count[1][3],fresh,forecast_rows,skips,policy_checks,sizeof(tri)+sizeof(bound_policy),jobs[0].compute_ns,jobs[1].compute_ns,wall,blocks,issued[0],issued[1],pending_blocks[0],pending_blocks[1],both,done_blocks[0],done_blocks[1],temp_busy,cog_busy,gen_pending[0],gen_pending[1],max_pending[0],max_pending[1],collect_delay[0],collect_delay[1],scalar_ns,prefill_ns,hop_counts[0],hop_counts[1],hop_counts[2],hop_counts[3],hop_counts[4],hop_counts[5],hop_counts[6],hop_counts[7],p.clock[0],p.clock[1],frame_checks,policy_bytes_checks,control_checks,r10b_bytes(),spine_bytes(),sizeof(policy)};memcpy(out,v,sizeof v);return 1;
}

#include "controls.inc"
int main(void){printf("CONTROL %u\n",binding_controls());float x[575];uint64_t out[55];for(unsigned i=0;i<575;i++)x[i]=(float)(i%37)*.03125f;for(unsigned m=0;m<4;m++){assert(continuous_run(m,98950+m,32,x,surrogate,out));printf("%u",m);for(unsigned j=0;j<55;j++)printf(" %llu",(unsigned long long)out[j]);puts("");}return 0;}
