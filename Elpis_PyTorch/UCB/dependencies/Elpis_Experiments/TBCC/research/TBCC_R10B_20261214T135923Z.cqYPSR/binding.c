#include "binding.h"
#include <string.h>
#include <math.h>
/* Exact pinned policy implementation, private symbol namespace. */
#define tp_bytes r10b_tp_bytes
#define tp_align r10b_tp_align
#define tp_init r10b_tp_init
#define tp_start r10b_tp_start
#define tp_complete r10b_tp_complete
#define tp_predict r10b_tp_predict
#define tp_finalize r10b_tp_finalize
#define tp_view r10b_tp_view
#include "temporal_policy_simd.c"
#define cognitive_query r10b_cognitive_query
#define verify_relation r10b_verify_relation
#include "cognitive_exact.inc"
#define B_MAGIC UINT64_C(0x454c505431304231)
enum { B_IDLE,B_ISSUED,B_WORKING,B_DONE,B_FAULT };
typedef struct { atomic_uint phase; void *port; mr_request expected; size_t length; uint8_t snapshot[2048],packet[32]; } lane;
typedef struct { uint64_t magic,epoch,last_origin,seq,clock[2],revision[2]; unsigned seen; void *owner; policy p; lane lanes[2]; } binding;
static binding *get(void *mem){binding*b=mem;return b&&(uintptr_t)b%_Alignof(binding)==0&&b->magic==B_MAGIC?b:NULL;}
static unsigned phase(const lane*l){return atomic_load_explicit(&l->phase,memory_order_acquire);}
static void publish(lane*l,unsigned v){atomic_store_explicit(&l->phase,v,memory_order_release);}
size_t r10b_bytes(void){return sizeof(binding);}
size_t r10b_align(void){return _Alignof(binding);}
int r10b_init(void*mem,size_t n,void*owner,size_t owner_n,uint64_t epoch,unsigned tracks){
 if(!mem||n!=sizeof(binding)||(uintptr_t)mem%_Alignof(binding)||!epoch||!spine_init(owner,owner_n,epoch,tracks))return 0;
 binding*b=mem;memset(b,0,sizeof *b);b->owner=owner;b->epoch=epoch;
 for(unsigned d=0;d<2;d++){atomic_init(&b->lanes[d].phase,B_IDLE);if(!atomic_is_lock_free(&b->lanes[d].phase)||!(b->lanes[d].port=spine_port(owner,d+1)))return 0;}
 if(!tp_init(&b->p,sizeof b->p))return 0;
 b->magic=B_MAGIC;return 1;
}
int r10b_advance(void*mem,unsigned d,uint64_t t){binding*b=get(mem);if(!b||d<1||d>2||!spine_advance(b->owner,d,t))return 0;b->clock[d-1]=t;return 1;}
int r10b_invalidate(void*mem,unsigned d){binding*b=get(mem);if(!b||d<1||d>2||!spine_invalidate(b->owner,d))return 0;b->revision[d-1]++;return 1;}
static int issue(binding*b,unsigned d,uint64_t origin,const uint8_t*data,size_t n,const uint8_t*packet){
 lane*l=b->lanes+d-1;if(phase(l)!=B_IDLE||origin!=b->clock[d-1])return 0;
 uint64_t t=spine_tick(b->owner);if(t==UINT64_MAX||!spine_issue(b->owner,d,data,n))return 0;
 l->expected=(mr_request){.epoch=b->epoch,.id=++b->seq,.origin=origin,.revision=b->revision[d-1],.ttl=d==1?6:5,.byte_origin=t,.domain=d};l->length=n;memcpy(l->snapshot,data,n);if(packet)memcpy(l->packet,packet,32);publish(l,B_ISSUED);return 1;
}
int r10b_issue_temp(void*mem,uint64_t origin,const float x[512]){
 binding*b=get(mem);if(!b||!x||!origin||phase(b->lanes)!=B_IDLE||(b->seen&&(b->last_origin==UINT64_MAX||origin!=b->last_origin+1)))return 0;
 /* Reject malformed or nonconsecutive history before occupying the mailbox.
  * The trial is a bounded volatile copy, never the canonical policy. */
 policy trial=b->p;if(trial.tick==INT64_MAX||tp_start(&trial,x,trial.tick+1,0)<0)return 0;
 return issue(b,1,origin,(const uint8_t*)x,2048,NULL);
}
int r10b_issue_cog(void*mem,uint64_t origin,const uint8_t p[32]){binding*b=get(mem);uint8_t snap[1027];if(!b||!origin||!p||phase(b->lanes+1)!=B_IDLE||!parse_prompt(p,snap))return 0;return issue(b,2,origin,snap,sizeof snap,p);}
static int16_t quantize(double x){double v=fmax(-1.,fmin(1.,x/3.))*4096.,lo=floor(v),f=v-lo;return (int16_t)(lo+(f>.5||(f==.5&&fmod(lo,2.)!=0.)));}
int r10b_work(void*mem,unsigned d,r10b_forecast forecast,void*ctx,unsigned skip,unsigned corrupt,r10b_result*out){
 binding*b=get(mem);if(!b||d<1||d>2||!out||skip>1||corrupt>1||(d==1&&(!forecast||corrupt))||(d==2&&skip))return 0;
 lane*l=b->lanes+d-1;unsigned expected=B_ISSUED;if(!atomic_compare_exchange_strong_explicit(&l->phase,&expected,B_WORKING,memory_order_acq_rel,memory_order_acquire))return 0;
 uint8_t snap[2048];size_t n=0;r10b_result r={0};
 if(!spine_worker_claim(l->port,&r.key,snap,sizeof snap,&n)||n!=l->length||memcmp(snap,l->snapshot,n)||r.key.epoch!=l->expected.epoch||r.key.id!=l->expected.id||r.key.domain!=l->expected.domain||r.key.origin!=l->expected.origin||r.key.byte_origin!=l->expected.byte_origin||r.key.ttl!=l->expected.ttl||r.key.revision!=l->expected.revision)goto fault;
 if(d==1){float x[512];double q[48];memcpy(x,snap,sizeof x);r.fresh=tp_start(&b->p,x,b->p.tick+1,0);if(r.fresh<0||(skip&&!r.fresh))goto fault;
  if(r.fresh&&!skip){if(!forecast(ctx,x,q)||!tp_complete(&b->p,q))goto fault;}
  if(!tp_predict(&b->p,&r.value,&r.age,&r.raw))goto fault;
  r.result[1]=quantize(r.value);r.success=!skip;b->last_origin=r.key.origin;b->seen=1;
 }else{uint8_t code;if(!cognitive_query(snap,n,&code)||!verify_relation(l->packet,code))goto fault;unsigned c=code^(corrupt?8u:0u);r.success=verify_relation(l->packet,c);r.result[2]=(int16_t)((c*8192+7)/15-4096);for(unsigned k=0;k<4;k++)r.result[3+k]=(c&(8u>>k))?4096:-4096;}
 if(!spine_worker_finish(l->port,&r.key,r.success?r.result:NULL))goto fault;
 *out=r;publish(l,B_DONE);return 1;
 fault:publish(l,B_FAULT);return -1;
}
int r10b_collect(void*mem,unsigned d){binding*b=get(mem);if(!b||d<1||d>2)return -1;lane*l=b->lanes+d-1;unsigned ph=phase(l);if(ph==B_FAULT)return -1;if(ph!=B_DONE)return 0;
 if(d==1){policy accept=b->p,reject=b->p;if(!tp_finalize(&accept,1)||!tp_finalize(&reject,0))return -1;int rc=spine_collect(b->owner,d);if(rc<=0)return rc;b->p=rc==1?accept:reject;publish(l,B_IDLE);return rc;}
 int rc=spine_collect(b->owner,d);if(rc>0)publish(l,B_IDLE);return rc;
}
int r10b_policy_copy(const void*mem,void*out,size_t n){binding*b=get((void*)mem);if(!b||!out||n!=sizeof(policy)||phase(b->lanes)!=B_IDLE)return 0;memcpy(out,&b->p,n);return 1;}
int r10b_drained(void*mem){binding*b=get(mem);return b&&phase(b->lanes)==B_IDLE&&phase(b->lanes+1)==B_IDLE&&spine_drained(b->owner);}
