#include "batch.h"
#include "multirate.h"
#include <string.h>
static int valid(const mr_state*s){return s&&s->core.epoch&&s->core.ingress.ring&&s->core.ingress.cap;}
static int same(const mr_request*a,const mr_request*b){return a->epoch==b->epoch&&a->id==b->id&&a->origin==b->origin&&a->revision==b->revision&&a->ttl==b->ttl&&a->byte_origin==b->byte_origin&&a->domain==b->domain;}
static uint64_t now(const mr_state*s,unsigned d){return d==MR_EXPRESSIVE?s->core.ingress.f.tick:s->clock[d];}
static int live(const mr_state*s,const mr_request*r){return r->id&&r->domain<MR_DOMAINS&&r->epoch==s->core.epoch&&r->revision==s->revision[r->domain]&&now(s,r->domain)>=r->origin&&now(s,r->domain)-r->origin<r->ttl;}
size_t mr_snapshot(const tb_state*s,uint8_t*out,size_t cap){
 if(!s||!out||!s->ring||!s->cap||s->f.size>cap||!s->f.size)return 0;
 size_t n=s->f.size,start=(size_t)(s->f.tick-n)&s->mask,first=s->cap-start;
 if(first>n)first=n;
 memcpy(out,s->ring+start,first);if(n>first)memcpy(out+first,s->ring,n-first);return n;
}
int mr_init(mr_state*s,uint8_t*r,size_t len,uint32_t cap,uint64_t epoch){
 if(!s||!r||!epoch||!cap||cap>TB_MAX_CAP||(cap&(cap-1u))||len<cap)return 0;
 memset(s,0,sizeof *s);return tc_init(&s->core,r,len,cap,epoch);
}
int mr_mail_init(mr_mailbox*m){if(!m)return 0;atomic_init(&m->phase,MR_IDLE);return atomic_is_lock_free(&m->phase);}
int mr_advance(mr_state*s,unsigned d,uint64_t t){if(!valid(s)||s->core.prepared||d==MR_EXPRESSIVE||d>=MR_DOMAINS||t<s->clock[d]||t>TB_MAX_TICK)return 0;s->clock[d]=t;return 1;}
int mr_invalidate(mr_state*s,unsigned d){if(!valid(s)||s->core.prepared||d>=MR_DOMAINS||s->revision[d]==TB_MAX_TICK)return 0;++s->revision[d];return 1;}
static void views(const mr_state*s,mr_frame*f){
 memset(f,0,sizeof *f);f->epoch=s->core.epoch;f->tick=s->core.ingress.f.tick;memcpy(f->local,s->core.local,sizeof f->local);
 for(unsigned d=0;d<MR_DOMAINS;++d){const mr_publication*p=&s->pub[d];if(live(s,&p->key)){f->pub[d].id=p->key.id;f->pub[d].age=now(s,d)-p->key.origin;memcpy(f->pub[d].value,p->value,sizeof p->value);}}
}
/* R1D: keep the original frame contract, but avoid the redundant legacy
 * tc_frame prepare/commit construction. Legacy tc_issue/complete remains
 * forbidden on mr_state.core, as in R1C. */
_Static_assert(sizeof(mr_view)==32 && sizeof(mr_frame)==128,"frame layout");
static int byte_ready(const mr_state*s){return valid(s)&&s->core.ingress.f.tick<TB_MAX_TICK;}
static int matches(const mr_state*s,const mr_frame*f){
 if(!byte_ready(s)||!f||!s->core.prepared)return 0;
 if(f->epoch!=s->core.epoch||f->tick!=s->core.ingress.f.tick||memcmp(f->local,s->core.local,sizeof f->local))return 0;
 for(unsigned d=0;d<MR_DOMAINS;++d){const mr_publication*p=&s->pub[d];const mr_view*v=&f->pub[d];
  if(live(s,&p->key)){if(v->id!=p->key.id||v->age!=now(s,d)-p->key.origin||memcmp(v->value,p->value,sizeof v->value))return 0;}
  else {const mr_view zero={0};if(memcmp(v,&zero,sizeof zero))return 0;}
 }return 1;
}
static void advance_byte(mr_state*s,uint8_t b){
 tb_frame f;/* caller already verified capacity/tick and ownership */
 (void)tb_tick(&s->core.ingress,b,&f);
 for(unsigned j=0;j<TC_WIDTH;++j){int32_t q=s->core.local[j];int32_t drive=((b>>j)&1u)?TC_LIMIT:-TC_LIMIT;s->core.local[j]=(int16_t)((7*q+drive)/8);}
 s->core.prepared=0;
}
int mr_prepare(mr_state*s,mr_frame*f){if(!byte_ready(s)||!f||s->core.prepared)return 0;views(s,f);s->core.prepared=1;return 1;}
int mr_commit(mr_state*s,const mr_frame*f,uint8_t b){if(!matches(s,f))return 0;advance_byte(s,b);return 1;}
/* Known input only. Output frames are post-assimilation; no collection or
 * external clock/revision change within this bounded batch. */
int mr_prefill_frames(mr_state*s,const uint8_t*b,size_t n,mr_frame*out){
 if(!valid(s)||s->core.prepared||(!b&&n)||(!out&&n)||n>TB_MAX_BATCH||s->core.ingress.f.tick>TB_MAX_TICK||n>TB_MAX_TICK-s->core.ingress.f.tick)return 0;
 for(size_t i=0;i<n;++i){advance_byte(s,b[i]);views(s,&out[i]);}return 1;
}
int mr_prefill_final(mr_state*s,const uint8_t*b,size_t n,mr_frame*out){
 if(!valid(s)||s->core.prepared||(!b&&n)||!out||n>TB_MAX_BATCH||s->core.ingress.f.tick>TB_MAX_TICK||n>TB_MAX_TICK-s->core.ingress.f.tick)return 0;
 for(size_t i=0;i<n;++i){advance_byte(s,b[i]);}views(s,out);return 1;
}
/* Independent streams, one already-predicted byte each. Validate all frames
 * before mutating any stream. Owner alone accesses all states; caller-owned
 * rings, input/output arrays and states must be mutually nonoverlapping. */
int mr_batch_commit(mr_state*const*s,const mr_frame*f,const uint8_t*b,size_t n){
 if(!s||!f||!b||!n||n>MR_MAX_STREAMS)return 0;
 for(size_t i=0;i<n;++i){if(!matches(s[i],&f[i]))return 0;for(size_t j=0;j<i;++j)if(s[i]==s[j])return 0;}
 for(size_t i=0;i<n;++i){advance_byte(s[i],b[i]);}return 1;
}
int mr_issue(mr_state*s,mr_mailbox*m,unsigned d,uint64_t ttl,const uint8_t*p,size_t n){
 if(!valid(s)||!m||s->core.prepared||s->outstanding||s->seq==TB_MAX_TICK||s->core.ingress.f.tick==TB_MAX_TICK||d>=MR_DOMAINS||!ttl||ttl>TB_MAX_TICK||atomic_load_explicit(&m->phase,memory_order_acquire)!=MR_IDLE)return 0;
 if(d==MR_EXPRESSIVE){if(p||n||!s->core.ingress.f.size)return 0;n=mr_snapshot(&s->core.ingress,m->snapshot,sizeof m->snapshot);if(!n)return 0;}
 else {if(!p||!n||n>sizeof m->snapshot)return 0;memcpy(m->snapshot,p,n);}
 s->pending=(mr_request){.epoch=s->core.epoch,.id=++s->seq,.origin=now(s,d),.revision=s->revision[d],.ttl=ttl,.byte_origin=s->core.ingress.f.tick,.domain=d};m->key=s->pending;m->length=(uint32_t)n;s->outstanding=1;atomic_store_explicit(&m->phase,MR_READY,memory_order_release);return 1;
}
int mr_claim(mr_mailbox*m,mr_job*j){if(!m||!j||atomic_load_explicit(&m->phase,memory_order_acquire)!=MR_READY)return 0;j->key=m->key;j->length=m->length;j->snapshot=m->snapshot;atomic_store_explicit(&m->phase,MR_RUNNING,memory_order_release);return 1;}
int mr_finish(mr_mailbox*m,const mr_request*r,const int16_t*p){if(!m||!r||atomic_load_explicit(&m->phase,memory_order_acquire)!=MR_RUNNING||!same(r,&m->key))return 0;m->success=p!=NULL;if(p)memcpy(m->result,p,sizeof m->result);atomic_store_explicit(&m->phase,MR_DONE,memory_order_release);return 1;}
int mr_collect(mr_state*s,mr_mailbox*m){
 if(!valid(s)||!m)return -1;
 if(s->core.prepared||atomic_load_explicit(&m->phase,memory_order_acquire)!=MR_DONE)return 0;
 if(!s->outstanding||!same(&s->pending,&m->key))return -1;
 int rc=3;unsigned good=m->success;
 for(unsigned j=0;j<TC_WIDTH&&good;++j)if(m->result[j]<-TC_LIMIT||m->result[j]>TC_LIMIT)good=0;
 if(good){rc=2;if(live(s,&m->key)){mr_publication*p=&s->pub[m->key.domain];p->key=m->key;memcpy(p->value,m->result,sizeof p->value);rc=1;}}
 s->outstanding=0;atomic_store_explicit(&m->phase,MR_IDLE,memory_order_release);return rc;
}
