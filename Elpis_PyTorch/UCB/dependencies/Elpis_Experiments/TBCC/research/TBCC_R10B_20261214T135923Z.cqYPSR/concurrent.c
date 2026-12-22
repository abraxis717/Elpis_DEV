#include "session.c"
#include "concurrent.h"
#define CONCURRENT_MAGIC UINT64_C(0x5442434352364631)
typedef struct {uint64_t magic;session owner;} concurrent;
static session *inner(void*p){concurrent*c=p;return c&&c->magic==CONCURRENT_MAGIC?&c->owner:NULL;}
static const session *cinner(const void*p){const concurrent*c=p;return c&&c->magic==CONCURRENT_MAGIC?&c->owner:NULL;}
size_t concurrent_bytes(void){return sizeof(concurrent);}
size_t concurrent_align(void){return _Alignof(concurrent);}
int concurrent_init(void*p,size_t n,const float*w,size_t count,uint64_t epoch,unsigned arm,unsigned mask){
 if(!p||n<sizeof(concurrent)||(uintptr_t)p%_Alignof(concurrent))return 0;
 concurrent*c=p;if(!session_init(&c->owner,sizeof c->owner,w,count,epoch,arm,mask,1,2,0))return 0;c->magic=CONCURRENT_MAGIC;return 1;
}
void *concurrent_worker_port(void*p){session*x=inner(p);return external_ready(x)?&x->s.box:NULL;}
uint64_t concurrent_tick(const void*p){return session_tick(cinner(p));}
int concurrent_prepare(void*p,uint64_t t,float*l,float*z){return session_prepare(inner(p),t,0,l,z);}
int concurrent_sample(const void*p,uint64_t t,const double*u,uint8_t*b){return session_sample(cinner(p),t,u,b);}
int concurrent_commit(void*p,uint64_t t,unsigned b,unsigned k0,unsigned v0,unsigned k1,unsigned v1){return session_commit(inner(p),t,b,k0,v0,k1,v1);}
int concurrent_advance(void*p,unsigned d,uint64_t t){return session_advance(inner(p),d,t);}
int concurrent_invalidate(void*p,unsigned d){return session_invalidate(inner(p),d);}
int concurrent_issue(void*p,unsigned d,const uint8_t*b,size_t n){return session_issue(inner(p),d,b,n);}
int concurrent_collect(void*p){return session_collect(inner(p));}
/* Worker never reads owner state. Acquire READY before reading mailbox
 * metadata; owner cannot recycle the slot until DONE has been published. */
int concurrent_worker_claim(void*p,mr_request*key,uint8_t*b,size_t cap,size_t*n){
 mr_mailbox*m=p;mr_job j;if(!m||!key||!b||!n||atomic_load_explicit(&m->phase,memory_order_acquire)!=MR_READY||cap<m->length)return 0;
 if(!mr_claim(m,&j))return 0;
 *key=j.key;*n=j.length;memcpy(b,j.snapshot,j.length);return 1;
}
int concurrent_worker_finish(void*p,const mr_request*key,const int16_t*v){return mr_finish(p,key,v);}
int concurrent_drained(const void*p){const session*x=cinner(p);return admitted(x)&&!x->s.ready&&!x->s.s.dy.base.outstanding&&atomic_load_explicit(&x->s.box.phase,memory_order_acquire)==MR_IDLE;}
