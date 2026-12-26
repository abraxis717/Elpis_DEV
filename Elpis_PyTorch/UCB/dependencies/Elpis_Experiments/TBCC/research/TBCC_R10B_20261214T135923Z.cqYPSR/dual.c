#include "selective.c"
#include "dual.h"
#define DUAL_MAGIC UINT64_C(0x5442434352374131)
/* The legacy pending fields are an owner-only scratch binding for the pinned
 * issue/collect functions. Per-domain tickets remain authoritative here.
 * The common sequence, clocks, revisions, publications and byte state remain
 * in the original mr_state. No worker accesses that state. */
typedef struct {selective s;mr_mailbox cognitive;mr_request pending[2];unsigned active[2];uint64_t magic;} dual;
static dual *dual_get(void*p){dual*d=p;return d&&d->magic==DUAL_MAGIC&&get(&d->s)?d:NULL;}
static session *dual_owner(dual*d){return inner(&d->s.c);}
static mr_state *dual_base(dual*d){return &dual_owner(d)->s.s.dy.base;}
static mr_mailbox *dual_box(dual*d,unsigned k){return k==1?&dual_owner(d)->s.box:&d->cognitive;}
static int lane(unsigned k){return k==1||k==2;}
size_t dual_bytes(void){return sizeof(dual);}
size_t dual_align(void){return _Alignof(dual);}
int dual_init(void*p,size_t n,const float*w,size_t count,uint64_t epoch,unsigned mask){if(!p||n<sizeof(dual)||(uintptr_t)p%_Alignof(dual))return 0;dual*d=p;memset(d,0,sizeof *d);if(!select_init(&d->s,sizeof d->s,w,count,epoch,mask)||!mr_mail_init(&d->cognitive))return 0;d->magic=DUAL_MAGIC;return 1;}
void *dual_port(void*p,unsigned k){dual*d=dual_get(p);return d&&lane(k)&&external_ready(dual_owner(d))?dual_box(d,k):NULL;}
uint64_t dual_tick(void*p){dual*d=dual_get(p);return d?select_tick(&d->s):UINT64_MAX;}
int dual_advance(void*p,unsigned k,uint64_t t){dual*d=dual_get(p);return d&&lane(k)&&select_advance(&d->s,k,t);}
int dual_invalidate(void*p,unsigned k){dual*d=dual_get(p);return d&&lane(k)&&select_invalidate(&d->s,k);}
int dual_issue(void*p,unsigned k,const uint8_t*b,size_t n){dual*d=dual_get(p);if(!d||!lane(k)||!external_ready(dual_owner(d))||d->active[k-1])return 0;mr_state*m=dual_base(d);if(m->outstanding)return 0;if(!mr_issue(m,dual_box(d,k),k,k==1?6:5,b,n))return 0;d->pending[k-1]=m->pending;d->active[k-1]=1;m->outstanding=0;memset(&m->pending,0,sizeof m->pending);return 1;}
int dual_collect(void*p,unsigned k){dual*d=dual_get(p);if(!d||!lane(k)||!external_ready(dual_owner(d))||!d->active[k-1])return 0;mr_state*m=dual_base(d);if(m->outstanding){dual_owner(d)->failed=1;return -1;}m->pending=d->pending[k-1];m->outstanding=1;int r=mr_collect(m,dual_box(d,k));m->outstanding=0;memset(&m->pending,0,sizeof m->pending);if(r<0)dual_owner(d)->failed=1;else if(r>0){d->active[k-1]=0;memset(&d->pending[k-1],0,sizeof(mr_request));}return r;}
int dual_drained(void*p){dual*d=dual_get(p);return d&&external_ready(dual_owner(d))&&!d->active[0]&&!d->active[1]&&!dual_base(d)->outstanding&&atomic_load_explicit(&dual_box(d,1)->phase,memory_order_acquire)==MR_IDLE&&atomic_load_explicit(&dual_box(d,2)->phase,memory_order_acquire)==MR_IDLE;}
int dual_scores(void*p,double*s,uint64_t*n){dual*d=dual_get(p);return d&&select_scores(&d->s,s,n);}
int dual_prepare(void*p,uint64_t t,unsigned obs,float*l,float*z,unsigned*m,unsigned*c){dual*d=dual_get(p);return d&&select_prepare(&d->s,t,obs,l,z,m,c);}
int dual_sample(void*p,uint64_t t,const double*u,uint8_t*b){dual*d=dual_get(p);return d&&select_sample(&d->s,t,u,b);}
int dual_commit(void*p,uint64_t t,unsigned b,unsigned k0,unsigned v0,unsigned k1,unsigned v1){dual*d=dual_get(p);return d&&select_commit(&d->s,t,b,k0,v0,k1,v1);}
