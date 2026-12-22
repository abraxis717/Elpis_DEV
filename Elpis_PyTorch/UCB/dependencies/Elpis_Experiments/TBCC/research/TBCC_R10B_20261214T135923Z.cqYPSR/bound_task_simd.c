/* Native owner-side reconciliation of the pinned R8A policy and actual
 * TEMP mailbox. One bound sidecar per expressive session. The worker
 * owns the policy from start until mr_finish release; the owner owns it
 * after acquiring MR_DONE, until the next arm. No heap or I/O. */
#include "task_complement.c"
#include "temporal_policy_simd.c"
#define BP_MAGIC UINT64_C(0x454c504953384231)
enum { BP_IDLE, BP_ARMED, BP_STARTED, BP_PREDICTED, BP_PUBLISHED };
typedef struct {
 uint64_t magic; tri *owner; mr_mailbox *box; mr_request key;
 uint64_t last_origin,epoch; unsigned seen; atomic_uint phase; int last_rc;
 double value; policy storage;
} bound_policy;
static int bp_valid(const bound_policy*b){return b&&(uintptr_t)b%_Alignof(bound_policy)==0&&b->magic==BP_MAGIC;}
static int bp_same(const mr_request*a,const mr_request*b){return a&&b&&a->epoch==b->epoch&&a->id==b->id&&a->origin==b->origin&&a->revision==b->revision&&a->ttl==b->ttl&&a->byte_origin==b->byte_origin&&a->domain==b->domain;}
static unsigned bp_phase(const bound_policy*b){return atomic_load_explicit(&b->phase,memory_order_acquire);}
size_t bp_bytes(void){return sizeof(bound_policy);}
size_t bp_align(void){return _Alignof(bound_policy);}
int bp_init(void*mem,size_t n,void*owner){
 tri*s=tri_get(owner);if(!mem||n!=sizeof(bound_policy)||(uintptr_t)mem%_Alignof(bound_policy)||!s||!tri_drained(s)||tp_bytes()!=sizeof(((bound_policy*)0)->storage))return 0;
 bound_policy*b=mem;memset(b,0,sizeof *b);b->owner=s;b->epoch=dual_base(&s->d)->core.epoch;b->box=dual_box(&s->d,1);atomic_init(&b->phase,BP_IDLE);if(!atomic_is_lock_free(&b->phase)||!tp_init(&b->storage,sizeof b->storage))return 0;b->magic=BP_MAGIC;return 1;
}
int bp_arm(void*mem,void*owner){
 bound_policy*b=mem;if(!bp_valid(b)||owner!=b->owner||bp_phase(b)!=BP_IDLE)return 0;
 tri*s=tri_get(owner);if(!s||!external_ready(dual_owner(&s->d))||!s->d.active[0]||atomic_load_explicit(&b->box->phase,memory_order_acquire)!=MR_READY)return 0;
 mr_request*k=&s->d.pending[0];if(k->domain!=1||k->epoch!=b->epoch||!bp_same(k,&b->box->key)||b->box->length!=2048||!k->id||(b->seen&&(b->last_origin==UINT64_MAX||k->origin!=b->last_origin+1)))return 0;
 b->key=*k;atomic_store_explicit(&b->phase,BP_ARMED,memory_order_release);return 1;
}
/* Worker APIs access the claimed immutable TEMP snapshot, never mr_state.
 * Cancellation increments the mailbox revision, not the history revision.
 * This phase supports the qualified uncorrected continuous history only. */
int bp_start(void*mem,const mr_request*k){
 bound_policy*b=mem;if(!bp_valid(b)||bp_phase(b)!=BP_ARMED||!bp_same(k,&b->key)||atomic_load_explicit(&b->box->phase,memory_order_acquire)!=MR_RUNNING||!bp_same(k,&b->box->key)||b->box->length!=2048)return -1;
 int64_t m[12];double loss[5],scale,q[16];float x[512];if(!tp_view(&b->storage,m,loss,&scale,q))return -1;memcpy(x,b->box->snapshot,sizeof x);
 int r=tp_start(&b->storage,x,m[0]+1,0);if(r<0)return r;b->last_origin=k->origin;b->seen=1;atomic_store_explicit(&b->phase,BP_STARTED,memory_order_release);return r;
}
int bp_complete(void*mem,const double*q){bound_policy*b=mem;return bp_valid(b)&&bp_phase(b)==BP_STARTED&&tp_complete(&b->storage,q);}
int bp_predict(void*mem,double*v,int*a,double*r){bound_policy*b=mem;if(!bp_valid(b)||bp_phase(b)!=BP_STARTED||!tp_predict(&b->storage,v,a,r))return 0;b->value=*v;atomic_store_explicit(&b->phase,BP_PREDICTED,memory_order_release);return 1;}
/* Round-to-nearest-even, independent of the ambient rounding mode. */
static int16_t bp_quant(double x){double v=fmax(-1.,fmin(1.,x/3.))*4096.,lo=floor(v),f=v-lo;return (int16_t)(lo+(f>.5||(f==.5&&fmod(lo,2.)!=0.)));}
int bp_finish(void*mem,const mr_request*k,int skip){
 bound_policy*b=mem;if(!bp_valid(b)||bp_phase(b)!=BP_PREDICTED||!bp_same(k,&b->key)||(skip!=0&&skip!=1)||atomic_load_explicit(&b->box->phase,memory_order_acquire)!=MR_RUNNING||!bp_same(k,&b->box->key))return 0;
 int64_t m[12];double loss[5],scale,q[16];if(!tp_view(&b->storage,m,loss,&scale,q)||!m[9]||(skip&&(!m[10]||m[11]))||(!skip&&m[10]&&!m[11]))return 0;
 int16_t v[8]={0};v[1]=bp_quant(b->value);
 /* The owner reads phase and policy only after the mailbox release. */
 atomic_store_explicit(&b->phase,BP_PUBLISHED,memory_order_release);
 return mr_finish(b->box,k,skip?NULL:v);
}
/* No caller-supplied admission boolean. Validate the actual outstanding
 * ticket and staged policy before native collection. Precompute both
 * possible reconciliations to make post-collection finalization infallible. */
int bp_collect(void*mem,void*owner){
 bound_policy*b=mem;if(!bp_valid(b)||owner!=b->owner)return -1;tri*s=tri_get(owner);if(!s)return -1;
 if(!external_ready(dual_owner(&s->d)))return 0;
 if(atomic_load_explicit(&b->box->phase,memory_order_acquire)!=MR_DONE)return 0;
 if(bp_phase(b)!=BP_PUBLISHED||!s->d.active[0]||!bp_same(&b->key,&s->d.pending[0])||!bp_same(&b->key,&b->box->key))return -1;
 policy accept=b->storage,reject=b->storage;
 if(!tp_finalize(&accept,1)||!tp_finalize(&reject,0))return -1;
 int rc=tri_collect(owner,1);if(rc<=0)return rc;
 b->storage=rc==1?accept:reject;b->last_rc=rc;atomic_store_explicit(&b->phase,BP_IDLE,memory_order_release);return rc;
}
/* Diagnostic read only: caller must be current policy owner; never poll
 * this while another thread is mutating the policy. */
int bp_view(const void*mem,int64_t*m,double*l,double*s,double*q){const bound_policy*b=mem;return bp_valid(b)&&tp_view(&b->storage,m,l,s,q);}
int bp_last(const void*mem){const bound_policy*b=mem;return bp_valid(b)?b->last_rc:-1;}
