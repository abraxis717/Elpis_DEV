/* Task-specific owner-only batching over the qualified R8C runtime.
 * Disjoint caller-owned sessions and buffers; no collection, clock advance,
 * external observations, allocation or I/O inside this invocation. */
#include "bound_task_simd.c"
#define EB_CAP 8u
#define EB_BYTES 4u
static int eb_live(const mr_state*s,const mr_request*k,unsigned domain){
 return k->domain==domain&&k->id&&k->epoch==s->core.epoch&&k->revision==s->revision[domain]&&s->clock[domain]>=k->origin&&s->clock[domain]-k->origin<k->ttl;
}
static int eb_ready(void*p){
 tri*s=tri_get(p);if(!s||!external_ready(dual_owner(&s->d))||s->d.active[1])return 0;
 mr_state*m=dual_base(&s->d);uint64_t t=tri_tick(p);const mr_request*c=&m->pub[2].key;
 if(m->outstanding||t>TB_MAX_TICK-EB_BYTES||!eb_live(m,c,2)||t<c->byte_origin||t-c->byte_origin!=4)return 0;
 if(s->d.active[0]&&eb_live(m,&s->d.pending[0],1))return 0;
 return 1;
}
/* 1 success, 0 preflight rejection (no state or output mutation), -1
 * execution fault (fail-stop; no rollback/retry). Capacity in predicted bytes.
 * Distinct valid aligned session pointers; all arrays nonoverlapping. */
int eb_run(void*const*owners,size_t n,size_t capacity,float*z,float*l,unsigned*m,uint8_t*b){
 if(!owners||!n||n>EB_CAP||capacity<n*EB_BYTES||!z||!l||!m||!b)return 0;
 for(size_t i=0;i<n;i++){
  if(!owners[i]||(uintptr_t)owners[i]%_Alignof(tri)||!eb_ready(owners[i]))return 0;
  for(size_t k=0;k<i;k++)if(owners[i]==owners[k])return 0;
 }
 for(size_t j=0;j<EB_BYTES;j++)for(size_t i=0;i<n;i++){
  size_t k=i*EB_BYTES+j;
  if(!async_byte(owners[i],z+79*k,l+8*k,m+k,b+k))return -1;
 }
 return 1;
}
