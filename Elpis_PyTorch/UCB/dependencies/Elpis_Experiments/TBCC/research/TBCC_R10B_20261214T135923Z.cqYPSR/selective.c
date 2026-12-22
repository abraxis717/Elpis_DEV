#include "concurrent.c"
#include "selective.h"
#include "route_helpers.inc"
/* Owner-only API. The caller asserts provenance before prepare. Generated
 * commits never update scores or observation count. Worker port unchanged.
 * No learned weight update, heap, I/O, or implicit external action authority. */
#define SELECT_MAGIC UINT64_C(0x5442434352364831)
typedef struct {concurrent c;uint64_t magic,observations;double scores[4];float staged[4][8];unsigned observed,audit,choice;} selective;
static selective *get(void*p){selective*s=p;return s&&s->magic==SELECT_MAGIC&&admitted(inner(&s->c))?s:NULL;}
size_t select_bytes(void){return sizeof(selective);}
size_t select_align(void){return _Alignof(selective);}
int select_init(void*p,size_t n,const float*w,size_t count,uint64_t epoch,unsigned mask){if(!p||n<sizeof(selective)||(uintptr_t)p%_Alignof(selective))return 0;selective*s=p;memset(s,0,sizeof *s);if(!concurrent_init(&s->c,sizeof s->c,w,count,epoch,3,mask))return 0;s->magic=SELECT_MAGIC;return 1;}
uint64_t select_tick(void*p){selective*s=get(p);return s?concurrent_tick(&s->c):UINT64_MAX;}
void *select_port(void*p){selective*s=get(p);return s?concurrent_worker_port(&s->c):NULL;}
int select_advance(void*p,unsigned d,uint64_t t){selective*s=get(p);return s&&concurrent_advance(&s->c,d,t);}
int select_invalidate(void*p,unsigned d){selective*s=get(p);return s&&concurrent_invalidate(&s->c,d);}
int select_issue(void*p,unsigned d,const uint8_t*b,size_t n){selective*s=get(p);return s&&concurrent_issue(&s->c,d,b,n);}
int select_collect(void*p){selective*s=get(p);return s?concurrent_collect(&s->c):0;}
int select_drained(void*p){selective*s=get(p);return s&&concurrent_drained(&s->c);}
int select_scores(void*p,double*out,uint64_t*n){selective*s=get(p);if(!s||!out||!n)return 0;memcpy(out,s->scores,sizeof s->scores);*n=s->observations;return 1;}
int select_prepare(void*p,uint64_t t,unsigned observed,float*l,float*z,unsigned*mask,unsigned*calls){
 selective*s=get(p);if(!s||!l||!z||!mask||!calls||observed>1)return 0;session*x=inner(&s->c);if(!external_ready(x)||t!=x->d.tick||t>=TB_MAX_TICK)return 0;
 float o[39];uint8_t r[8],v[8];
 #include "live_features.inc"
 float h[32],q[32];memcpy(h,x->w.emb[x->prev],128);block(&x->w,&x->d,0,h);block(&x->w,&x->d,1,h);norm(h,x->w.nw,x->w.nb,q);
 unsigned a=avail(x->z);s->choice=(!observed&&s->observations<32)?0:choose(s->scores,a,s->observations<32?(size_t)s->observations:32);
 s->observed=observed;s->audit=observed&&(s->observations<32||s->observations%8==0);
 for(unsigned m=0;m<4;m++)if(s->audit||m==s->choice){candidate(&x->w,&x->e,x->z,q,m,s->staged[m]);for(unsigned j=0;j<8;j++)if(!isfinite(s->staged[m][j])){x->failed=1;return 0;}}
 memcpy(x->l,s->staged[s->choice],32);memcpy(l,x->l,32);memcpy(z,x->z,316);*mask=s->choice;*calls=s->audit?4:1;return 1;
}
int select_sample(void*p,uint64_t t,const double*u,uint8_t*b){selective*s=get(p);return s&&concurrent_sample(&s->c,t,u,b);}
int select_commit(void*p,uint64_t t,unsigned b,unsigned k0,unsigned v0,unsigned k1,unsigned v1){selective*s=get(p);if(!s||!concurrent_commit(&s->c,t,b,k0,v0,k1,v1))return 0;if(s->observed){if(s->audit)for(unsigned m=0;m<4;m++)s->scores[m]=.96875*s->scores[m]+.03125*loss(s->staged[m],b);++s->observations;}s->observed=s->audit=0;return 1;}
