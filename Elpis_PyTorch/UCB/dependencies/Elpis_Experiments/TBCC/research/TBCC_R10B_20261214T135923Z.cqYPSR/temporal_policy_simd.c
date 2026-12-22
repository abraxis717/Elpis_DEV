#include "temporal_policy.h"
#include <math.h>
#include <string.h>
#include <limits.h>
#include <immintrin.h>
#if !defined(__AVX2__)
#error AVX2 required for R8C
#endif
#define MAGIC UINT64_C(0x454c505450303831)
typedef struct {int64_t target,rev;double p[5];unsigned mask;} record;
typedef struct {uint64_t magic;int64_t tick,rev,origin,matured,refreshes,reuses,finalized,rejected;int ready,staged,new_source,has;float x[512];double q[16],loss[5],scale;record pending[6];} policy;
size_t tp_bytes(void){return sizeof(policy);}
size_t tp_align(void){return _Alignof(policy);}
static int aligned(const void *p){return p && (uintptr_t)p%_Alignof(policy)==0;}
static int valid(const policy *p){return aligned(p)&&p->magic==MAGIC;}
int tp_init(void *mem,size_t bytes){if(!aligned(mem)||bytes!=sizeof(policy))return 0;policy *p=mem;memset(p,0,sizeof(*p));p->magic=MAGIC;p->tick=p->rev=p->origin=-1;return 1;}
static void clear_cache(policy *p){p->has=0;p->origin=-1;memset(p->q,0,sizeof(p->q));}
int tp_start(void *mem,const float x[512],int64_t tick,int64_t rev){
 policy *p=mem;if(!valid(p)||!x||p->ready||p->staged||tick<0||tick>INT64_MAX-6||tick!=p->tick+1||rev<0||rev<p->rev)return -1;
 int changed=p->rev>=0&&rev!=p->rev;
 for(int i=0;i<512;i++){if(!isfinite(x[i]))return -1;if(i<511&&p->tick>=0&&!changed&&x[i]!=p->x[i+1])return -1;}
 policy next=*p; if(changed){clear_cache(&next);memset(next.pending,0,sizeof(next.pending));memset(next.loss,0,sizeof(next.loss));}
 if(next.scale==0){double m=0,v=0;for(int i=0;i<512;i++)m+=x[i];m/=512;for(int i=0;i<512;i++){double d=x[i]-m;v+=d*d;}next.scale=fmax(.1,sqrt(v/512));}
 record *r=&next.pending[tick%6];if(r->mask){if(r->target!=tick||r->rev!=rev||next.matured==INT64_MAX)return -1;for(int i=0;i<5;i++)if(r->mask&(1u<<i)){next.loss[i]=.8*next.loss[i]+.2*fabs((double)x[511]-r->p[i])/next.scale;if(!isfinite(next.loss[i]))return -1;}next.matured++;memset(r,0,sizeof(*r));}
 next.tick=tick;next.rev=rev;memcpy(next.x,x,sizeof(next.x));next.ready=1;next.new_source=changed||tick%8==0;if(next.new_source)clear_cache(&next);*p=next;return p->new_source;
}
int tp_complete(void *mem,const double q[48]){policy *p=mem;if(!valid(p)||!q||!p->new_source||!p->ready||p->staged||p->has||p->refreshes==INT64_MAX)return 0;for(int i=0;i<16;i++){const double *r=q+3*i;if(!isfinite(r[0])||!isfinite(r[1])||!isfinite(r[2])||r[0]>r[1]||r[1]>r[2])return 0;}for(int i=0;i<16;i++)p->q[i]=q[3*i+1];p->origin=p->tick;p->has=1;p->refreshes++;return 1;}
int tp_predict(void *mem,double *value,int *age,double *raw){policy *p=mem;if(!valid(p)||!value||!age||!raw||!p->ready||p->staged||p->pending[p->tick%6].mask)return 0;
 const float *x=p->x;double ma=0,mb=0,den=0,num=0;for(int i=448;i<511;i++){ma+=x[i];mb+=x[i+1];}ma/=63;mb/=63;for(int i=448;i<511;i++){double a=x[i]-ma,b=x[i+1]-mb;den+=a*a;num+=a*b;}double rho=den>1e-12?fmax(-.99,fmin(.99,num/den)):0.;double ar=x[511],intercept=mb-rho*ma;for(int i=0;i<6;i++)ar=intercept+rho*ar;
 /* Parallelize independent lag accumulators, not the reduction over time.
  * Lane j computes lag (l-j); each lane adds residuals in original order. */
 double errors[57];const __m256d sign=_mm256_set1_pd(-0.0);
 for(int l=64;l>=12;l-=4){__m256d e=_mm256_setzero_pd();
  for(int i=448;i<512;i++){__m256d a=_mm256_set1_pd((double)x[i]);
   __m256d b=_mm256_cvtps_pd(_mm_loadu_ps(x+i-l));
   e=_mm256_add_pd(e,_mm256_andnot_pd(sign,_mm256_sub_pd(a,b)));}
  double lane[4];_mm256_storeu_pd(lane,e);for(int j=0;j<4;j++)errors[l-j-8]=lane[j];}
 double e8=0;for(int i=448;i<512;i++)e8+=fabs((double)x[i]-x[i-8]);errors[0]=e8;
 int lag=8;double best=INFINITY;for(int l=8;l<=64;l++){double e=errors[l-8];if(e<best){best=e;lag=l;}}
 double vals[5]={0,0,x[511],ar,x[517-lag]};int a=-1,first=2;double r=0;
 if(p->has){int64_t delta=p->tick-p->origin;if(delta<0||delta>=8||p->reuses==INT64_MAX)return 0;a=(int)delta;r=p->q[a+5];vals[0]=r;vals[1]=a==0?r:r+((double)x[511]-p->q[a-1])*pow(fmax(0.,rho),6);first=0;}
 double mn=p->loss[first],sum=0,acc=0;for(int i=first;i<5;i++)mn=fmin(mn,p->loss[i]);for(int i=first;i<5;i++){if(!isfinite(vals[i]))return 0;double w=exp(-8*(p->loss[i]-mn));sum+=w;acc+=w*vals[i];}double v=acc/sum;if(!isfinite(v))return 0;
 record *rec=&p->pending[p->tick%6];rec->target=p->tick+6;rec->rev=p->rev;memcpy(rec->p,vals,sizeof(vals));rec->mask=first?28u:31u;p->ready=0;p->staged=1;if(a>0)p->reuses++;*value=v;*age=a;*raw=r;return 1;
}
int tp_finalize(void *mem,int admitted){policy *p=mem;if(!valid(p)||!p->staged||(admitted!=0&&admitted!=1)||p->finalized==INT64_MAX||(!admitted&&p->rejected==INT64_MAX))return 0;if(!admitted){memset(&p->pending[p->tick%6],0,sizeof(record));if(p->new_source)clear_cache(p);p->rejected++;}p->staged=0;p->finalized++;return 1;}
int tp_view(const void *mem,int64_t meta[12],double loss[5],double *scale,double q[16]){const policy *p=mem;if(!valid(p)||!meta||!loss||!scale||!q)return 0;int64_t m[12]={p->tick,p->rev,p->origin,p->matured,p->refreshes,p->reuses,p->finalized,p->rejected,p->ready,p->staged,p->new_source,p->has};memcpy(meta,m,sizeof(m));memcpy(loss,p->loss,sizeof(p->loss));*scale=p->scale;memcpy(q,p->q,sizeof(p->q));return 1;}
