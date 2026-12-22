#define _POSIX_C_SOURCE 200809L
#include "quant.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <time.h>
/* Owner-only state. Reuse the qualified ingress ring, no second byte ring. */
typedef struct { int16_t sum[2][8]; } hist_state;
typedef struct { double w[2][31]; float wf[2][32], decay[2][6]; e0_padded e0; } bank;
static void history(const hist_state*h,const mr_frame*f,float*x){
 for(unsigned j=0;j<8;j++)x[j]=f->local[j]/4096.f;
 for(unsigned k=0;k<2;k++){unsigned lim=k?128:32;unsigned n=f->tick<lim?(unsigned)f->tick:lim;float inv=1.f/(float)(n?n:1);for(unsigned j=0;j<8;j++)x[8+8*k+j]=h->sum[k][j]*inv;}
}
static void hist_commit(hist_state*h,const tb_state*r,uint8_t b){
 /* Called after successful native commit, using current tick. Ring >= 256. */
 uint64_t t=r->f.tick-1;
 for(unsigned k=0;k<2;k++){unsigned lim=k?128:32;unsigned old=t>=lim?r->ring[(t-lim)&r->mask]:0;
  for(unsigned j=0;j<8;j++)h->sum[k][j]+=(int16_t)(2*(int)((b>>j)&1)-1-(t>=lim?(2*(int)((old>>j)&1)-1):0));}
}
static void pack(bank*b,const double*w,const double*rho,const float*weights){
 memset(b,0,sizeof *b);memcpy(b->w,w,sizeof b->w);
 for(unsigned d=0;d<2;d++){for(unsigned i=0;i<31;i++)b->wf[d][i]=(float)w[d*31+i];for(unsigned a=0;a<6;a++)b->decay[d][a]=(float)pow(rho[d],a);}
 e0_micro m;memcpy(&m,weights,sizeof m);e0_pack(&m,&b->e0);
}
static float clip(double v){return (float)(v<-1?-1:v>1?1:v);}
__attribute__((target("avx2"))) static float dot_avx(const float*w,const float*z){
 __m256 a=_mm256_mul_ps(_mm256_loadu_ps(w),_mm256_loadu_ps(z));
 for(unsigned k=8;k<32;k+=8)a=_mm256_add_ps(a,_mm256_mul_ps(_mm256_loadu_ps(w+k),_mm256_loadu_ps(z+k)));
 float v[8];_mm256_storeu_ps(v,a);float s=0;for(unsigned i=0;i<8;i++)s+=v[i];return s;
}
static void observe(const bank*b,const mr_frame*f,const float*h,int missing,int simd,float*out){
 static const unsigned ttl[3]={40,6,5};float z[32]={1};memcpy(z+1,h,24*sizeof(float));
 for(unsigned d=0;d<3;d++){
  int present=!missing&&f->pub[d].id!=0;unsigned age=present?(unsigned)f->pub[d].age:0;
  float v=present?f->pub[d].value[d]/4096.f:0;
  if(d&&present)v*=b->decay[d-1][age];
  out[5*d]=h[d];out[5*d+1]=v;out[5*d+2]=(float)age/(float)ttl[d];out[5*d+3]=(float)present;out[5*d+4]=(float)d-1;
  if(d){z[24+d]=v;z[26+d]=out[5*d+2];z[28+d]=(float)present;}
 }
 for(unsigned d=0;d<2;d++){double s=0;if(simd)s=dot_avx(b->wf[d],z);else for(unsigned j=0;j<31;j++)s+=b->w[d][j]*(double)z[j];out[5*(d+1)+1]=clip(s);}
}
/* Modes: 0 protocol, 1 +history, 2 +FP64 observer, 3 +FP32 SIMD observer,
 * 4 +three E0 invocations. Identical replay schedule in every mode.
 * Known input teacher-forced; no actual prediction/worker compute. */
static int run(const uint8_t*bytes,const int8_t*issue,const int16_t*value,const int8_t*finish,const int8_t*expect,size_t n,const bank*b,int missing,unsigned mode,float*out,double*sum){
 mr_state s;mr_mailbox m;mr_job j;uint8_t ring[512];int16_t result[8]={0};hist_state hs={0};double check=0;
 if(!mr_init(&s,ring,sizeof ring,512,1)||!mr_mail_init(&m))return 0;
 for(size_t t=0;t<n;t++){
  if(!mr_advance(&s,1,t/8)||!mr_advance(&s,2,t/12))return 0;
  if(t&&t%137==0&&!mr_invalidate(&s,1))return 0;
  if(t&&t%191==0&&!mr_invalidate(&s,2))return 0;
  if(finish[t]){if(!mr_finish(&m,&j.key,result)||mr_collect(&s,&m)!=expect[t])return 0;}
  if(issue[t]>=0){unsigned d=(unsigned)issue[t];if(d>2)return 0;uint64_t ttl=d==0?40:d==1?6:5;
   if(!mr_issue(&s,&m,d,ttl,d?(const uint8_t*)&value[t]:NULL,d?sizeof(int16_t):0)||!mr_claim(&m,&j))return 0;
   memset(result,0,sizeof result);result[d]=value[t];}
  mr_frame f;if(!mr_prepare(&s,&f))return 0;
  float h[24]={0},x[15]={0},y[12]={0};
  if(mode)history(&hs,&f,h);
  if(mode>=2)observe(b,&f,h,missing,mode>=3,x);
  if(mode>=4)for(unsigned d=0;d<3;d++)fpavx(&b->e0,x+5*d,y+4*d);
  /* Consume every computed channel, including both history windows. */
  check+=f.local[t&7];if(mode)for(unsigned k=0;k<24;k++)check+=h[k];
  if(mode>=2)for(unsigned k=0;k<15;k++)check+=x[k];
  if(mode>=4)for(unsigned k=0;k<12;k++)check+=y[k];
  if(out){memcpy(out+51*t,h,sizeof h);memcpy(out+51*t+24,x,sizeof x);memcpy(out+51*t+39,y,sizeof y);}
  if(!mr_commit(&s,&f,bytes[t]))return 0;
  if(mode)hist_commit(&hs,&s.core.ingress,bytes[t]);
 }
 *sum=check;return 1;
}
static double ns(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))return -1;return 1e9*(double)t.tv_sec+(double)t.tv_nsec;}
int native_observer(const uint8_t*bytes,const int8_t*issue,const int16_t*value,const int8_t*finish,const int8_t*expect,size_t n,const double*w,const double*rho,const float*weights,int missing,unsigned mode,float*out){
 if(!n||n>1024||mode>4||!have_avx())return 0;
 bank b;pack(&b,w,rho,weights);double sum;return run(bytes,issue,value,finish,expect,n,&b,missing,mode,out,&sum);
}
int native_bench(const uint8_t*bytes,const int8_t*issue,const int16_t*value,const int8_t*finish,const int8_t*expect,size_t n,const double*w,const double*rho,const float*weights,int missing,unsigned mode,unsigned repeats,double*out){
 if(!n||n>1024||mode>4||!repeats||repeats>1024||!have_avx())return 0;
 bank b;pack(&b,w,rho,weights);double sum=0,c=0,start=ns();for(unsigned i=0;i<repeats;i++){if(!run(bytes,issue,value,finish,expect,n,&b,missing,mode,NULL,&c))return 0;sum+=c;}double end=ns();out[0]=(end-start)/(n*repeats);out[1]=sum;return 1;
}
size_t observer_state_bytes(void){return sizeof(hist_state);}
size_t observer_bank_bytes(void){return sizeof(bank);}
