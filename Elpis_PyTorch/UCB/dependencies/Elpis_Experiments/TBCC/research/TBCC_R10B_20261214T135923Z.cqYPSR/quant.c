#include "quant.h"
#include <assert.h>
#include <math.h>
#include <string.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define X86 1
#else
#define X86 0
#endif
size_t qsize(unsigned k){assert(k<=QA4);return k==Q8?136:k==Q4?76:80;}
static unsigned width(unsigned k){return k==Q8?30:15;}
static float scale(const qbank*q,unsigned k,unsigned o){float s;memcpy(&s,q->bytes+4*width(k)+4*o,4);return s;}
static unsigned zero(const qbank*q,unsigned k,unsigned o){return k==Q8?127:k==Q4?7:q->bytes[76+o];}
static unsigned code(const qbank*q,unsigned k,unsigned o,unsigned i){const uint8_t*b=q->bytes+o*width(k);return k==Q8?b[i]:(b[i/2]>>((i&1)?0:4))&15u;}
void qencode(const e0_micro*m,unsigned k,qbank*q){assert(k<=QA4);memset(q,0,sizeof *q);for(unsigned o=0;o<4;o++){float lo=0,hi=0;for(unsigned d=0;d<5;d++)for(unsigned n=0;n<6;n++){float v=m->w[o][d][n];assert(isfinite(v)&&fabsf(v)<=1.f);if(v<lo)lo=v;if(v>hi)hi=v;}unsigned z=k==Q8?127:7;float s;if(k==QA4){s=hi>lo?(float)(((double)hi-lo)/15.):1.f;z=(unsigned)fminf(15,fmaxf(0,nearbyint(-(double)lo/s)));q->bytes[76+o]=(uint8_t)z;}else{s=fmaxf(-lo,hi)/z;if(!s)s=1.f;}memcpy(q->bytes+4*width(k)+4*o,&s,4);for(unsigned i=0;i<30;i++){float v=m->w[o][i/6][i%6];int c=(int)nearbyint((double)v/s)+(int)z;int max=k==Q8?254:k==Q4?14:15;if(c<0)c=0;if(c>max)c=max;unsigned at=o*width(k)+(k==Q8?i:i/2);q->bytes[at]|=(uint8_t)(k==Q8?c:c<<((i&1)?0:4));}}}
void qdecode(const qbank*q,unsigned k,e0_micro*m){for(unsigned o=0;o<4;o++){float s=scale(q,k,o);int z=(int)zero(q,k,o);for(unsigned i=0;i<30;i++)m->w[o][i/6][i%6]=((int)code(q,k,o,i)-z)*s;}}
static float phi(float z){return .5f*(z+z*z+z*z*z);}
void qscalar(const qbank*q,unsigned k,const float*x,float*y){for(unsigned o=0;o<4;o++){float s=scale(q,k,o),sum=0;int z=(int)zero(q,k,o);for(unsigned n=0;n<6;n++){float a=0;for(unsigned d=0;d<5;d++)a+=((int)code(q,k,o,d*6+n)-z)*x[d];sum+=phi(a*s);}y[o]=sum;}}
int have_avx(void){
#if X86
 return __builtin_cpu_supports("avx2")!=0;
#else
 return 0;
#endif
}
#if X86
__attribute__((target("avx2"))) static float fold(__m256 z){__m256 z2=_mm256_mul_ps(z,z);__m256 v=_mm256_mul_ps(_mm256_set1_ps(.5f),_mm256_add_ps(_mm256_add_ps(z,z2),_mm256_mul_ps(z2,z)));float a[8];_mm256_storeu_ps(a,v);float s=0;for(unsigned n=0;n<6;n++)s+=a[n];return s;}
__attribute__((target("avx2"))) static void fp_impl(const e0_padded*p,const float*x,float*y){for(unsigned o=0;o<4;o++){__m256 z=_mm256_setzero_ps();for(unsigned d=0;d<5;d++)z=_mm256_add_ps(z,_mm256_mul_ps(_mm256_loadu_ps(p->w[o][d]),_mm256_set1_ps(x[d])));y[o]=fold(z);}}
__attribute__((target("avx2"))) static void q_impl(const qbank*q,unsigned k,const float*x,float*y){for(unsigned o=0;o<4;o++){__m256 v=_mm256_setzero_ps();int z=(int)zero(q,k,o);for(unsigned d=0;d<5;d++){int8_t a[8]={0};for(unsigned n=0;n<6;n++)a[n]=(int8_t)((int)code(q,k,o,d*6+n)-z);__m128i b=_mm_loadl_epi64((const __m128i*)(const void*)a);__m256 f=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));v=_mm256_add_ps(v,_mm256_mul_ps(f,_mm256_set1_ps(x[d])));}y[o]=fold(_mm256_mul_ps(v,_mm256_set1_ps(scale(q,k,o))));}}
#endif
/* Caller must check have_avx() before selecting AVX2 mode on x86. */
void fpavx(const e0_padded*p,const float*x,float*y){
#if X86
 fp_impl(p,x,y);
#else
 e0_lane(p,x,y);
#endif
}
void qavx(const qbank*q,unsigned k,const float*x,float*y){
#if X86
 q_impl(q,k,x,y);
#else
 qscalar(q,k,x,y);
#endif
}
