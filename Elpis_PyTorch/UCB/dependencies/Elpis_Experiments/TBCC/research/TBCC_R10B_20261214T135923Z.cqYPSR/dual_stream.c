#include "dual.h"
#include "typed.h"
#include "chx.h"
#include <math.h>
#include <string.h>
#define N 32u
/* Exact-length addressed reachability over a 32-node graph of 2x2 Boolean
 * edge relations. Each layer ORs alternative paths. No implicit self edge.
 * Snapshot [source,destination,hops,1024 row-major relation nibbles]. */
int cognitive_query(const uint8_t *b,size_t n,uint8_t *out){
 if(!b||!out||n!=3+N*N||b[0]>=N||b[1]>=N||b[2]>8)return 0;
 for(unsigned i=3;i<n;i++)if(b[i]>15)return 0;
 uint8_t a[N]={0},q[N];a[b[0]]=9;
 for(unsigned h=0;h<b[2];h++){
  memset(q,0,sizeof q);
  for(unsigned i=0;i<N;i++)if(a[i])for(unsigned j=0;j<N;j++)q[j]|=chx_direct(a[i],b[3+i*N+j]);
  memcpy(a,q,sizeof a);
 }
 *out=a[b[1]];return 1;
}
static uint64_t mix(uint64_t x){x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;x*=UINT64_C(0x94d049bb133111eb);return x^(x>>31);}
/* out: masks[4], env present,cog present,both present,calls,generated,observed.
 * expected[2][3]: presence, encoded value, age; independently checked. */
int dual_stream(void*p,size_t n,unsigned mask,unsigned observed,const uint8_t*input,const int*expected,uint64_t*out){
 if(!p||!out||!expected||!n||n>128||mask>3||observed>1||(observed&&!input))return 0;
 for(unsigned k=0;k<2;k++){const int*e=expected+3*k;if(e[0]<0||e[0]>1||(e[0]&&(e[1]<-4096||e[1]>4096||e[2]<0||e[2]>=(int)(6-k))))return 0;}
 memset(out,0,10*sizeof *out);double before[4],after[4];uint64_t nb,na;if(!dual_scores(p,before,&nb))return 0;
 for(size_t i=0;i<n;i++){
  uint64_t t=dual_tick(p);float l[8],z[79];unsigned choice,calls;uint8_t b;double u[8];
  if(!dual_prepare(p,t,observed,l,z,&choice,&calls))return 0;
  for(unsigned k=0;k<2;k++){const int*e=expected+3*k;unsigned j=69+5*k;if(z[j+3]!=(float)e[0]||z[j+1]!=(e[0]?(float)e[1]/4096:0.f)||fabsf(z[j+2]-(e[0]?(float)e[2]/(float)(6-k):0.f))>1e-7f)return 0;}
  unsigned a=0;for(unsigned j=56;j<64;j++)if(z[j]>0)a|=1;if(z[72]>0||z[77]>0)a|=2;
  if(choice>3||(choice&a)!=choice||(!observed&&calls!=1))return 0;
  if(observed)b=input[i];else{for(unsigned j=0;j<8;j++)u[j]=(double)(mix(t*8+j+UINT64_C(0x12345678))>>11)*0x1p-53;if(!dual_sample(p,t,u,&b))return 0;}
  unsigned k0=mask&1?RT_EXACT:RT_INACTIVE,k1=mask&2?RT_EXACT:RT_INACTIVE;
  if(!dual_commit(p,t,b,k0,k0?(unsigned)(t%16):0,k1,k1?(unsigned)((t/3)%16):0))return 0;
  ++out[choice];out[4]+=expected[0];out[5]+=expected[3];out[6]+=expected[0]&&expected[3];out[7]+=calls;++out[observed?9:8];
 }
 if(!dual_scores(p,after,&na)||na!=nb+(observed?n:0)||(!observed&&memcmp(before,after,sizeof before)))return 0;
 return 1;
}
