#include "selective.h"
#include "typed.h"
#include <math.h>
#include <string.h>
static uint64_t mix(uint64_t x){x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;x*=UINT64_C(0x94d049bb133111eb);return x^(x>>31);}
/* Caller controls clock and feedback provenance at each bounded chunk. No
 * inference, allocation, callbacks or waiting in this function. Counts:
 * selected masks[4], present, candidate calls, generated, observed. */
int stream_run(void*p,size_t n,unsigned mask,unsigned observed,const uint8_t*input,unsigned present,int value,unsigned age,uint64_t*out){
 if(!p||!out||!n||n>128||mask>3||observed>1||(observed&&!input)||present>1||(present&&(age>=6||value< -4096||value>4096)))return 0;
 memset(out,0,8*sizeof *out);double before[4],after[4];uint64_t nb,na;if(!select_scores(p,before,&nb))return 0;
 for(size_t i=0;i<n;i++){
  uint64_t t=select_tick(p);float l[8],z[79];unsigned choice,calls;uint8_t b;double u[8];
  if(!select_prepare(p,t,observed,l,z,&choice,&calls))return 0;
  if(z[72]!=(float)present||(present&&(z[70]!=(float)value/4096||fabsf(z[71]-(float)age/6)>1e-7f)))return 0;
  unsigned a=0;for(unsigned j=56;j<64;j++)if(z[j]>0)a|=1;if(z[72]>0||z[77]>0)a|=2;
  if(choice>3||(choice&a)!=choice||(!observed&&calls!=1))return 0;
  if(observed)b=input[i];else{for(unsigned j=0;j<8;j++)u[j]=(double)(mix(t*8+j+UINT64_C(0x12345678))>>11)*0x1p-53;if(!select_sample(p,t,u,&b))return 0;}
  unsigned k0=mask&1?RT_EXACT:RT_INACTIVE,k1=mask&2?RT_EXACT:RT_INACTIVE;
  if(!select_commit(p,t,b,k0,k0?(unsigned)(t%16):0,k1,k1?(unsigned)((t/3)%16):0))return 0;
  ++out[choice];out[4]+=present;out[5]+=calls;++out[observed?7:6];
 }
 if(!select_scores(p,after,&na)||na!=nb+(observed?n:0)||(!observed&&memcmp(before,after,sizeof before)))return 0;
 return 1;
}
