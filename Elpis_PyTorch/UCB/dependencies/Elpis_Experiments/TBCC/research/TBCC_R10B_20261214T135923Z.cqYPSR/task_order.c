#include "task_verified_order.c"
int task_order_valid(const uint8_t*p){if(!p)return 0;unsigned seen=0;for(unsigned i=32;i<36;i++){if(p[i]<65||p[i]>68)return 0;unsigned bit=1u<<(p[i]-65);if(seen&bit)return 0;seen|=bit;}return seen==15;}
int task_multi(void*p,const uint8_t*prompt,uint64_t origin,unsigned mode,unsigned observed,const uint8_t*labels,float*zout,float*lout,unsigned*mout,uint8_t*bout,uint8_t*relation,int*admission,uint64_t*verify_ns){
 if(!p||!prompt||!zout||!lout||!mout||!bout||!relation||!admission||!verify_ns||mode>6||observed>1||(observed&&!labels)||(!observed&&labels))return 0;
 if(observed)for(unsigned j=0;j<4;j++)if(labels[j]!=48&&labels[j]!=49)return 0;
 uint8_t snap[1027],copy[1027];mr_request key;size_t n;int16_t result[8]={0};
 if(!task_order_valid(prompt)||!parse_prompt(prompt,snap)||!tri_advance(p,2,origin))return 0;
 for(unsigned i=0;i<36;i++)if(!observed_byte(p,prompt[i]))return 0;
 void*port=tri_port(p,2);if(!port||!tri_issue(p,2,snap,1027)||!concurrent_worker_claim(port,&key,copy,1027,&n)||n!=1027||memcmp(copy,snap,n)||!cognitive_query(copy,n,relation))return 0;
 unsigned code=(mode==2||mode==5)?(*relation^8):mode==6?(*relation^1):*relation;
 *verify_ns=0;int accepted=mode!=1;if(mode>=4){uint64_t t=verify_clock_ns();accepted=verify_relation(prompt,code);*verify_ns=verify_clock_ns()-t;}
 result[2]=(int16_t)((code*8192+7)/15-4096);
 if(COORD_MODE==2)for(unsigned j=0;j<4;j++)result[0]|=(int16_t)((prompt[32+j]-65u)<<(2*j));
 for(unsigned k=0;k<4;k++)result[3+k]=(code&(8u>>k))?4096:-4096;
 if(!concurrent_worker_finish(port,&key,accepted?result:NULL))return 0;
 if(mode==3&&!tri_advance(p,2,origin+5))return 0;
 *admission=tri_collect(p,2);if(*admission!=(!accepted?3:mode==3?2:1)||!tri_drained(p))return 0;
 if(*admission==1){tri*state=tri_get(p);const mr_publication*pub=&dual_base(&state->d)->pub[2];if(memcmp(pub->value,result,sizeof result))return 0;}
 for(unsigned j=0;j<4;j++){
 float*z=zout+79*j,*l=lout+8*j;unsigned*mask=mout+j;uint8_t*out=bout+j;
 double before[64],after[64],dummy[8];uint64_t cb[8],ca[8],nb,na,t=tri_tick(p);unsigned calls;
 if(!context_state(p,before,cb)||!tri_scores(p,dummy,&nb)||!tri_prepare(p,t,observed,l,z,mask,&calls))return 0;
 if((accepted&&mode!=3)?(z[77]!=1||z[75]!=(float)result[2]/4096):(z[77]!=0||z[75]!=0))return 0;
 if(observed){*out=(uint8_t)labels[j];unsigned a=avail8(z);unsigned want=(cb[a]<32||cb[a]%8==0)?(1u<<((a&1)+((a>>1)&1)+((a>>2)&1))):1;if(calls!=want)return 0;}else{double u[8]={.5,.5,.5,.5,.5,.5,.5,.5};if(calls!=1||!tri_sample(p,t,u,out))return 0;}
 if(!tri_commit(p,t,*out,RT_INACTIVE,0,RT_INACTIVE,0)||!context_state(p,after,ca)||!tri_scores(p,dummy,&na)||na!=nb+observed||(!observed&&(memcmp(before,after,sizeof before)||memcmp(cb,ca,sizeof cb))))return 0;
 }
 if(!tri_invalidate(p,2))return 0;
 for(unsigned i=0;i<7;i++)if(!observed_byte(p,10))return 0;
 return tri_drained(p);
}
