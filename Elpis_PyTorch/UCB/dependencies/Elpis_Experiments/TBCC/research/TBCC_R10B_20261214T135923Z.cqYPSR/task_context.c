#include "tri_context.c"
#include "dual_stream.c"
/* Bounded binary graph-question packet: source,destination,hops,9 edge
 * triples, '?' ':' . Answer is ASCII 0/1 for state0->state0 reachability.
 * No answer target is passed to the generated-byte branch. */
static int parse_prompt(const uint8_t*p,uint8_t*snap){
 if(!p||!snap||p[30]!=63||p[31]!=58||p[0]>=32||p[1]>=32||p[2]<1||p[2]>8)return 0;
 memset(snap,0,1027);memcpy(snap,p,3);uint8_t seen[1024]={0};
 for(unsigned i=3;i<30;i+=3){if(p[i]>=32||p[i+1]>=32||p[i+2]>15)return 0;unsigned j=32*p[i]+p[i+1];if(seen[j])return 0;seen[j]=1;snap[3+j]=p[i+2];}
 return 1;
}
int task_query(const uint8_t*p,uint8_t*snap,uint8_t*out){return parse_prompt(p,snap)&&cognitive_query(snap,1027,out);}
static int observed_byte(void*p,uint8_t b){uint64_t t=tri_tick(p);float l[8],z[79];unsigned m,c;return tri_prepare(p,t,1,l,z,&m,&c)&&tri_commit(p,t,b,RT_INACTIVE,0,RT_INACTIVE,0);}
/* mode 0 correct, 1 withheld, 2 intentionally corrupted, 3 expired.
 * This is a task-level serialized query through the real worker port;
 * independent concurrency was previously qualified, not retested here. */
int task_episode(void*p,const uint8_t*prompt,uint64_t origin,unsigned mode,unsigned observed,unsigned label,float*z,float*l,unsigned*mask,uint8_t*out,uint8_t*relation,int*admission){
 if(!p||!prompt||!z||!l||!mask||!out||!relation||!admission||mode>3||observed>1||(observed&&label!=48&&label!=49)||(!observed&&label!=0))return 0;
 uint8_t snap[1027],copy[1027];mr_request key;size_t n;int16_t result[8]={0};
 if(!parse_prompt(prompt,snap)||!tri_advance(p,2,origin))return 0;
 for(unsigned i=0;i<32;i++)if(!observed_byte(p,prompt[i]))return 0;
 void*port=tri_port(p,2);if(!port||!tri_issue(p,2,snap,1027)||!concurrent_worker_claim(port,&key,copy,1027,&n)||n!=1027||memcmp(copy,snap,n)||!cognitive_query(copy,n,relation))return 0;
 unsigned code=mode==2?(*relation^8):*relation;result[2]=(int16_t)((code*8192+7)/15-4096);
 if(!concurrent_worker_finish(port,&key,mode==1?NULL:result))return 0;
 if(mode==3&&!tri_advance(p,2,origin+5))return 0;
 *admission=tri_collect(p,2);if(*admission!=(mode==1?3:mode==3?2:1)||!tri_drained(p))return 0;
 double before[64],after[64],dummy[8];uint64_t cb[8],ca[8],nb,na,t=tri_tick(p);unsigned calls;
 if(!context_state(p,before,cb)||!tri_scores(p,dummy,&nb)||!tri_prepare(p,t,observed,l,z,mask,&calls))return 0;
 if((mode==0||mode==2)?(z[77]!=1||z[75]!=(float)result[2]/4096):(z[77]!=0||z[75]!=0))return 0;
 if(observed){*out=(uint8_t)label;unsigned a=avail8(z);unsigned want=(cb[a]<32||cb[a]%8==0)?(1u<<((a&1)+((a>>1)&1)+((a>>2)&1))):1;if(calls!=want)return 0;}else{double u[8]={.5,.5,.5,.5,.5,.5,.5,.5};if(calls!=1||!tri_sample(p,t,u,out))return 0;}
 if(!tri_commit(p,t,*out,RT_INACTIVE,0,RT_INACTIVE,0)||!context_state(p,after,ca)||!tri_scores(p,dummy,&na)||na!=nb+observed||(!observed&&(memcmp(before,after,sizeof before)||memcmp(cb,ca,sizeof cb))))return 0;
 if(!tri_invalidate(p,2))return 0;
 for(unsigned i=0;i<7;i++)if(!observed_byte(p,10))return 0;
 return tri_drained(p);
}
