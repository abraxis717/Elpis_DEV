#include "tri_context.c"
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
static float w[20192];
static void publish(tri*p,unsigned d){uint8_t b=7,buf[8];mr_request key;size_t n;int16_t result[8]={0};result[d]=2048;void*port=tri_port(p,d);assert(port&&tri_issue(p,d,&b,1)&&concurrent_worker_claim(port,&key,buf,sizeof buf,&n)&&n==1&&buf[0]==b&&concurrent_worker_finish(port,&key,result)&&tri_collect(p,d)==1);}
int main(void){for(size_t i=0;i<20192;i++)w[i]=((int)((i*7919)%2001)-1000)*.0001f;unsigned pos=0,isolated=0,rejected=0;uint64_t checks=0;
 for(unsigned a=0;a<8;a++){tri*p=calloc(1,tri_bytes());assert(p&&tri_init(p,tri_bytes(),w,20192,a+1,(a&1)?3:0));if(a&2)publish(p,1);if(a&4)publish(p,2);double ref[8][8]={{0}};uint64_t rc[8]={0};
 for(unsigned i=0;i<82;i++){unsigned obs=i!=0&&i!=81;float l[8],z[79];unsigned m,calls;uint64_t t=tri_tick(p);unsigned k=a&1?RT_EXACT:RT_INACTIVE;assert(tri_prepare(p,t,obs,l,z,&m,&calls));unsigned available=0;for(unsigned j=56;j<64;j++)if(z[j]>0)available|=1;if(z[72]>0)available|=2;if(z[77]>0)available|=4;assert(available==a);
 unsigned want=0;double best=ref[a][0];if(rc[a]<32)want=obs?a:0;else for(unsigned j=1;j<8;j++)if((j&a)==j){double score=ref[a][j]+.005*((j&1)+((j>>1)&1)+((j>>2)&1));if(score<best){best=score;want=j;}}unsigned audit=obs&&(rc[a]<32||rc[a]%8==0);assert(m==want&&calls==(audit?(1u<<((a&1)+((a>>1)&1)+((a>>2)&1))):1));unsigned byte=(i*61+13)%256;
 double old[8][8];uint64_t oldc[8];assert(context_state(p,&old[0][0],oldc));assert(!tri_commit(p,t+1,byte,k,a&1?9:0,k,a&1?6:0));assert(!memcmp(old,p->scores,sizeof old)&&!memcmp(oldc,p->counts,sizeof oldc));rejected++;
 if(audit)for(unsigned j=0;j<8;j++)if((j&a)==j){double sum=0;for(unsigned b=0;b<8;b++){double v=p->staged[j][b];sum+=log1p(exp((byte&(1u<<b))?-v:v));}ref[a][j]=.96875*ref[a][j]+.03125*sum/log(2.0);}
 if(obs)rc[a]++;
 assert(tri_commit(p,t,byte,k,a&1?9:0,k,a&1?6:0));for(unsigned j=0;j<8;j++){assert(p->counts[j]==rc[j]);for(unsigned k2=0;k2<8;k2++){assert(fabs(p->scores[j][k2]-ref[j][k2])<1e-12);checks++;}}if(!obs){assert(!memcmp(old,p->scores,sizeof old)&&!memcmp(oldc,p->counts,sizeof oldc));isolated++;}pos++;}
 assert(tri_drained(p));free(p);}
 /* Calibrate with cognitive result; then lose it for 512 observations.
    Re-admission must retain the entire previous availability bank exactly. */
 tri*p=calloc(1,tri_bytes());assert(p&&tri_init(p,tri_bytes(),w,20192,99,0));publish(p,2);float l[8],z[79];unsigned m,c;for(unsigned i=0;i<64;i++){assert(tri_prepare(p,i,1,l,z,&m,&c)&&avail8(z)==4&&tri_commit(p,i,48,RT_INACTIVE,0,RT_INACTIVE,0));}double saved[8];memcpy(saved,p->scores[4],sizeof saved);assert(tri_invalidate(p,2));for(unsigned i=64;i<576;i++){assert(tri_prepare(p,i,1,l,z,&m,&c)&&avail8(z)==0&&c==1&&tri_commit(p,i,10,RT_INACTIVE,0,RT_INACTIVE,0));}assert(p->counts[4]==64&&!memcmp(saved,p->scores[4],sizeof saved));publish(p,2);assert(tri_prepare(p,576,0,l,z,&m,&c)&&m==choose8(saved,4,64)&&tri_commit(p,576,48,RT_INACTIVE,0,RT_INACTIVE,0));assert(!memcmp(saved,p->scores[4],sizeof saved)&&p->counts[4]==64);free(p);
 printf("{\"positions\":%u,\"availability_patterns\":8,\"generated_isolation\":%u,\"rejected\":%u,\"score_checks\":%llu,\"absent_observations\":512,\"retention_exact\":true,\"session_bytes\":%zu}\n",pos,isolated,rejected,(unsigned long long)checks,tri_bytes());}
