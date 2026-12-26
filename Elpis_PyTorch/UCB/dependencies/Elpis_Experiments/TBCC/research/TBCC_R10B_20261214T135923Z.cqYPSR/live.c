#include "observer.c"
#include "typed.h"
/* Owner-only bounded bridge. No heap, I/O, weights update or worker.
 * Caller supplies current observation at an issue boundary, never future data.
 * A failed internal protocol operation poisons the session (fail closed). */
typedef struct {rt_state s; uint8_t ring[512]; hist_state h; mr_mailbox box; mr_job job; int16_t result[8]; bank b; rt_frame f; uint64_t due; unsigned active,delay,missing,ready,failed;} live_state;
size_t live_bytes(void){return sizeof(live_state);}
size_t live_align(void){return _Alignof(live_state);}
int live_init(void *p,uint64_t epoch,unsigned mask,unsigned delay,unsigned missing){
 if(!p||((uintptr_t)p%_Alignof(live_state))||!epoch||mask>3||!delay||delay>=16||missing>1||!have_avx())return 0;
 live_state *s=p;memset(s,0,sizeof *s);double w[62]={0},rho[2]={1,1};float weights[120]={0};w[25]=1;w[57]=1;pack(&s->b,w,rho,weights);s->delay=delay;s->missing=missing;return rt_init(&s->s,s->ring,epoch,mask)&&mr_mail_init(&s->box);
}
int live_prepare(void*p,uint64_t tick,int16_t observation,float*out,uint8_t*rel,uint8_t*valid){
 live_state*s=p;if(!s||!out||!rel||!valid||s->failed||s->ready||tick!=s->s.dy.end||tick>=TB_MAX_TICK||observation < -4096||observation>4096)return 0;
 mr_state*m=&s->s.dy.base;
 if(!mr_advance(m,1,tick/8)||!mr_advance(m,2,tick/12))goto fail;
 if(s->active&&tick==s->due){if(!mr_finish(&s->box,&s->job.key,s->result)||mr_collect(m,&s->box)!=1)goto fail;s->active=0;}
 if(!s->missing&&tick%16==0){unsigned d=1+(unsigned)(tick/16)%2;if(s->active||!mr_issue(m,&s->box,d,d==1?6:5,(const uint8_t*)&observation,sizeof observation)||!mr_claim(&s->box,&s->job))goto fail;memset(s->result,0,sizeof s->result);s->result[d]=observation;s->due=tick+s->delay;s->active=1;}
 if(!rt_prepare(&s->s,&s->f))goto fail;
 history(&s->h,&s->f.base,out);observe(&s->b,&s->f.base,out,0,1,out+24);
 for(unsigned j=0;j<2;j++)for(unsigned k=0;k<4;k++){rel[4*j+k]=s->f.rel[j][k];valid[4*j+k]=(s->f.valid[j]>>k)&1;}
 s->ready=1;return 1;
 fail:s->failed=1;return 0;
}
int live_commit(void*p,uint64_t tick,unsigned byte,unsigned k0,unsigned v0,unsigned k1,unsigned v1){
 live_state*s=p;if(!s||s->failed||!s->ready||tick!=s->s.dy.end||byte>255||k0>3||k1>3||v0>15||v1>15)return 0;
 rt_event e[2]={{(uint8_t)k0,(uint8_t)v0},{(uint8_t)k1,(uint8_t)v1}};
 if(!rt_commit(&s->s,&s->f,(uint8_t)byte,e))return 0;
 hist_commit(&s->h,&s->s.dy.base.core.ingress,(uint8_t)byte);s->ready=0;return 1;
}
