#include "cortex.h"
#include <string.h>
static int valid(const tc_state*s){return s&&s->epoch&&s->ingress.ring&&s->ingress.cap&&s->ingress.f.tick<=TB_MAX_TICK;}
static int equal(const tc_request*a,const tc_request*b){return a->epoch==b->epoch&&a->id==b->id&&a->origin==b->origin;}
static void frame(const tc_state*s,tc_frame*f){
 memset(f,0,sizeof *f);f->epoch=s->epoch;f->tick=s->ingress.f.tick;
 memcpy(f->local,s->local,sizeof f->local);
 if(s->active&&f->tick-s->accepted.origin<TC_TTL){f->publication=s->accepted.id;f->fresh=1;f->age=(uint8_t)(f->tick-s->accepted.origin);memcpy(f->prospect,s->prospect,sizeof f->prospect);}
}
static int step(tc_state*s,uint8_t b){
 tb_frame f;if(!tb_tick(&s->ingress,b,&f))return 0;
 /* Exact bounded integer leaky recurrence; no learned coefficients.
  * C signed division truncates toward zero. Each channel has one bit input. */
 for(unsigned j=0;j<TC_WIDTH;++j){int32_t q=s->local[j];int32_t drive=((b>>j)&1u)?TC_LIMIT:-TC_LIMIT;s->local[j]=(int16_t)((7*q+drive)/8);}
 if(s->active&&f.tick-s->accepted.origin>=TC_TTL){s->active=0;memset(s->prospect,0,sizeof s->prospect);}
 return 1;
}
int tc_init(tc_state*s,uint8_t*r,size_t len,uint32_t cap,uint64_t epoch){
 if(!s||!r||!epoch||!cap||cap>TB_MAX_CAP||(cap&(cap-1u))||len<cap)return 0;
 memset(s,0,sizeof *s);s->epoch=epoch;return tb_init(&s->ingress,r,len,cap);
}
int tc_prepare(tc_state*s,tc_frame*f){if(!valid(s)||!f||s->prepared||s->ingress.f.tick==TB_MAX_TICK)return 0;frame(s,f);s->prepared=1;return 1;}
int tc_commit(tc_state*s,const tc_frame*f,uint8_t b){
 if(!valid(s)||!f||!s->prepared||s->ingress.f.tick==TB_MAX_TICK)return 0;
 tc_frame expected;frame(s,&expected);if(memcmp(f,&expected,sizeof expected))return 0;
 if(!step(s,b))return 0;
 s->prepared=0;return 1;
}
int tc_prefill(tc_state*s,const uint8_t*b,size_t n,tc_frame*out){
 if(!valid(s)||s->prepared||(!b&&n)||(!out&&n)||n>TB_MAX_BATCH||n>TB_MAX_TICK-s->ingress.f.tick)return 0;
 /* Known input only; outputs are post-assimilation frames. No publication
  * is allowed inside a batch; caller must split at publication boundaries. */
 for(size_t i=0;i<n;++i){if(!step(s,b[i]))return 0;frame(s,&out[i]);}return 1;
}
int tc_issue(tc_state*s,tc_request*r,uint8_t*snapshot,size_t len){
 if(!valid(s)||s->prepared||s->outstanding||!r||!snapshot||s->seq==TB_MAX_TICK||s->ingress.f.tick==TB_MAX_TICK||!s->ingress.f.size||len<s->ingress.f.size)return 0;
 uint64_t start=s->ingress.f.tick-s->ingress.f.size;
 for(uint32_t i=0;i<s->ingress.f.size;++i)snapshot[i]=s->ingress.ring[(start+i)&s->ingress.mask];
 s->pending=(tc_request){s->epoch,++s->seq,s->ingress.f.tick};*r=s->pending;s->outstanding=1;return 1;
}
int tc_complete(tc_state*s,const tc_request*r,const int16_t*p){
 if(!valid(s)||s->prepared||!r||!p||!s->outstanding||!equal(r,&s->pending))return 0;
 for(unsigned j=0;j<TC_WIDTH;++j)if(p[j]<-TC_LIMIT||p[j]>TC_LIMIT)return 0;
 s->outstanding=0;
 if(s->ingress.f.tick-r->origin>=TC_TTL)return 2;
 s->accepted=*r;memcpy(s->prospect,p,sizeof s->prospect);s->active=1;return 1;
}
int tc_retire(tc_state*s,const tc_request*r){if(!valid(s)||s->prepared||!r||!s->outstanding||!equal(r,&s->pending))return 0;s->outstanding=0;return 1;}
size_t tc_state_bytes(void){return sizeof(tc_state);}size_t tc_frame_bytes(void){return sizeof(tc_frame);}
