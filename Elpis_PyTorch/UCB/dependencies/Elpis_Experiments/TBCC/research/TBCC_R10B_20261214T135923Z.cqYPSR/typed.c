#include "typed.h"
#include <string.h>
static const uint8_t rt_lut[256]={
#include "expanded.inc"
};
static const unsigned lengths[4]={1,8,32,128};
static void view(const rt_state*s,uint8_t out[2][4],uint8_t valid[2]){
 for(unsigned d=0;d<2;d++) {valid[d]=0;for(unsigned k=0;k<4;k++){
  unsigned ok=(s->mask&(1u<<d))&&(!s->gap[d]||s->dy.end-s->gap[d]>=lengths[k]);
  out[d][k]=ok?s->dy.out[d][k]:0;valid[d]|=(uint8_t)(ok<<k);
 }}
}
static int aligned_rt(const rt_state*s){return s&&s->mask<=3&&s->dy.end==s->dy.base.core.ingress.f.tick&&s->dy.end<TB_MAX_TICK&&s->gap[0]<=s->dy.end&&s->gap[1]<=s->dy.end;}
int rt_init(rt_state*s,uint8_t*ring,uint64_t epoch,unsigned mask){if(!s||!ring||!epoch||mask>3)return 0;memset(s,0,sizeof *s);if(!dy_init(&s->dy,ring,epoch))return 0;s->mask=(uint8_t)mask;return 1;}
int rt_prepare(rt_state*s,rt_frame*f){if(!f||!aligned_rt(s)||!mr_prepare(&s->dy.base,&f->base))return 0;view(s,f->rel,f->valid);f->mask=s->mask;return 1;}
static int event_ok(rt_event e,unsigned active){if(!active)return e.kind==RT_INACTIVE&&e.value==0;return (e.kind==RT_EXACT&&e.value<16)||((e.kind==RT_NEUTRAL||e.kind==RT_UNKNOWN)&&e.value==0);}
/* Single track uses the same canonical composition table. Separate lane
 * encoding avoids computing the disabled nibble. Mask zero skips all stages. */
static void single(dy_state*s,unsigned lane,uint8_t p){unsigned t=(unsigned)s->end;s->out[lane][0]=p;
#define STEP(H) do{unsigned i=(H)-1+(t&((H)-1));uint8_t old=s->delay[i];s->delay[i]=p;p=rt_lut[((old&15)<<4)|p];}while(0)
 STEP(1);STEP(2);STEP(4);s->out[lane][1]=p;STEP(8);STEP(16);s->out[lane][2]=p;STEP(32);STEP(64);s->out[lane][3]=p;
#undef STEP
}
int rt_commit(rt_state*s,const rt_frame*f,uint8_t b,const rt_event e[2]){
 if(!f||!e||!aligned_rt(s)||f->mask!=s->mask||!event_ok(e[0],s->mask&1)||!event_ok(e[1],s->mask&2))return 0;
 uint8_t out[2][4],valid[2];view(s,out,valid);if(memcmp(out,f->rel,sizeof out)||memcmp(valid,f->valid,sizeof valid))return 0;
 uint8_t a=e[0].kind==RT_EXACT?e[0].value:9,c=e[1].kind==RT_EXACT?e[1].value:9;
 if(s->mask==3){rel_frame q={.base=f->base};memcpy(q.rel,s->dy.out,sizeof q.rel);if(!dy_commit(&s->dy,&q,b,a,c))return 0;}
 else {if(!mr_commit(&s->dy.base,&f->base,b))return 0;if(s->mask)single(&s->dy,s->mask==2,s->mask==2?c:a);++s->dy.end;}
 for(unsigned d=0;d<2;d++)if(e[d].kind==RT_UNKNOWN)s->gap[d]=s->dy.end;
 return 1;
}
