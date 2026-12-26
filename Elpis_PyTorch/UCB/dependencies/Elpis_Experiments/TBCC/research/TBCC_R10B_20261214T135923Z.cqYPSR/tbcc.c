#include "tbcc.h"
#include <string.h>
static const uint8_t classes[256]={
#include "classes.inc"
};
static inline void step(tb_state *s,uint8_t b){
 tb_frame *f=&s->f; uint32_t pos=(uint32_t)f->tick & s->mask;
 unsigned add=classes[b], sub=0;
 if(f->size==s->cap){uint8_t old=s->ring[pos]; --s->hist[old];sub=classes[old];}
 else ++f->size;
 s->ring[pos]=b;++s->hist[b];
 f->letters=(uint16_t)(f->letters+(add&1u)-(sub&1u));
 f->digits=(uint16_t)(f->digits+((add>>1)&1u)-((sub>>1)&1u));
 f->whitespace=(uint16_t)(f->whitespace+((add>>2)&1u)-((sub>>2)&1u));
 f->high=(uint16_t)(f->high+((add>>3)&1u)-((sub>>3)&1u));
 f->control=(uint16_t)(f->control+((add>>4)&1u)-((sub>>4)&1u));
 f->suffix=(f->suffix<<8)|b; f->last=b; ++f->tick;
}
int tb_init(tb_state *s,uint8_t *ring,size_t len,uint32_t cap){
 if(!s||!ring||!cap||cap>TB_MAX_CAP||(cap&(cap-1u))||len<cap)return 0;
 memset(s,0,sizeof *s);s->ring=ring;s->cap=cap;s->mask=cap-1u;return 1;
}
static int admitted(const tb_state*s,size_t n){return s&&s->ring&&s->cap&&n<=TB_MAX_BATCH&&s->f.tick<=TB_MAX_TICK&&n<=TB_MAX_TICK-s->f.tick;}
int tb_tick(tb_state *s,uint8_t b,tb_frame *out){if(!out||!admitted(s,1))return 0;step(s,b);*out=s->f;return 1;}
int tb_batch_frames(tb_state*s,const uint8_t*b,size_t n,tb_frame*out){
 if(!out||(!b&&n)||!admitted(s,n))return 0;
 for(size_t i=0;i<n;++i){step(s,b[i]);out[i]=s->f;}return 1;
}
int tb_batch_final(tb_state*s,const uint8_t*b,size_t n,tb_frame*out){
 if(!out||(!b&&n)||!admitted(s,n))return 0;
 for(size_t i=0;i<n;++i)step(s,b[i]);
 *out=s->f;return 1;
}
size_t tb_state_bytes(void){return sizeof(tb_state);}size_t tb_frame_bytes(void){return sizeof(tb_frame);}
