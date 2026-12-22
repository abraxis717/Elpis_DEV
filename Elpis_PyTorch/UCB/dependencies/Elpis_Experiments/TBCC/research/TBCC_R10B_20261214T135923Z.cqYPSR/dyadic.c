#include "dyadic.h"
#include <string.h>
/* Canonical packed lookup table, expanded once at build time; generator
 * verifies against direct Boolean composition for all 256 entries. */
static const uint8_t lut[256]={
#include "expanded.inc"
};
static inline uint8_t pair(uint8_t a,uint8_t b){
 return (uint8_t)((lut[(a&240)|(b>>4)]<<4)|lut[((a&15)<<4)|(b&15)]);
}
static inline void store(dy_state*s,unsigned k,uint8_t p){s->out[0][k]=p>>4;s->out[1][k]=p&15;}
static int aligned(const dy_state*s){return s&&s->end==s->base.core.ingress.f.tick&&s->end<TB_MAX_TICK;}
int dy_init(dy_state*s,uint8_t*ring,uint64_t epoch){
 if(!s||!ring||!epoch)return 0;
 memset(s,0,sizeof *s);if(!mr_init(&s->base,ring,512,512,epoch))return 0;
 memset(s->delay,0x99,sizeof s->delay);memset(s->out,9,sizeof s->out);return 1;
}
int dy_prepare(dy_state*s,rel_frame*f){
 if(!f||!aligned(s)||!mr_prepare(&s->base,&f->base))return 0;
 memcpy(f->rel,s->out,sizeof f->rel);return 1;
}
int dy_commit(dy_state*s,const rel_frame*f,uint8_t byte,unsigned a,unsigned b){
 if(!f||!aligned(s)||a>15||b>15||memcmp(f->rel,s->out,sizeof s->out))return 0;
 if(!mr_commit(&s->base,&f->base,byte))return 0;
 unsigned t=(unsigned)s->end;uint8_t p=(uint8_t)((a<<4)|b);store(s,0,p);
 /* Stage k uses a ring of 2^(k-1) lower-stage aggregates. Initial
  * identity padding implements truncated suffix semantics at startup. */
#define STEP(H) do{unsigned i=(H)-1+(t&((H)-1));uint8_t old=s->delay[i];s->delay[i]=p;p=pair(old,p);}while(0)
 STEP(1);STEP(2);STEP(4);store(s,1,p);
 STEP(8);STEP(16);store(s,2,p);
 STEP(32);STEP(64);store(s,3,p);
#undef STEP
 ++s->end;return 1;
}
