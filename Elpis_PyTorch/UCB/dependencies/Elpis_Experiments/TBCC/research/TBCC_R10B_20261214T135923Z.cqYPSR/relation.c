#include "relation.h"
#include <string.h>
int rel_init(rel_state*s,uint8_t*ring,uint64_t epoch,unsigned tracks,unsigned packed,unsigned lut){
 if(!s||!ring||!epoch||tracks<1||tracks>2||packed>1||lut>1)return 0;
 memset(s,0,sizeof *s);if(!mr_init(&s->base,ring,REL_CAP,REL_CAP,epoch))return 0;
 s->tracks=tracks;for(unsigned i=0;i<tracks;i++)if(chx_init(&s->track[i],s->trees[i],chx_bytes(REL_CAP,packed),REL_CAP,packed,lut))return 0;return 1;
}
static int aligned(const rel_state*s){
 if(!s||s->tracks<1||s->tracks>2||s->base.core.ingress.f.tick>=TB_MAX_TICK)return 0;
 for(unsigned i=0;i<s->tracks;i++)if(s->track[i].end!=s->base.core.ingress.f.tick)return 0;
 return 1;
}
int rel_prepare(rel_state*s,rel_frame*f){
 static const unsigned lens[4]={1,8,32,128};
 if(!f||!aligned(s)||s->base.core.prepared)return 0;
 memset(f,0,sizeof *f);
 for(unsigned i=0;i<s->tracks;i++)for(unsigned j=0;j<4;j++){
  uint64_t e=s->track[i].end,n=e<lens[j]?e:lens[j];
  if(chx_query(&s->track[i],e-n,e,&f->rel[i][j]))return 0;
 }
 if(!mr_prepare(&s->base,&f->base))return 0;
 memcpy(s->expected,f->rel,sizeof s->expected);return 1;
}
int rel_commit(rel_state*s,const rel_frame*f,uint8_t byte,unsigned a,unsigned b){
 if(!f||!aligned(s)||a>15||b>15||memcmp(s->expected,f->rel,sizeof s->expected))return 0;
 if(!mr_commit(&s->base,&f->base,byte))return 0;
 /* All append failure conditions were checked before the base commit. */
 (void)chx_append(&s->track[0],a);
 if(s->tracks==2)(void)chx_append(&s->track[1],b);
 return 1;
}
