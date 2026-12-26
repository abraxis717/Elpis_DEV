#include "spine.h"
#include <string.h>
#define SPINE_MAGIC UINT64_C(0x454c504953313041)
typedef struct {
 uint64_t magic; rt_state rel; uint8_t ring[512]; int16_t hist[2][8];
 mr_mailbox box[2]; mr_request pending[2]; unsigned active[2],failed;
 rt_frame prepared;
} spine;
static const spine* valid(const void*p){const spine*s=p;return s&&(uintptr_t)s%_Alignof(spine)==0&&s->magic==SPINE_MAGIC&&!s->failed&&s->rel.dy.end==s->rel.dy.base.core.ingress.f.tick?s:NULL;}
static spine* ready(void*p){spine*s=valid(p)?p:NULL;return s&&!s->rel.dy.base.core.prepared&&!s->rel.dy.base.outstanding?s:NULL;}
static int lane_ok(unsigned d){return d==1||d==2;}
size_t spine_bytes(void){return sizeof(spine);}
size_t spine_align(void){return _Alignof(spine);}
int spine_init(void*p,size_t n,uint64_t epoch,unsigned tracks){if(!p||(uintptr_t)p%_Alignof(spine)||n<sizeof(spine)||!epoch||tracks>3)return 0;spine*s=p;memset(s,0,sizeof *s);if(!rt_init(&s->rel,s->ring,epoch,tracks)||!mr_mail_init(s->box)||!mr_mail_init(s->box+1))return 0;s->magic=SPINE_MAGIC;return 1;}
uint64_t spine_tick(const void*p){const spine*s=valid(p);return s?s->rel.dy.end:UINT64_MAX;}
static int ev_ok(const rt_event*e,unsigned m){for(unsigned d=0;d<2;d++){unsigned k=e[d].kind,v=e[d].value;if(!(m&(1u<<d))){if(k!=RT_INACTIVE||v)return 0;}else if(!((k==RT_EXACT&&v<16)||((k==RT_NEUTRAL||k==RT_UNKNOWN)&&!v)))return 0;}return 1;}
static void features(const spine*s,spine_frame*f){const rt_frame*r=&s->prepared;const mr_state*m=&s->rel.dy.base;float*z=f->feature;f->abi=SPINE_ABI;f->protocol=*r;memcpy(f->clock,m->clock,sizeof f->clock);f->clock[0]=r->base.tick;memcpy(f->revision,m->revision,sizeof f->revision);
 for(unsigned j=0;j<8;j++)z[j]=r->base.local[j]/4096.f;
 for(unsigned k=0;k<2;k++){unsigned lim=k?128:32,n=r->base.tick<lim?(unsigned)r->base.tick:lim;float inv=1.f/(float)(n?n:1);for(unsigned j=0;j<8;j++)z[8+8*k+j]=s->hist[k][j]*inv;}
 for(unsigned j=0;j<8;j++){unsigned d=j/4,k=j%4,v=(r->valid[d]>>k)&1;z[56+j]=(float)v;for(unsigned i=0;i<4;i++)z[24+4*j+i]=v?((r->rel[d][k]>>(3-i))&1?1.f:-1.f):0.f;if(v)f->availability|=1;}
 static const unsigned ttl[3]={40,6,5};for(unsigned d=0;d<3;d++){const mr_view*v=r->base.pub+d;unsigned present=v->id!=0;z[64+5*d]=z[d];z[65+5*d]=present?v->value[d]/4096.f:0.f;z[66+5*d]=present?(float)v->age/(float)ttl[d]:0.f;z[67+5*d]=(float)present;z[68+5*d]=(float)d-1;if(d&&present){f->lineage[d-1]=m->pub[d].key;f->availability|=1u<<d;}}
}
int spine_prepare(void*p,uint64_t t,spine_frame*f){spine*s=ready(p);if(!s||!f||t!=s->rel.dy.end||t>=TB_MAX_TICK)return 0;memset(&s->prepared,0,sizeof s->prepared);if(!rt_prepare(&s->rel,&s->prepared)){s->failed=1;return 0;}memset(f,0,sizeof *f);features(s,f);return 1;}
int spine_commit(void*p,uint64_t epoch,uint64_t t,uint8_t b,const rt_event e[2]){spine*s=valid(p)?p:NULL;if(!s||!e||!s->rel.dy.base.core.prepared||epoch!=s->rel.dy.base.core.epoch||t!=s->rel.dy.end||!ev_ok(e,s->rel.mask))return 0;if(!rt_commit(&s->rel,&s->prepared,b,e)){s->failed=1;return 0;}const tb_state*r=&s->rel.dy.base.core.ingress;for(unsigned k=0;k<2;k++){unsigned lim=k?128:32,old=t>=lim?r->ring[(t-lim)&r->mask]:0;for(unsigned j=0;j<8;j++)s->hist[k][j]+=(int16_t)(2*(int)((b>>j)&1)-1-(t>=lim?(2*(int)((old>>j)&1)-1):0));}return 1;}
int spine_ingest(void*p,const uint8_t*b,const rt_event*e,size_t n,spine_frame*f){spine*s=ready(p);if(!s||!b||!e||!f||!n||n>SPINE_BLOCK||n>TB_MAX_TICK-s->rel.dy.end)return 0;for(size_t i=0;i<n;i++)if(!ev_ok(e+2*i,s->rel.mask))return 0;for(size_t i=0;i<n;i++){uint64_t t=s->rel.dy.end;if(!spine_prepare(s,t,f+i)||!spine_commit(s,f[i].protocol.base.epoch,t,b[i],e+2*i)){s->failed=1;return -1;}}return 1;}
int spine_advance(void*p,unsigned d,uint64_t t){spine*s=ready(p);return s&&lane_ok(d)&&mr_advance(&s->rel.dy.base,d,t);}
int spine_invalidate(void*p,unsigned d){spine*s=ready(p);return s&&lane_ok(d)&&mr_invalidate(&s->rel.dy.base,d);}
int spine_issue(void*p,unsigned d,const uint8_t*b,size_t n){spine*s=ready(p);if(!s||!lane_ok(d)||s->active[d-1])return 0;mr_state*m=&s->rel.dy.base;if(!mr_issue(m,s->box+d-1,d,d==1?6:5,b,n))return 0;s->pending[d-1]=m->pending;s->active[d-1]=1;m->outstanding=0;memset(&m->pending,0,sizeof m->pending);return 1;}
int spine_collect(void*p,unsigned d){spine*s=ready(p);if(!s||!lane_ok(d)||!s->active[d-1])return 0;mr_state*m=&s->rel.dy.base;m->pending=s->pending[d-1];m->outstanding=1;int r=mr_collect(m,s->box+d-1);m->outstanding=0;memset(&m->pending,0,sizeof m->pending);if(r<0)s->failed=1;else if(r>0){s->active[d-1]=0;memset(s->pending+d-1,0,sizeof(mr_request));}return r;}
void*spine_port(void*p,unsigned d){spine*s=ready(p);return s&&lane_ok(d)?s->box+d-1:NULL;}
int spine_worker_claim(void*p,mr_request*k,uint8_t*b,size_t cap,size_t*n){mr_mailbox*m=p;mr_job j;if(!m||!k||!b||!n||atomic_load_explicit(&m->phase,memory_order_acquire)!=MR_READY||cap<m->length||!mr_claim(m,&j))return 0;*k=j.key;*n=j.length;memcpy(b,j.snapshot,j.length);return 1;}
int spine_worker_finish(void*p,const mr_request*k,const int16_t*v){return mr_finish(p,k,v);}
int spine_drained(void*p){spine*s=ready(p);return s&&!s->active[0]&&!s->active[1]&&atomic_load_explicit(&s->box[0].phase,memory_order_acquire)==MR_IDLE&&atomic_load_explicit(&s->box[1].phase,memory_order_acquire)==MR_IDLE;}
