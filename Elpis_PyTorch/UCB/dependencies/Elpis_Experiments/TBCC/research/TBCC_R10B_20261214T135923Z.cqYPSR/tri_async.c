#include "dual.c"
#include "tri.h"
#define TRI_MAGIC UINT64_C(0x5442434352374331)
/* Retain the complete pinned dual session, including its inactive legacy
 * selector fields; no changes to worker ownership, authority or weight layout. */
typedef struct {dual d;uint64_t magic,observations;double scores[8][8];uint64_t counts[8];unsigned availability;float staged[8][8];unsigned observed,audit,choice;} tri;
static tri *tri_get(void*p){tri*s=p;return s&&s->magic==TRI_MAGIC&&dual_get(&s->d)?s:NULL;}
static unsigned avail8(const float*z){unsigned a=avail(z)&1u;if(z[72]>0)a|=2;if(z[77]>0)a|=4;return a;}
#ifndef COORD_MODE
#define COORD_MODE 0
#endif
static void candidate8(const weights*w,const e0_padded*e,const float*z,const float*h,unsigned m,const float*coords,float*l){
 if(!COORD_MODE){float f0[79];memcpy(f0,z,316);if(!(m&2))memset(f0+70,0,12);if(!(m&4))memset(f0+75,0,12);candidate(w,e,f0,h,(m&1)|((m&6)?2u:0u),l);return;}
 float f[91],c[32],x[32];memcpy(f,z,316);
 if(!(m&1))memset(f+24,0,160);
 if(!(m&2))memset(f+70,0,12);
 if(!(m&4))memset(f+75,0,12);
 for(unsigned j=0;j<3;j++)fpavx(e,f+64+5*j,f+79+4*j);
 if(COORD_MODE)for(unsigned j=0;j<4;j++)f[87+j]=(m&4)?coords[j]:0.f;
 linear(&w->proj[0][0],NULL,f,c,91,32);memcpy(x,h,128);add(x,c);linear(&w->read[0][0],w->rbias,x,l,32,8);
}

static unsigned choose8(const double*s,unsigned a,uint64_t n){if(n<32)return a;unsigned best=0;double v=s[0];for(unsigned m=1;m<8;m++)if((m&a)==m){double q=s[m]+.005*((m&1)+((m>>1)&1)+((m>>2)&1));if(q<v){v=q;best=m;}}return best;}
size_t tri_bytes(void){return sizeof(tri);}
size_t tri_align(void){return _Alignof(tri);}
int tri_init(void*p,size_t n,const float*w,size_t count,uint64_t epoch,unsigned mask){if(!p||n<sizeof(tri)||(uintptr_t)p%_Alignof(tri))return 0;tri*s=p;memset(s,0,sizeof *s);if(!dual_init(&s->d,sizeof s->d,w,count,epoch,mask))return 0;s->magic=TRI_MAGIC;return 1;}
void *tri_port(void*p,unsigned k){tri*s=tri_get(p);return s?dual_port(&s->d,k):NULL;}
uint64_t tri_tick(void*p){tri*s=tri_get(p);return s?dual_tick(&s->d):UINT64_MAX;}
int tri_advance(void*p,unsigned k,uint64_t t){tri*s=tri_get(p);return s&&dual_advance(&s->d,k,t);}
int tri_invalidate(void*p,unsigned k){tri*s=tri_get(p);return s&&dual_invalidate(&s->d,k);}
int tri_issue(void*p,unsigned k,const uint8_t*b,size_t n){tri*s=tri_get(p);return s&&dual_issue(&s->d,k,b,n);}
int tri_collect(void*p,unsigned k){tri*s=tri_get(p);return s?dual_collect(&s->d,k):0;}
int tri_drained(void*p){tri*s=tri_get(p);return s&&dual_drained(&s->d);}
int tri_scores(void*p,double*out,uint64_t*n){tri*s=tri_get(p);if(!s||!out||!n)return 0;memcpy(out,s->scores[0],sizeof s->scores[0]);*n=s->observations;return 1;}
int tri_prepare(void*p,uint64_t t,unsigned observed,float*l,float*z,unsigned*mask,unsigned*calls){
 tri*s=tri_get(p);if(!s||!l||!z||!mask||!calls||observed>1)return 0;session*x=dual_owner(&s->d);if(!external_ready(x)||t!=x->d.tick||t>=TB_MAX_TICK)return 0;
 float o[39];uint8_t r[8],v[8];
 #include "live_features.inc"
 float coords[4]={0};
 if(COORD_MODE&&x->s.f.base.pub[2].id){
  const mr_publication*pub=&dual_base(&s->d)->pub[2];
  if(t<pub->key.byte_origin||(COORD_MODE!=3&&t-pub->key.byte_origin>=4)){x->failed=1;return 0;}
  unsigned j=(unsigned)(t-pub->key.byte_origin);
  unsigned shift=0;
  if(COORD_MODE==2){unsigned order=(unsigned)pub->value[0];if(order>255){x->failed=1;return 0;}shift=(order>>(2*j))&3u;}
  for(unsigned k=0;k<4;k++){int16_t v0=x->s.f.base.pub[2].value[3+((k+shift)%4)];if(v0!=4096&&v0!=-4096){x->failed=1;return 0;}coords[k]=v0/4096.f;}
 }
 float h[32],q[32];memcpy(h,x->w.emb[x->prev],128);block(&x->w,&x->d,0,h);block(&x->w,&x->d,1,h);norm(h,x->w.nw,x->w.nb,q);
 if(COORD_MODE==3&&x->s.f.base.pub[2].id){
  float a4[4],mx=q[0],sum=0,rot[4]={0};for(unsigned k=1;k<4;k++)if(q[k]>mx)mx=q[k];
  for(unsigned k=0;k<4;k++){a4[k]=expf(4.f*(q[k]-mx));sum+=a4[k];}
  for(unsigned k=0;k<4;k++)for(unsigned j=0;j<4;j++)rot[k]+=a4[j]/sum*coords[(k+j)%4];
  memcpy(coords,rot,sizeof coords);
 }

 unsigned a=avail8(x->z);s->availability=a;uint64_t n=s->counts[a];s->choice=(!observed&&n<32)?0:choose8(s->scores[a],a,n);
 s->observed=observed;s->audit=observed&&(n<32||n%8==0);
 for(unsigned m=0;m<8;m++)if((s->audit&&(m&a)==m)||m==s->choice){candidate8(&x->w,&x->e,x->z,q,m,coords,s->staged[m]);for(unsigned j=0;j<8;j++)if(!isfinite(s->staged[m][j])){x->failed=1;return 0;}}
 memcpy(x->l,s->staged[s->choice],32);memcpy(l,x->l,32);memcpy(z,x->z,316);*mask=s->choice;*calls=s->audit?(1u<<((a&1)+((a>>1)&1)+((a>>2)&1))):1;return 1;
}
int tri_sample(void*p,uint64_t t,const double*u,uint8_t*b){tri*s=tri_get(p);return s&&dual_sample(&s->d,t,u,b);}
int tri_commit(void*p,uint64_t t,unsigned b,unsigned k0,unsigned v0,unsigned k1,unsigned v1){tri*s=tri_get(p);if(!s||!concurrent_commit(&s->d.s.c,t,b,k0,v0,k1,v1))return 0;if(s->observed){unsigned a=s->availability;if(s->audit)for(unsigned m=0;m<8;m++)if((m&a)==m)s->scores[a][m]=.96875*s->scores[a][m]+.03125*loss(s->staged[m],b);++s->counts[a];++s->observations;}s->observed=s->audit=0;return 1;}

/* Explicit diagnostic: all banks and per-bank observation counts. */
int context_state(void*p,double*out,uint64_t*n){tri*s=tri_get(p);if(!s||!out||!n)return 0;memcpy(out,s->scores,sizeof s->scores);memcpy(n,s->counts,sizeof s->counts);return 1;}
