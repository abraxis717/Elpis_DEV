#include "native.c"
#include "session.h"
#define SESSION_MAGIC UINT64_C(0x5442434352364431)
typedef struct {weights w;e0_padded e;live_state s;decoder d;float z[79],l[8];uint64_t magic;unsigned arm,mode,prev,failed;} session;
size_t session_bytes(void){return sizeof(session);}
size_t session_align(void){return _Alignof(session);}
static int admitted(const session*x){return x&&x->magic==SESSION_MAGIC&&!x->failed&&!x->s.failed&&x->d.tick==x->s.s.dy.end;}
uint64_t session_tick(const void*p){const session*x=p;return admitted(x)?x->d.tick:UINT64_MAX;}
int session_init(void*p,size_t capacity,const float*f,size_t count,uint64_t epoch,unsigned arm,unsigned mask,unsigned mode,unsigned delay,unsigned missing){
 if(!p||((uintptr_t)p%_Alignof(session))||capacity<sizeof(session)||!f||count!=20192||!epoch||arm>4||mask>3||mode>1||delay<1||delay>=16||missing>1||(mode&&missing)||!have_avx())return 0;
 for(size_t i=0;i<count;i++)if(!isfinite(f[i]))return 0;
 session*x=p;memset(x,0,sizeof *x);memcpy(&x->w,f,sizeof x->w);e0_pack(&x->w.micro,&x->e);
 if(!live_init(&x->s,epoch,mask,delay,missing))return 0;
 x->arm=arm;x->mode=mode;x->prev=256;x->magic=SESSION_MAGIC;return 1;
}
static int external_ready(session*x){return admitted(x)&&x->mode==1&&!x->s.ready&&!x->s.s.dy.base.core.prepared;}
int session_advance(void*p,unsigned d,uint64_t t){session*x=p;return external_ready(x)&&mr_advance(&x->s.s.dy.base,d,t);}
int session_invalidate(void*p,unsigned d){session*x=p;return external_ready(x)&&mr_invalidate(&x->s.s.dy.base,d);}
int session_issue(void*p,unsigned d,const uint8_t*b,size_t n){session*x=p;static const uint64_t ttl[]={40,6,5};return external_ready(x)&&d<3&&mr_issue(&x->s.s.dy.base,&x->s.box,d,ttl[d],b,n);}
int session_claim(void*p,mr_request*key,uint8_t*b,size_t capacity,size_t*n){session*x=p;mr_job j;if(!external_ready(x)||!key||!b||!n||atomic_load_explicit(&x->s.box.phase,memory_order_acquire)!=MR_READY||capacity<x->s.box.length)return 0;if(!mr_claim(&x->s.box,&j))return 0;*key=j.key;*n=j.length;memcpy(b,j.snapshot,j.length);return 1;}
int session_finish(void*p,const mr_request*key,const int16_t*result){session*x=p;return external_ready(x)&&mr_finish(&x->s.box,key,result);}
int session_collect(void*p){session*x=p;if(!external_ready(x))return 0;int r=mr_collect(&x->s.s.dy.base,&x->s.box);if(r<0)x->failed=1;return r;}
int session_prepare(void*p,uint64_t t,int16_t obs,float*l,float*z){session*x=p;float o[39];uint8_t r[8],v[8];if(!admitted(x)||!l||!z||x->s.ready||t!=x->d.tick||t>=TB_MAX_TICK||obs<-4096||obs>4096||(x->mode&&obs))return 0;
 if(!x->mode){if(!live_prepare(&x->s,t,obs,o,r,v)){x->failed=1;return 0;}}
 else {if(!rt_prepare(&x->s.s,&x->s.f)){x->failed=1;return 0;}history(&x->s.h,&x->s.f.base,o);observe(&x->s.b,&x->s.f.base,o,0,1,o+24);for(unsigned j=0;j<2;j++)for(unsigned k=0;k<4;k++){r[4*j+k]=x->s.f.rel[j][k];v[4*j+k]=(x->s.f.valid[j]>>k)&1;}x->s.ready=1;}
 memcpy(x->z,o,96);for(unsigned j=0;j<8;j++){for(unsigned i=0;i<4;i++)x->z[24+4*j+i]=v[j]?((r[j]>>(3-i))&1?1.f:-1.f):0.f;x->z[56+j]=v[j];}memcpy(x->z+64,o+24,60);
 predict(&x->w,&x->e,&x->d,x->arm,x->prev,x->z,x->l);for(unsigned j=0;j<8;j++)if(!isfinite(x->l[j])){x->failed=1;return 0;}memcpy(l,x->l,32);memcpy(z,x->z,316);return 1;
}
int session_sample(const void*p,uint64_t t,const double*u,uint8_t*b){const session*x=p;if(!admitted(x)||!x->s.ready||t!=x->d.tick||!u||!b)return 0;unsigned v=0;for(unsigned j=0;j<8;j++){if(!isfinite(u[j])||u[j]<0||u[j]>=1)return 0;v|=(unsigned)(u[j]<1.0/(1.0+exp(-(double)x->l[j])))<<j;}*b=(uint8_t)v;return 1;}
int session_commit(void*p,uint64_t t,unsigned b,unsigned k0,unsigned v0,unsigned k1,unsigned v1){session*x=p;if(!admitted(x)||t!=x->d.tick||!live_commit(&x->s,t,b,k0,v0,k1,v1))return 0;for(unsigned a=0;a<2;a++)for(unsigned j=0;j<2;j++)memcpy(x->d.kv[a][j][t%16],x->d.stage[a][j],128);x->d.tick++;x->prev=b;return 1;}
int session_run(void*p,size_t n,const uint8_t*k,const uint8_t*a,const int16_t*ext,const double*u,uint8_t*b,float*l,float*z,size_t*done){session*x=p;if(!done)return 0;*done=0;if(!admitted(x)||x->mode||x->s.ready||!n||n>4096||n>TB_MAX_TICK-x->d.tick||!k||!a||!ext||!u||!b)return 0;for(size_t i=0;i<n;i++){uint64_t t=x->d.tick;float ll[8],zz[79];uint8_t q;
 /* Preflight caller inputs before changing the prepared state. */
 int16_t obs=ext[2*i+(t/16)%2];if(obs<-4096||obs>4096)return 0;for(unsigned j=0;j<8;j++)if(!isfinite(u[8*i+j])||u[8*i+j]<0||u[8*i+j]>=1)return 0;for(unsigned j=0;j<2;j++){unsigned kind=k[2*i+j],val=a[2*i+j];if(x->s.s.mask&(1u<<j)){if(!((kind==RT_EXACT&&val<16)||((kind==RT_NEUTRAL||kind==RT_UNKNOWN)&&val==0)))return 0;}else if(kind!=RT_INACTIVE||val)return 0;}
 if(!session_prepare(x,t,obs,ll,zz)||!session_sample(x,t,u+8*i,&q)||!session_commit(x,t,q,k[2*i],a[2*i],k[2*i+1],a[2*i+1])){x->failed=1;return 0;}
 b[i]=q;if(l)memcpy(l+8*i,ll,32);if(z)memcpy(z+79*i,zz,316);++*done;}return 1;}
