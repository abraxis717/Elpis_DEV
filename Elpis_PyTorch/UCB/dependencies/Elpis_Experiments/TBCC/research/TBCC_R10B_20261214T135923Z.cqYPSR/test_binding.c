#include "bound_task.c"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <sched.h>
typedef struct {bound_policy*b;mr_mailbox*box;int skip;atomic_uint ready,go;} job;
static void *worker(void*arg){job*j=arg;mr_request k,bad;uint8_t buf[4096];size_t n;
 assert(concurrent_worker_claim(j->box,&k,buf,sizeof buf,&n)&&n==2048);bad=k;bad.id++;
 assert(bp_start(j->b,&bad)==-1);int fresh=bp_start(j->b,&k);assert(fresh>=0);assert(bp_start(j->b,&k)==-1);
 double q[48];for(int i=0;i<16;i++){q[3*i]=i*.01-.5;q[3*i+1]=i*.01;q[3*i+2]=i*.01+.5;}
 if(fresh&&!j->skip){double badq[48];memcpy(badq,q,sizeof q);badq[0]=NAN;assert(!bp_complete(j->b,badq));assert(bp_complete(j->b,q));assert(!bp_complete(j->b,q));}
 else if(!fresh)assert(!bp_complete(j->b,q));
 double v,r;int a;assert(bp_predict(j->b,&v,&a,&r));assert(!bp_predict(j->b,&v,&a,&r));assert(!bp_finish(j->b,&bad,j->skip));
 atomic_store_explicit(&j->ready,1,memory_order_release);while(!atomic_load_explicit(&j->go,memory_order_acquire))sched_yield();
 assert(bp_finish(j->b,&k,j->skip));return NULL;
}
int main(void){tri s[2];bound_policy b[2];static float w[20192];float x[512];unsigned accepted=0,stale=0,failed=0,rejected=0,wrong=0,def=0,cross=0;
 for(int k=0;k<2;k++){assert(tri_init(&s[k],sizeof s[k],w,20192,100+k,0));assert(bp_init(&b[k],sizeof b[k],&s[k]));}
 for(int t=0;t<64;t++)for(int k=0;k<2;k++){
  int skip=t%32==8,expire=t%32==0;for(int i=0;i<512;i++)x[i]=(float)((i+t+k)%37)*.03125f;
  assert(tri_advance(&s[k],1,(uint64_t)t+1));assert(tri_invalidate(&s[k],1));assert(tri_issue(&s[k],1,(uint8_t*)x,sizeof x));assert(!bp_arm(&b[k],&s[1-k]));assert(bp_arm(&b[k],&s[k]));assert(!bp_arm(&b[k],&s[k]));
  job j={.b=&b[k],.box=tri_port(&s[k],1),.skip=skip};atomic_init(&j.ready,0);atomic_init(&j.go,0);pthread_t th;assert(!pthread_create(&th,NULL,worker,&j));
  while(!atomic_load_explicit(&j.ready,memory_order_acquire)){sched_yield();}assert(bp_collect(&b[k],&s[k])==0);assert(bp_collect(&b[k],&s[1-k])==-1);cross++;wrong++;
  if(skip||expire)assert(tri_invalidate(&s[k],1));
  float l[8],z[79];unsigned m,c;uint64_t tick=tri_tick(&s[k]);assert(tri_prepare(&s[k],tick,0,l,z,&m,&c));
  atomic_store_explicit(&j.go,1,memory_order_release);while(atomic_load_explicit(&j.box->phase,memory_order_acquire)!=MR_DONE){sched_yield();}assert(bp_collect(&b[k],&s[k])==0);def++;assert(tri_commit(&s[k],tick,48,0,0,0,0));
  int rc=bp_collect(&b[k],&s[k]);assert(!pthread_join(th,NULL));assert(rc==(skip?3:expire?2:1));assert(bp_last(&b[k])==rc&&bp_collect(&b[k],&s[k])==0&&tri_drained(&s[k]));
  int64_t meta[12];double loss[5],scale,q[16];assert(bp_view(&b[k],meta,loss,&scale,q));assert(meta[0]==t&&meta[6]==t+1&&!meta[9]);if(rc!=1){assert(!meta[11]&&meta[2]==-1&&!b[k].storage.pending[t%6].mask);rejected++;}else if(t%32>=16)assert(meta[11]);
  accepted+=rc==1;stale+=rc==2;failed+=rc==3;
 }
 assert(accepted==120&&stale==4&&failed==4&&rejected==8);
 /* A legacy completion without the bound prediction transaction must not
  * be admitted through the bound collector. Fresh isolated test lane. */
 assert(tri_init(&s[0],sizeof s[0],w,20192,200,0));assert(bp_init(&b[0],sizeof b[0],&s[0]));assert(tri_advance(&s[0],1,1)&&tri_issue(&s[0],1,(uint8_t*)x,sizeof x)&&bp_arm(&b[0],&s[0]));
 mr_request key;uint8_t buf[4096];size_t n;void*port=tri_port(&s[0],1);int16_t v[8]={0};assert(concurrent_worker_claim(port,&key,buf,sizeof buf,&n));assert(concurrent_worker_finish(port,&key,v));assert(bp_collect(&b[0],&s[0])==-1&&s[0].d.active[0]);
 /* Deliberate fixture-only cleanup via legacy collector. */
 assert(tri_collect(&s[0],1)==1&&tri_drained(&s[0]));
 printf("{\"ticks\":128,\"accepted\":%u,\"stale\":%u,\"failed\":%u,\"wrong_ticket\":%u,\"prepared_deferred\":%u,\"cross_lane\":%u,\"cache_rejection\":%u,\"legacy_bypass_rejected\":1,\"binding_bytes\":%zu}\n",accepted,stale,failed,wrong,def,cross,rejected,sizeof(bound_policy));return 0;
}
