#include "task_async.c"
/* Owner-only diagnostic shadow. Force the actual committed byte from a
 * matched trajectory; never mark it as external observation. */
int joint_force(void*p,unsigned b){
 if(b>255)return 0;
 double before[64],after[64];uint64_t cb[8],ca[8],t=tri_tick(p);unsigned calls,mask;float l[8],z[79];
 if(!context_state(p,before,cb)||!tri_prepare(p,t,0,l,z,&mask,&calls)||calls!=1||!tri_commit(p,t,b,RT_INACTIVE,0,RT_INACTIVE,0)||!context_state(p,after,ca))return 0;
 return !memcmp(before,after,sizeof before)&&!memcmp(cb,ca,sizeof cb);
}
unsigned joint_pending(void*p){tri*s=tri_get(p);return s?(s->d.active[0]?1u:0u)|(s->d.active[1]?2u:0u):0u;}
