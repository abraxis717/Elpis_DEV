#include "task_joint.c"
/* Owner-only externally observed calibration/training byte. No target is
 * accepted by async_byte, the generated branch. */
int complementary_observe(void*p,unsigned b,float*z,float*l,unsigned*m){
 if(b<48||b>51||!z||!l||!m)return 0;
 uint64_t t=tri_tick(p);unsigned calls;
 return tri_prepare(p,t,1,l,z,m,&calls)&&tri_commit(p,t,b,RT_INACTIVE,0,RT_INACTIVE,0);
}
