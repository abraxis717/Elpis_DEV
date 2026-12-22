#include "task_async_base.c"
/* Owner-only bounded task operations. The worker accesses the mailbox only.
 * Early issue follows the complete graph packet, before observed order bytes.
 * Collection remains an explicit between-byte operation. */
int async_begin(void*p,const uint8_t*prompt,uint64_t origin){
 uint8_t snap[1027];if(!p||!task_order_valid(prompt)||!parse_prompt(prompt,snap)||!tri_drained(p)||!tri_advance(p,2,origin))return 0;
 for(unsigned i=0;i<32;i++)if(!observed_byte(p,prompt[i]))return 0;
 return tri_issue(p,2,snap,sizeof snap);
}
int async_order(void*p,const uint8_t*prompt){if(!task_order_valid(prompt))return 0;for(unsigned i=32;i<36;i++)if(!observed_byte(p,prompt[i]))return 0;return 1;}
int async_byte(void*p,float*z,float*l,unsigned*mask,uint8_t*b){
 double before[64],after[64];uint64_t cb[8],ca[8],t=tri_tick(p);unsigned calls;double u[8]={.5,.5,.5,.5,.5,.5,.5,.5};
 if(!context_state(p,before,cb)||!tri_prepare(p,t,0,l,z,mask,&calls)||calls!=1||!tri_sample(p,t,u,b)||!tri_commit(p,t,*b,RT_INACTIVE,0,RT_INACTIVE,0)||!context_state(p,after,ca))return 0;
 return !memcmp(before,after,sizeof before)&&!memcmp(cb,ca,sizeof cb);
}
int async_end(void*p){if(!tri_drained(p)||!tri_invalidate(p,2))return 0;for(unsigned i=0;i<7;i++)if(!observed_byte(p,10))return 0;return tri_drained(p);}
