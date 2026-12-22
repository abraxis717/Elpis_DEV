#ifndef TBCC_R10B_BINDING_H
#define TBCC_R10B_BINDING_H
#include "spine.h"
typedef int (*r10b_forecast)(void*,const float*,double*);
typedef struct {mr_request key; int16_t result[8]; int fresh,age,success; double value,raw;} r10b_result;
/* Owner serializes issue/collect and all spine mutations. One retained worker
 * per lane. No concurrent direct issue/collect on the bound spine. Nonmoving
 * caller storage; join before destruction. Failure -1 is fail-stop. */
size_t r10b_bytes(void);
size_t r10b_align(void);
int r10b_init(void*,size_t,void*,size_t,uint64_t,unsigned);
int r10b_advance(void*,unsigned,uint64_t);
int r10b_invalidate(void*,unsigned);
int r10b_issue_temp(void*,uint64_t,const float[512]);
int r10b_issue_cog(void*,uint64_t,const uint8_t[32]);
/* skip/corrupt are explicit qualification fault injections only. */
int r10b_work(void*,unsigned,r10b_forecast,void*,unsigned,unsigned,r10b_result*);
int r10b_collect(void*,unsigned);
int r10b_policy_copy(const void*,void*,size_t);
int r10b_drained(void*);
#endif
