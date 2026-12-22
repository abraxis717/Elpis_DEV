#ifndef TBCC_DUAL_H
#define TBCC_DUAL_H
#include "selective.h"
/* Owner-only, nonmoving caller-owned storage. Exactly two independent SPSC
 * ports, environmental and cognitive. No expressive requests through this API.
 * Worker uses concurrent_worker_claim/finish on its own port only. Join both
 * workers before destruction. No direct legacy owner calls on wrapped state. */
size_t dual_bytes(void);size_t dual_align(void);
int dual_init(void*,size_t,const float*,size_t,uint64_t,unsigned);
void *dual_port(void*,unsigned);
uint64_t dual_tick(void*);
int dual_advance(void*,unsigned,uint64_t);
int dual_invalidate(void*,unsigned);
int dual_issue(void*,unsigned,const uint8_t*,size_t);
int dual_collect(void*,unsigned);
int dual_drained(void*);
int dual_scores(void*,double*,uint64_t*);
int dual_prepare(void*,uint64_t,unsigned,float*,float*,unsigned*,unsigned*);
int dual_sample(void*,uint64_t,const double*,uint8_t*);
int dual_commit(void*,uint64_t,unsigned,unsigned,unsigned,unsigned,unsigned);
#endif
