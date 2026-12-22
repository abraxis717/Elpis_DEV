#ifndef TBCC_CONCURRENT_H
#define TBCC_CONCURRENT_H
#include "session.h"
/* Owner-only functions, except worker_claim/worker_finish. One worker per
 * nonmoving, caller-owned session. Port points only to the SPSC mailbox.
 * Owner acquires port before worker start, never calls legacy session API on
 * wrapped state. Join worker before freeing or reinitializing session.
 * No concurrent owner calls. No worker access to model, clocks, or ingress.
 * Claim copies snapshot; worker must finish exactly once, including failures.
 * Expiry/revision never recycles outstanding slot. No heap, I/O, or threads
 * created by this interface. Caller-owned buffers valid/nonoverlapping. */
size_t concurrent_bytes(void); size_t concurrent_align(void);
int concurrent_init(void*,size_t,const float*,size_t,uint64_t,unsigned,unsigned);
void *concurrent_worker_port(void*);
uint64_t concurrent_tick(const void*);
int concurrent_prepare(void*,uint64_t,float*,float*);
int concurrent_sample(const void*,uint64_t,const double*,uint8_t*);
int concurrent_commit(void*,uint64_t,unsigned,unsigned,unsigned,unsigned,unsigned);
int concurrent_advance(void*,unsigned,uint64_t);
int concurrent_invalidate(void*,unsigned);
int concurrent_issue(void*,unsigned,const uint8_t*,size_t);
int concurrent_collect(void*);
int concurrent_worker_claim(void*,mr_request*,uint8_t*,size_t,size_t*);
int concurrent_worker_finish(void*,const mr_request*,const int16_t*);
/* Owner checks only after worker join. Does not release resources. */
int concurrent_drained(const void*);
#endif
