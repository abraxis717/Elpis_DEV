#ifndef TBCC_SESSION_H
#define TBCC_SESSION_H
#include "multirate.h"
/* Owner-serialized API. Caller provides correctly aligned, exclusive, nonmoving
 * storage and valid nonoverlapping arrays of indicated sizes. Init exactly once
 * per lifetime; epoch IDs are caller-unique. No asynchronous worker permitted.
 * All state (including weights) is volatile. No ownership of external authority.
 * mode=0: R6C scripted replay; mode=1: externally driven temporal mailbox.
 * A rejected prepare/commit can be retried; internal invariant failure poisons
 * the session. Prepared frame remains frozen until commit; no abort/reset API.
 */
size_t session_bytes(void); size_t session_align(void);
int session_init(void*,size_t,const float*,size_t,uint64_t,unsigned,unsigned,unsigned,unsigned,unsigned);
uint64_t session_tick(const void*);
int session_prepare(void*,uint64_t,int16_t,float*,float*);
int session_sample(const void*,uint64_t,const double*,uint8_t*);
int session_commit(void*,uint64_t,unsigned,unsigned,unsigned,unsigned,unsigned);
/* Scripted compatibility only. Up to 4096 bytes per call; arbitrary many calls
 * within counter bound. On failure reports prefix committed; not batch atomic.
 * No implicit reset. Caller retains input/output buffers; diagnostics optional. */
int session_run(void*,size_t,const uint8_t*,const uint8_t*,const int16_t*,const double*,uint8_t*,float*,float*,size_t*);
/* External owner operations only between committed bytes. Fixed TTL per domain
 * 40/6/5 in domain ticks. Claim copies snapshot into caller-owned buffer. */
int session_advance(void*,unsigned,uint64_t);
int session_invalidate(void*,unsigned);
int session_issue(void*,unsigned,const uint8_t*,size_t);
int session_claim(void*,mr_request*,uint8_t*,size_t,size_t*);
int session_finish(void*,const mr_request*,const int16_t*);
int session_collect(void*);
#endif
