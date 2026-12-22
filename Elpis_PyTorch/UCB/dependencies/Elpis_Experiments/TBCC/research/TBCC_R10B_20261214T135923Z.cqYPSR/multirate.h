#ifndef TBCC_MULTIRATE_H
#define TBCC_MULTIRATE_H
#include "cortex.h"
#include <stdatomic.h>
/* Owner alone touches mr_state. One worker, one mailbox. No allocation/I/O.
 * All buffers valid and nonoverlapping. External clocks are monotone caller
 * inputs in domain-specific units; revision changes invalidate dependencies.
 * Owner must join worker before destruction or epoch reinitialization. */
enum { MR_EXPRESSIVE, MR_ENVIRONMENT, MR_COGNITIVE, MR_DOMAINS };
enum { MR_IDLE, MR_READY, MR_RUNNING, MR_DONE };
typedef struct { uint64_t epoch,id,origin,revision,ttl,byte_origin; uint32_t domain; } mr_request;
typedef struct { uint64_t id,age; int16_t value[TC_WIDTH]; } mr_view; /* id==0: absent */
typedef struct { uint64_t epoch,tick; int16_t local[TC_WIDTH]; mr_view pub[MR_DOMAINS]; } mr_frame;
typedef struct { mr_request key; int16_t value[TC_WIDTH]; } mr_publication;
typedef struct { tc_state core; uint64_t clock[MR_DOMAINS],revision[MR_DOMAINS],seq; mr_request pending; mr_publication pub[MR_DOMAINS]; unsigned outstanding; } mr_state;
typedef struct { atomic_uint phase; mr_request key; uint32_t length; uint8_t snapshot[TB_MAX_CAP]; int16_t result[TC_WIDTH]; unsigned success; } mr_mailbox;
typedef struct { mr_request key; uint32_t length; const uint8_t *snapshot; } mr_job;
int mr_init(mr_state*,uint8_t*,size_t,uint32_t,uint64_t);
int mr_mail_init(mr_mailbox*);
/* External time: domain ENVIRONMENT or COGNITIVE. Expressive clock == byte tick.
 * Revision invalidation is explicit and domain-local; allowed only between bytes. */
int mr_advance(mr_state*,unsigned,uint64_t);
int mr_invalidate(mr_state*,unsigned);
int mr_prepare(mr_state*,mr_frame*);
int mr_commit(mr_state*,const mr_frame*,uint8_t);
/* Expressive payload: NULL,0 -> chronological ring. Other domains: caller's
 * immutable-at-copy encoded observations or cognitive payload, length 1..4096. */
int mr_issue(mr_state*,mr_mailbox*,unsigned,uint64_t,const uint8_t*,size_t);
int mr_claim(mr_mailbox*,mr_job*);
int mr_finish(mr_mailbox*,const mr_request*,const int16_t*);
/* 0 unavailable/prepared; 1 accepted; 2 expired/invalidated; 3 failed/malformed;
 * -1 invariant violation, slot retained. Expiry never releases running job. */
int mr_collect(mr_state*,mr_mailbox*);
/* Owner-only exact chronological copy. Returns length, 0 on empty/rejection. */
size_t mr_snapshot(const tb_state*,uint8_t*,size_t);
#endif
