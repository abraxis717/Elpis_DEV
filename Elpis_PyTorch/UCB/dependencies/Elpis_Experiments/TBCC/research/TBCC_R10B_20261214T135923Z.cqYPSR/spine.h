#ifndef ELPIS_TBCC_SPINE_H
#define ELPIS_TBCC_SPINE_H
#include "typed.h"
#define SPINE_ABI 1u
#define SPINE_FEATURES 79u
#define SPINE_BLOCK 32u
/* Versioned in-process C ABI. Not a wire format. All buffers are valid,
 * aligned, mutually disjoint. One nonmoving owner; one worker per port.
 * No heap, I/O, learned weights, inference, or external action authority.
 * Domain results and relational annotations are caller-attested. */
typedef struct {
 uint32_t abi,availability;
 rt_frame protocol;
 uint64_t clock[3],revision[3];
 mr_request lineage[2]; /* zero if absent; TEMP then cognitive */
 float feature[SPINE_FEATURES];
} spine_frame;
size_t spine_bytes(void);
size_t spine_align(void);
int spine_init(void*,size_t,uint64_t,unsigned);
uint64_t spine_tick(const void*);
/* Frame is PRE-byte. Commit binds to epoch/tick and the internally retained
 * canonical frame, not mutable caller output. No abort or implicit reset. */
int spine_prepare(void*,uint64_t,spine_frame*);
int spine_commit(void*,uint64_t,uint64_t,uint8_t,const rt_event[2]);
/* Observed inputs only. Entire block preflight; 0 rejects atomically;
 * -1 is an internal fail-stop after possibly committed prefix. Frames mandatory. */
int spine_ingest(void*,const uint8_t*,const rt_event*,size_t,spine_frame*);
int spine_advance(void*,unsigned,uint64_t);
int spine_invalidate(void*,unsigned);
int spine_issue(void*,unsigned,const uint8_t*,size_t);
int spine_collect(void*,unsigned);
void* spine_port(void*,unsigned);
int spine_worker_claim(void*,mr_request*,uint8_t*,size_t,size_t*);
int spine_worker_finish(void*,const mr_request*,const int16_t*);
int spine_drained(void*);
#endif
