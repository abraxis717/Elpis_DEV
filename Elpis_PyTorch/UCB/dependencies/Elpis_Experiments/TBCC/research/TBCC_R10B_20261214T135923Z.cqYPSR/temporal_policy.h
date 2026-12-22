#ifndef ELPIS_TEMPORAL_POLICY_H
#define ELPIS_TEMPORAL_POLICY_H
#include <stdint.h>
#include <stddef.h>
/* Owner-serialized API. Caller owns aligned volatile storage. No I/O or allocation. */
size_t tp_bytes(void);
size_t tp_align(void);
int tp_init(void *mem,size_t bytes);
/* -1 invalid, 0 reuse/fallback, 1 refresh required. */
int tp_start(void *mem,const float x[512],int64_t tick,int64_t revision);
int tp_complete(void *mem,const double q[48]);
int tp_predict(void *mem,double *value,int *age,double *raw);
int tp_finalize(void *mem,int admitted);
/* Snapshot: tick, revision, origin, matured, refreshes, reuses, finalized, rejected,
 * ready, staged, new, cache-present; loss[5], scale, cache[16]. */
int tp_view(const void *mem,int64_t meta[12],double loss[5],double *scale,double q[16]);
#endif
