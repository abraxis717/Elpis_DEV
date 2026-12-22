#ifndef CORTEX_H
#define CORTEX_H
#include "tbcc.h"
#define TC_WIDTH 8u
#define TC_TTL 16u
#define TC_LIMIT 4096
/* Owner-thread protocol only. Worker gets a copied snapshot, not tc_state.
 * All buffers valid, exclusive and nonoverlapping. Epoch must be unique
 * across owner incarnations; caller must join workers before destroying state. */
typedef struct { uint64_t epoch, id, origin; } tc_request;
typedef struct { uint64_t epoch,tick,publication; int16_t local[TC_WIDTH],prospect[TC_WIDTH]; uint8_t fresh,age,reserved[6]; } tc_frame;
typedef struct { tb_state ingress; uint64_t epoch,seq; tc_request pending,accepted; int16_t local[TC_WIDTH],prospect[TC_WIDTH]; uint8_t outstanding,active,prepared; } tc_state;
/* All functions serialized. 1 = success; 0 = rejected; complete returns
 * 2 for matching but expired completion (retired without publication). */
int tc_init(tc_state*,uint8_t*,size_t,uint32_t,uint64_t);
int tc_prepare(tc_state*,tc_frame*);
int tc_commit(tc_state*,const tc_frame*,uint8_t);
int tc_prefill(tc_state*,const uint8_t*,size_t,tc_frame*);
int tc_issue(tc_state*,tc_request*,uint8_t*,size_t);
int tc_complete(tc_state*,const tc_request*,const int16_t*);
int tc_retire(tc_state*,const tc_request*); /* only after worker stopped */
size_t tc_state_bytes(void);
size_t tc_frame_bytes(void);
#endif
