#ifndef TBCC_BATCH_H
#define TBCC_BATCH_H
#include "multirate.h"
#define MR_MAX_STREAMS 32u
int mr_prefill_frames(mr_state*,const uint8_t*,size_t,mr_frame*);
int mr_prefill_final(mr_state*,const uint8_t*,size_t,mr_frame*);
int mr_batch_commit(mr_state*const*,const mr_frame*,const uint8_t*,size_t);
int ref_prepare(mr_state*,mr_frame*);
int ref_commit(mr_state*,const mr_frame*,uint8_t);
#endif
