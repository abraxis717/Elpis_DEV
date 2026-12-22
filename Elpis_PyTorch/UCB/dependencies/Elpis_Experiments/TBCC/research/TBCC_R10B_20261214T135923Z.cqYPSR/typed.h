#ifndef TBCC_TYPED_H
#define TBCC_TYPED_H
#include "dyadic.h"
/* Owner-only, fixed track mask for one epoch. Inactive is not unknown;
 * neutral is an explicit caller assertion of no relational transition.
 * Unknown invalidates every suffix containing the unknown event.
 * Caller supplies already validated domain annotations, not raw text bytes.
 * No semantic authentication is implied by this structural admission API. */
enum { RT_INACTIVE, RT_NEUTRAL, RT_EXACT, RT_UNKNOWN };
typedef struct { uint8_t kind,value; } rt_event;
typedef struct { mr_frame base; uint8_t rel[2][4],valid[2],mask; } rt_frame;
typedef struct { dy_state dy; uint64_t gap[2]; uint8_t mask; } rt_state;
int rt_init(rt_state*,uint8_t*,uint64_t,unsigned);
int rt_prepare(rt_state*,rt_frame*);
int rt_commit(rt_state*,const rt_frame*,uint8_t,const rt_event[2]);
#endif
