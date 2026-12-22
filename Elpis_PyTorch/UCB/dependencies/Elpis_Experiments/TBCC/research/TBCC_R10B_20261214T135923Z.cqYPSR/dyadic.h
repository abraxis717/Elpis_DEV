#ifndef TBCC_DYADIC_H
#define TBCC_DYADIC_H
#include "relation.h"
/* Owner-only fixed suffix adapter. No arbitrary range queries. All buffers
 * nonoverlapping. External clock operations only between prepared decisions. */
typedef struct { mr_state base; uint64_t end; uint8_t delay[127], out[2][4]; } dy_state;
int dy_init(dy_state*,uint8_t*,uint64_t);
int dy_prepare(dy_state*,rel_frame*);
int dy_commit(dy_state*,const rel_frame*,uint8_t,unsigned,unsigned);
#endif
