#ifndef TBCC_RELATION_H
#define TBCC_RELATION_H
#include "multirate.h"
#include "chx.h"
/* Owner-only adapter. Explicit relation annotation, NOT inferred byte semantics.
 * Do not call byte commit/prefill on base directly. External clocks/mailbox may
 * be advanced through base only outside a prepared decision. Fixed 512-byte cap. */
#define REL_CAP 512u
typedef struct { mr_frame base; uint8_t rel[2][4]; } rel_frame;
typedef struct { mr_state base; chx_window track[2]; uint8_t trees[2][REL_CAP*2]; uint8_t expected[2][4]; unsigned tracks; } rel_state;
int rel_init(rel_state*,uint8_t*,uint64_t,unsigned,unsigned,unsigned);
int rel_prepare(rel_state*,rel_frame*);
int rel_commit(rel_state*,const rel_frame*,uint8_t,unsigned,unsigned);
#endif
