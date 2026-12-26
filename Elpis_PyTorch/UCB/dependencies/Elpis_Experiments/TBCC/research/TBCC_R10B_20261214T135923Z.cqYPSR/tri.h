#ifndef TBCC_TRI_H
#define TBCC_TRI_H
#include "dual.h"
/* Owner-only nonmoving session, worker ports retain dual SPSC semantics.
 * Masks: 1=chronological CHX, 2=TEMP, 4=cognitive. Externally observed
 * provenance is caller-attested. Score array has eight entries. */
size_t tri_bytes(void);size_t tri_align(void);
int tri_init(void*,size_t,const float*,size_t,uint64_t,unsigned);
void *tri_port(void*,unsigned);
uint64_t tri_tick(void*);
int tri_advance(void*,unsigned,uint64_t);
int tri_invalidate(void*,unsigned);
int tri_issue(void*,unsigned,const uint8_t*,size_t);
int tri_collect(void*,unsigned);
int tri_drained(void*);
int tri_scores(void*,double*,uint64_t*);
int tri_prepare(void*,uint64_t,unsigned,float*,float*,unsigned*,unsigned*);
int tri_sample(void*,uint64_t,const double*,uint8_t*);
int tri_commit(void*,uint64_t,unsigned,unsigned,unsigned,unsigned,unsigned);
#endif
