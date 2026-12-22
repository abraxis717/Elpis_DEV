#ifndef TBCC_QUANT_H
#define TBCC_QUANT_H
#include "e0.h"
/* Canonical CHX per-output unsigned codes, high nibble first. Exact encoded payload lengths. */
enum { Q8, Q4, QA4 };
typedef struct { uint8_t bytes[136]; } qbank;
size_t qsize(unsigned kind);
void qencode(const e0_micro*,unsigned,qbank*);
void qdecode(const qbank*,unsigned,e0_micro*);
void qscalar(const qbank*,unsigned,const float*,float*);
void qavx(const qbank*,unsigned,const float*,float*);
void fpavx(const e0_padded*,const float*,float*);
int have_avx(void);
#endif
