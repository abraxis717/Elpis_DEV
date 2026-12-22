#ifndef TBCC_E0_H
#define TBCC_E0_H
#include "batch.h"
/* Immutable fixture/weight representations; caller-owned, no allocation. */
typedef struct {float w[4][5][6];} e0_micro;
typedef struct {float w[4][5][8];} e0_padded;
typedef struct {float c[4][55];} e0_moments;
void e0_pack(const e0_micro*,e0_padded*);
void e0_project(const e0_micro*,e0_moments*);
void e0_direct(const e0_micro*,const float*,float*);
void e0_lane(const e0_padded*,const float*,float*);
void e0_poly(const e0_moments*,const float*,float*);
void e0_features(const mr_frame*,unsigned,float*);
#endif
