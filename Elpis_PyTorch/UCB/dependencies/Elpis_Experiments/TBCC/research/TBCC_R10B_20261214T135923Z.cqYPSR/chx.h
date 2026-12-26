#ifndef CHX_H
#define CHX_H
#include <stddef.h>
#include <stdint.h>
#define CHX_MAX_CAPACITY 4096u
#define CHX_MAX_COUNTER INT64_MAX
/* Caller owns the buffer and window, must not modify them except through API.
 * Serialized use only. No allocations or IO. Invalid calls leave state/output unchanged. */
typedef struct { uint8_t *tree; uint64_t end; uint32_t cap; uint8_t packed; uint8_t lut; } chx_window;
size_t chx_bytes(uint32_t cap, unsigned packed);
int chx_compose(unsigned a,unsigned b,unsigned lut,uint8_t *out);
int chx_init(chx_window *w,uint8_t *buf,size_t len,uint32_t cap,unsigned packed,unsigned lut);
int chx_append(chx_window *w,unsigned r);
int chx_query(const chx_window *w,uint64_t lo,uint64_t hi,uint8_t *out);
uint64_t chx_start(const chx_window *w);
size_t chx_window_size(void);
/* unchecked internal operations: inputs must be nibbles */
static inline uint8_t chx_direct(uint8_t a,uint8_t b) {
 return (uint8_t)(((a&8)?(b&12):0)|((a&4)?((b&3)<<2):0)|((a&2)?((b&12)>>2):0)|((a&1)?(b&3):0));
}
extern const uint8_t chx_table[128];
static inline uint8_t chx_lut(uint8_t a,uint8_t b) {
 unsigned i=((unsigned)a<<4)|b;
 return (uint8_t)((chx_table[i>>1]>>((i&1)?0:4))&15);
}
#endif
