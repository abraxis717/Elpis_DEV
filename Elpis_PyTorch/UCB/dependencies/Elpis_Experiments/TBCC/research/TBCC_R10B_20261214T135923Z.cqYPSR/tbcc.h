#ifndef TBCC_H
#define TBCC_H
#include <stddef.h>
#include <stdint.h>
#define TB_MAX_CAP 4096u
#define TB_MAX_BATCH 4096u
#define TB_MAX_TICK INT64_MAX
/* Serialized caller-owned state. No allocation, I/O, synchronization or
 * model inference. Buffers must be valid, nonoverlapping and exclusively owned.
 * Raw bytes are never rejected on linguistic/encoding grounds. */
typedef struct {
 uint64_t tick, suffix; /* suffix: latest <=8 bytes, newest in low octet */
 uint16_t size, letters, digits, whitespace, high, control;
 uint8_t last, reserved[3];
} tb_frame;
typedef struct { uint8_t *ring; uint32_t cap, mask; tb_frame f; uint16_t hist[256]; } tb_state;
int tb_init(tb_state *s,uint8_t *ring,size_t len,uint32_t cap);
int tb_tick(tb_state *s,uint8_t byte,tb_frame *out);
int tb_batch_frames(tb_state *s,const uint8_t *bytes,size_t n,tb_frame *out);
int tb_batch_final(tb_state *s,const uint8_t *bytes,size_t n,tb_frame *out);
size_t tb_state_bytes(void);
size_t tb_frame_bytes(void);
#endif
