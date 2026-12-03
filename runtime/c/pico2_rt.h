#ifndef PICO2_RT_H
#define PICO2_RT_H
#include <stdint.h>
#define P2_CAP 150000
#define P2_H 256
/* Single agent per instance. Stage bytes in model_buffer, then call load. */
uint8_t *model_buffer(void);
float *observation(void);
float *logits(void);
float *hidden(void);
int load(unsigned length);
int step(void);
void reset(void);
uint32_t le32(const uint8_t *p);
int valid_tensor(const uint8_t *p,unsigned rows);
float dot_row(const uint8_t *tensor,unsigned rows,unsigned cols,unsigned row,const float *x);
void memory_reset(void);
void memory_observe(float *obs,int gated);
#endif
