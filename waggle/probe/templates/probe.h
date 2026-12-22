/* Written by `waggle probe make`. What the generated programs and the two mains share. */
#ifndef PROBE_H
#define PROBE_H

#include <stdint.h>

#include "waggle.h"
#include "waggle_port.h"

#define PROBE_LINE_BYTES 128

typedef struct {
    const char *op, *dtype;
    uint32_t outputs, terms, calls;
    const uint8_t *model;
    uint32_t model_bytes;
    const uint8_t *inputs; /* all inputs joined, or NULL: all zeros */
    uint32_t input_bytes;
    uint32_t crc; /* CRC-32 (zlib) of the output bytes the Python twin gives */
} probe_sample_t;

/* probe_programs.c */
extern const probe_sample_t probe_samples[];
extern const uint32_t probe_count, probe_repeat;
extern const probe_sample_t probe_chain; /* several operations in a row; only when single operations are measured */
extern uint8_t *const probe_memory;      /* static, large enough for every program here */
extern const uint32_t probe_memory_bytes;

/* probe_common.c */
void probe_calibrate(void);             /* what two timer reads cost */
uint32_t probe_since(uint32_t start);   /* ticks since start, less that cost */
int probe_open(wgl_model_t *m, const probe_sample_t *s);  /* 1 if the runtime takes the model and it fits */
void probe_load(wgl_model_t *m, const probe_sample_t *s); /* a fresh start with the inputs in place */
uint32_t probe_crc_of_outputs(const wgl_model_t *m);
char *probe_text(char *at, const char *text);      /* appends; returns the new end */
char *probe_number(char *at, uint32_t value);      /* appends a decimal number */

#endif
