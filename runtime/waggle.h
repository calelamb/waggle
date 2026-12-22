/* Waggle: runs a .wgl model in whole numbers. C99, no heap, no floating point, no recursion, no globals.
 *
 *     wgl_model_t m;
 *     if (wgl_open(&m, file, size) != WGL_OK) ...          the file stays where it is, for example in flash
 *     wgl_start(&m, memory);                               wgl_memory(&m) bytes, clears the state
 *     memcpy(wgl_input(&m, 0), x, wgl_input_size(&m, 0));
 *     if (wgl_run(&m) == WGL_OK) ... wgl_output(&m, 0) ...
 *
 * The sources are waggle.c, check.c, ops.c and kernels.c.
 */
#ifndef WAGGLE_H
#define WAGGLE_H

#include <stdbool.h>
#include <stdint.h>

enum {
    WGL_OK = 0,
    WGL_E_SIZE = 1,      /* too short, too long, or not the length the header says */
    WGL_E_MAGIC = 2,     /* not a WGL1 file */
    WGL_E_CRC = 3,       /* the file is damaged */
    WGL_E_HEADER = 4,    /* the header doesn't add up */
    WGL_E_TENSOR = 5,    /* a tensor is malformed or outside of its block */
    WGL_E_OPERATION = 6, /* unknown operation, or a setting out of range */
    WGL_E_SHAPE = 7,     /* dtypes or shapes don't fit the operation */
    WGL_E_OVERLAP = 8,   /* an output overlaps an input */
    WGL_E_IO = 9,        /* an input or output of the model is not allowed */
    WGL_E_ID = 10,       /* while running: a token is outside of its table */
    WGL_E_START = 11     /* run before open and start */
};

typedef struct {
    const uint8_t *file;
    uint8_t *memory;
    uint32_t size, arena_size, state_size, weights_start;
    uint16_t n_tensors, n_ops, next;
    uint8_t n_inputs, n_outputs, error;
} wgl_model_t;

extern const uint32_t wgl_model_bytes; /* sizeof(wgl_model_t), for callers that are not written in C */

/* 0, or a WGL_E_ reason. Checks the whole file; a refused model does nothing when run. */
uint8_t wgl_open(wgl_model_t *m, const uint8_t *file, uint32_t size);
/* Bytes of arena plus state that the caller has to provide. */
uint32_t wgl_memory(const wgl_model_t *m);
/* Takes the memory and clears it, the state included. Call it again to reset. */
void wgl_start(wgl_model_t *m, uint8_t *memory);
/* Where input or output i lies, and how many bytes it has. NULL and 0 if there is none. */
void *wgl_input(const wgl_model_t *m, uint8_t i);
const void *wgl_output(const wgl_model_t *m, uint8_t i);
uint32_t wgl_input_size(const wgl_model_t *m, uint8_t i);
uint32_t wgl_output_size(const wgl_model_t *m, uint8_t i);
/* The whole model, from the first operation. 0, or a WGL_E_ reason. */
uint8_t wgl_run(wgl_model_t *m);
/* One operation. true: there are more. false: that was the last one, or it failed (see wgl_error). */
bool wgl_step(wgl_model_t *m);
uint8_t wgl_error(const wgl_model_t *m);

#endif
