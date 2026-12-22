/* Shared by waggle.c, check.c and ops.c. Not part of the interface. */
#ifndef WGL_INTERNAL_H
#define WGL_INTERNAL_H

#include "kernels.h"
#include "waggle.h"

#define WGL_HEADER_BYTES 32u
#define WGL_TENSOR_BYTES 20u
#define WGL_OPERATION_BYTES 24u
#define WGL_MAX_BYTES 0xFFFFFFul /* the eZ80 addresses 24 bits */
#define WGL_MAX_TERMS 65535ul    /* numbers in one sum, so that the sum fits 32 bits whatever the weights say */
#define WGL_NONE 0xFFFFu

enum { WGL_ARENA = 0, WGL_WEIGHTS = 1, WGL_STATE = 2 };
enum { WGL_RELU = 1, WGL_WIDE = 2, WGL_CAUSAL = 4 };
enum {
    WGL_LINEAR = 1, WGL_EMBED, WGL_EMBED_SUM, WGL_LUT, WGL_ADD, WGL_MUL, WGL_CONCAT, WGL_CONV2D, WGL_DWCONV2D,
    WGL_MAXPOOL2D, WGL_AVGPOOL2D, WGL_MATMUL, WGL_SOFTMAX, WGL_WSUM, WGL_ARGMAX, WGL_COPY, WGL_REQUANT
};

typedef struct {
    uint32_t d[4]; /* unused sides are 1 */
    uint32_t count, bytes, offset;
    uint8_t dtype, kind, ndim;
} wgl_tensor_t;

typedef struct {
    int32_t p[4];
    uint16_t in[4], out;
    uint8_t code, flags, n, shift, mult;
} wgl_op_t;

/* The file is read byte by byte: nothing in it is aligned. */
static inline uint16_t wgl_rd16(const uint8_t *p)
{
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
}

static inline uint32_t wgl_rd32(const uint8_t *p)
{
    return (uint32_t)wgl_rd16(p) | ((uint32_t)wgl_rd16(p + 2) << 16);
}

/* Where tensor or operation i starts in the file. */
static inline const uint8_t *wgl_tensor_at(const wgl_model_t *m, uint32_t i)
{
    uint32_t io = 2u * ((uint32_t)m->n_inputs + m->n_outputs);
    return m->file + WGL_HEADER_BYTES + io + WGL_TENSOR_BYTES * i;
}

static inline const uint8_t *wgl_operation_at(const wgl_model_t *m, uint32_t i)
{
    return wgl_tensor_at(m, m->n_tensors) + WGL_OPERATION_BYTES * i;
}

/* The tensor number of model input i (or output i - n_inputs). */
static inline uint16_t wgl_io(const wgl_model_t *m, uint32_t i)
{
    return wgl_rd16(m->file + WGL_HEADER_BYTES + 2u * i);
}

/* check.c. Both return 0 or a WGL_E_ reason. */
uint8_t wgl_read_tensor(const wgl_model_t *m, uint32_t i, wgl_tensor_t *t);
uint8_t wgl_read_operation(const wgl_model_t *m, uint32_t i, wgl_op_t *op);
uint8_t wgl_check(const wgl_model_t *m);

/* ops.c. Runs operation i of a checked model. */
uint8_t wgl_run_operation(const wgl_model_t *m, uint32_t i);

#endif
