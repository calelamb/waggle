/* Shared by the .c files of the runtime. Not part of the interface. */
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
#define WGL_RECORD_BYTES 12u
#define WGL_MAX_LEARN 8u
/* The learn memory starts with steps, skipped and receipt, four bytes each. */
#define WGL_LEARN_SKIPPED 4u
#define WGL_LEARN_RECEIPT 8u
#define WGL_LEARN_HEAD 12u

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

typedef struct {
    uint16_t op, table, zero;
    uint8_t w_mult, w_shift, b_mult, b_shift, back_mult, back_shift;
} wgl_record_t;

/* The file is read byte by byte: nothing in it is aligned. */
static inline uint16_t wgl_rd16(const uint8_t *p)
{
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
}

static inline uint32_t wgl_rd32(const uint8_t *p)
{
    return (uint32_t)wgl_rd16(p) | ((uint32_t)wgl_rd16(p + 2) << 16);
}

/* A signed number of three bytes. */
static inline int32_t wgl_rd24s(const uint8_t *p)
{
    int32_t v = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16));
    return v >= 0x800000L ? v - 0x1000000L : v;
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

static inline int32_t wgl_rd16s(const uint8_t *p)
{
    int32_t v = wgl_rd16(p);
    return v >= 32768L ? v - 65536L : v;
}

/* Logit j of the last trainable layer: I16 if the operation is WIDE, else I8. */
static inline int32_t wgl_logit(const uint8_t *z, bool wide, uint32_t j)
{
    return wide ? wgl_rd16s(z + 2 * j) : (int8_t)z[j];
}

/* Learn record k; the records follow the operations. */
static inline void wgl_read_record(const wgl_model_t *m, uint32_t k, wgl_record_t *r)
{
    const uint8_t *p = wgl_operation_at(m, m->n_ops) + WGL_RECORD_BYTES * k;
    r->op = wgl_rd16(p);
    r->table = wgl_rd16(p + 2);
    r->w_mult = p[4];
    r->w_shift = p[5];
    r->b_mult = p[6];
    r->b_shift = p[7];
    r->back_mult = p[8];
    r->back_shift = p[9];
    r->zero = wgl_rd16(p + 10);
}

/* waggle.c. The CRC-32 of zlib, going on from `crc` (0 at the start). */
uint32_t wgl_crc32_update(uint32_t crc, const uint8_t *p, uint32_t n);

/* check.c. Both return 0 or a WGL_E_ reason. */
uint8_t wgl_read_tensor(const wgl_model_t *m, uint32_t i, wgl_tensor_t *t);
uint8_t wgl_read_operation(const wgl_model_t *m, uint32_t i, wgl_op_t *op);
uint8_t wgl_check(const wgl_model_t *m);

/* Where the bytes of a tensor of a checked and started model are. */
static inline const uint8_t *wgl_data(const wgl_model_t *m, uint16_t index)
{
    wgl_tensor_t t;
    (void)wgl_read_tensor(m, index, &t);
    if (t.kind == WGL_WEIGHTS)
        return m->file + m->weights_start + t.offset;
    return m->memory + (t.kind == WGL_STATE ? m->arena_size : 0) + t.offset;
}

/* range.c. The bounds of DESIGN.md, section 10. */
uint32_t wgl_row_size(const uint8_t *row, uint8_t dtype, uint32_t n);
bool wgl_row_fits(uint32_t size, int32_t bias);
bool wgl_range_ok(const wgl_model_t *m, const wgl_op_t *op, const wgl_tensor_t *x);

/* learn_check.c. 0 or WGL_E_LEARN. */
uint8_t wgl_check_learn(const wgl_model_t *m);

/* learn.c. True if operation i is trainable and learning is on: then w and b are in the learn memory. */
bool wgl_learned(const wgl_model_t *m, uint32_t i, const uint8_t **w, const uint8_t **b);

/* ops.c. Runs operation i of a checked model. */
uint8_t wgl_run_operation(const wgl_model_t *m, uint32_t i);

#endif
