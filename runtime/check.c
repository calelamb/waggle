/* Everything that is checked before a model may run. waggle/export/checks.py does the same, in the same order. */
#include <string.h>

#include "wgl_internal.h"

static uint32_t wgl_packed_bytes(uint8_t dtype, uint8_t ndim, uint32_t rows, uint32_t count)
{
    uint32_t per = dtype == WGL_I4 ? 2u : 4u;
    if (ndim == 1)
        rows = 1;
    return rows * ((count / rows + per - 1) / per);
}

uint8_t wgl_read_tensor(const wgl_model_t *m, uint32_t i, wgl_tensor_t *t)
{
    static const uint8_t item[6] = { 1, 2, 3, 1, 1, 1 };
    const uint8_t *p = wgl_tensor_at(m, i);
    uint32_t count = 1;
    uint8_t k;
    t->dtype = p[0];
    t->kind = p[1];
    t->ndim = p[2];
    t->offset = wgl_rd32(p + 12);
    if (t->dtype > WGL_T2 || t->kind > WGL_STATE || t->ndim < 1 || t->ndim > 4 || p[3] != 0)
        return WGL_E_TENSOR;
    for (k = 0; k < 4; k++) {
        t->d[k] = wgl_rd16(p + 4 + 2 * k);
        if (k >= t->ndim ? t->d[k] != 1 : t->d[k] == 0)
            return WGL_E_TENSOR;
        /* Below these limits count * d stays under 4 * WGL_MAX_BYTES, so the slow 32-bit division
         * (a library call on the eZ80, run for every tensor of every operation) can be skipped. */
        if ((count >= 4096u || t->d[k] >= 16384u) && count > 4 * WGL_MAX_BYTES / t->d[k])
            return WGL_E_TENSOR;
        count *= t->d[k];
    }
    t->count = count;
    /* count is at most 2^26, so three bytes each still fit in 32 bits */
    t->bytes = t->dtype >= WGL_I4 ? wgl_packed_bytes(t->dtype, t->ndim, t->d[0], count) : count * item[t->dtype];
    return t->bytes > WGL_MAX_BYTES ? WGL_E_TENSOR : WGL_OK;
}

uint8_t wgl_read_operation(const wgl_model_t *m, uint32_t i, wgl_op_t *op)
{
    const uint8_t *p = wgl_operation_at(m, i);
    uint8_t k;
    op->code = p[0];
    op->flags = p[1];
    op->n = p[2];
    op->shift = p[3];
    op->out = wgl_rd16(p + 12);
    op->mult = p[14];
    if (op->code < WGL_LINEAR || op->code > WGL_REQUANT || op->n > 4 || p[15] != 0)
        return WGL_E_OPERATION;
    for (k = 0; k < 4; k++) {
        int32_t v = wgl_rd16(p + 16 + 2 * k);
        op->p[k] = v >= 32768L ? v - 65536L : v;
        op->in[k] = wgl_rd16(p + 4 + 2 * k);
        if ((op->in[k] == WGL_NONE) != (k >= op->n))
            return WGL_E_OPERATION;
    }
    return WGL_OK;
}

static bool wgl_requants(uint8_t code)
{
    return code != WGL_EMBED && code != WGL_LUT && code != WGL_CONCAT && code != WGL_MAXPOOL2D
        && code != WGL_SOFTMAX && code != WGL_ARGMAX && code != WGL_COPY;
}

/* Flags, mult, shift and params: only what the operation uses may be set. */
static bool wgl_settings_ok(const wgl_op_t *op)
{
    int32_t p0 = op->p[0], p1 = op->p[1];
    if (wgl_requants(op->code)) {
        if (op->flags != 0 && op->flags != WGL_RELU && op->flags != WGL_WIDE)
            return false;
        if (op->mult < 1 || op->shift < 1 || op->shift > 30)
            return false;
    } else {
        if (op->flags != 0 && !(op->code == WGL_SOFTMAX && op->flags == WGL_CAUSAL))
            return false;
        if (op->mult != 0 || op->shift != 0)
            return false;
    }
    if (op->p[2] != 0 || op->p[3] != 0)
        return false;
    if (op->code == WGL_ADD)
        return p0 >= 0 && p0 <= 255 && p1 == 0;
    if (op->code == WGL_CONV2D || op->code == WGL_DWCONV2D)
        return p0 >= 1 && p1 >= 0;
    if (op->code == WGL_MAXPOOL2D || op->code == WGL_AVGPOOL2D)
        return p0 >= 1 && p1 >= 1;
    return p0 == 0 && p1 == 0;
}

/* y has this dtype and exactly these sides. */
static bool wgl_is_shape(const wgl_tensor_t *y, uint8_t dtype, uint8_t ndim, uint32_t a, uint32_t b, uint32_t c)
{
    return y->dtype == dtype && y->ndim == ndim && y->d[0] == a && y->d[1] == b && y->d[2] == c && y->d[3] == 1;
}

/* y has this dtype and the sides of a. */
static bool wgl_like(const wgl_tensor_t *y, uint8_t dtype, const wgl_tensor_t *a)
{
    return y->dtype == dtype && y->ndim == a->ndim && memcmp(y->d, a->d, sizeof y->d) == 0;
}

static bool wgl_weights_ok(const wgl_tensor_t *w, uint8_t ndim)
{
    return (w->dtype == WGL_I8 || w->dtype == WGL_I4 || w->dtype == WGL_T2) && w->ndim == ndim;
}

static bool wgl_bias_ok(const wgl_op_t *op, const wgl_tensor_t *x, uint32_t outputs)
{
    return op->n < 3 || wgl_is_shape(&x[2], WGL_I24, 1, outputs, 1, 1);
}

static bool wgl_linear_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y, uint8_t out)
{
    const wgl_tensor_t *a = &x[0], *w = &x[1];
    if (a->dtype != WGL_I8 || a->ndim > 2 || !wgl_weights_ok(w, 2) || w->d[1] != a->d[a->ndim - 1])
        return false;
    if (!wgl_bias_ok(op, x, w->d[0]))
        return false;
    return a->ndim == 1 ? wgl_is_shape(y, out, 1, w->d[0], 1, 1) : wgl_is_shape(y, out, 2, a->d[0], w->d[0], 1);
}

static bool wgl_embed_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y, uint8_t out)
{
    const wgl_tensor_t *ids = &x[0], *table = &x[1];
    if (ids->dtype != WGL_U8 || ids->ndim != 1 || table->dtype != WGL_I8 || table->ndim != 2)
        return false;
    if (op->code == WGL_EMBED)
        return wgl_is_shape(y, WGL_I8, 2, ids->d[0], table->d[1], 1);
    return wgl_is_shape(y, out, 1, table->d[1], 1, 1);
}

static bool wgl_elementwise_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y, uint8_t out)
{
    const wgl_tensor_t *a = &x[0];
    switch (op->code) {
    case WGL_LUT:
        return a->dtype == WGL_I8 && wgl_is_shape(&x[1], WGL_I8, 1, 256, 1, 1) && wgl_like(y, WGL_I8, a);
    case WGL_ADD:
    case WGL_MUL:
        return a->dtype == WGL_I8 && wgl_like(&x[1], WGL_I8, a) && wgl_like(y, out, a);
    case WGL_REQUANT:
        return (a->dtype == WGL_I8 || a->dtype == WGL_I16) && wgl_like(y, out, a);
    default: /* COPY */
        if (y->dtype != a->dtype || y->count != a->count)
            return false;
        return a->dtype < WGL_I4 || wgl_like(y, a->dtype, a);
    }
}

static bool wgl_concat_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y)
{
    wgl_tensor_t want = x[0];
    uint8_t last = (uint8_t)(x[0].ndim - 1), k, side;
    uint32_t total = 0;
    for (k = 0; k < op->n; k++) {
        if (x[k].dtype != WGL_I8 || x[k].ndim != x[0].ndim)
            return false;
        for (side = 0; side < last; side++)
            if (x[k].d[side] != x[0].d[side])
                return false;
        total += x[k].d[last];
    }
    want.d[last] = total;
    return wgl_like(y, WGL_I8, &want);
}

/* How many places a window has along one side; 0 if it doesn't fit at all. */
static uint32_t wgl_window(uint32_t size, uint32_t kernel, int32_t stride, int32_t pad)
{
    int32_t room = (int32_t)size + 2 * pad - (int32_t)kernel;
    return room < 0 ? 0 : (uint32_t)(room / stride) + 1;
}

static bool wgl_conv_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y, uint8_t out)
{
    const wgl_tensor_t *a = &x[0], *w = &x[1];
    bool depthwise = op->code == WGL_DWCONV2D;
    uint32_t kh = w->d[1], kw = w->d[2], deep = depthwise ? 1 : a->d[2];
    uint32_t rows, columns;
    if (a->dtype != WGL_I8 || a->ndim != 3 || !wgl_weights_ok(w, depthwise ? 3 : 4))
        return false;
    if ((depthwise ? w->d[0] : w->d[3]) != a->d[2])
        return false;
    /* in two steps: the product of all three sides could leave 32 bits */
    if (kh > WGL_MAX_TERMS / kw || kh * kw > WGL_MAX_TERMS / deep)
        return false;
    rows = wgl_window(a->d[0], kh, op->p[0], op->p[1]);
    columns = wgl_window(a->d[1], kw, op->p[0], op->p[1]);
    return wgl_bias_ok(op, x, w->d[0]) && wgl_is_shape(y, out, 3, rows, columns, w->d[0]);
}

static bool wgl_pool_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y, uint8_t out)
{
    const wgl_tensor_t *a = &x[0];
    uint32_t size = (uint32_t)op->p[0];
    if (a->dtype != WGL_I8 || a->ndim != 3)
        return false;
    if (op->code == WGL_AVGPOOL2D && size > WGL_MAX_TERMS / size)
        return false;
    return wgl_is_shape(y, op->code == WGL_MAXPOOL2D ? WGL_I8 : out, 3, wgl_window(a->d[0], size, op->p[1], 0),
                        wgl_window(a->d[1], size, op->p[1], 0), a->d[2]);
}

static bool wgl_products_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y, uint8_t out)
{
    const wgl_tensor_t *a = &x[0], *b = &x[1];
    if (a->dtype != WGL_I8 || a->ndim != 2 || b->dtype != WGL_I8 || b->ndim != 2)
        return false;
    if (op->code == WGL_MATMUL)
        return a->d[1] == b->d[1] && wgl_is_shape(y, out, 2, a->d[0], b->d[0], 1);
    return a->d[1] == b->d[0] && wgl_is_shape(y, out, 2, a->d[0], b->d[1], 1);
}

static bool wgl_choice_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y)
{
    const wgl_tensor_t *a = &x[0];
    if (op->code == WGL_SOFTMAX)
        return a->dtype == WGL_I8 && a->ndim <= 2 && wgl_is_shape(&x[1], WGL_U8, 1, 256, 1, 1)
            && wgl_like(y, WGL_I8, a);
    if ((a->dtype != WGL_I8 && a->dtype != WGL_I16) || a->ndim > 2 || a->d[a->ndim - 1] > 256)
        return false;
    return wgl_is_shape(y, WGL_U8, 1, a->ndim == 2 ? a->d[0] : 1, 1, 1);
}

static bool wgl_shapes_ok(const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *y)
{
    uint8_t out = (op->flags & WGL_WIDE) ? WGL_I16 : WGL_I8;
    switch (op->code) {
    case WGL_LINEAR:
        return wgl_linear_ok(op, x, y, out);
    case WGL_EMBED:
    case WGL_EMBED_SUM:
        return wgl_embed_ok(op, x, y, out);
    case WGL_CONCAT:
        return wgl_concat_ok(op, x, y);
    case WGL_CONV2D:
    case WGL_DWCONV2D:
        return wgl_conv_ok(op, x, y, out);
    case WGL_MAXPOOL2D:
    case WGL_AVGPOOL2D:
        return wgl_pool_ok(op, x, y, out);
    case WGL_MATMUL:
    case WGL_WSUM:
        return wgl_products_ok(op, x, y, out);
    case WGL_SOFTMAX:
    case WGL_ARGMAX:
        return wgl_choice_ok(op, x, y);
    default:
        return wgl_elementwise_ok(op, x, y, out);
    }
}

/* True if this input and the output share memory in a way the kernel can't handle. */
static bool wgl_overlaps(const wgl_op_t *op, uint8_t position, const wgl_tensor_t *a, const wgl_tensor_t *y)
{
    bool in_place, is_data, narrower;
    if (a->kind != y->kind || a->offset + a->bytes <= y->offset || y->offset + y->bytes <= a->offset)
        return false;
    in_place = op->code == WGL_LUT || op->code == WGL_REQUANT || op->code == WGL_ADD || op->code == WGL_MUL
        || op->code == WGL_COPY;
    is_data = op->code != WGL_LUT || position == 0;
    narrower = y->dtype != WGL_I16 || a->dtype == WGL_I16;
    return !(in_place && is_data && a->offset == y->offset && narrower);
}

static uint8_t wgl_check_operation(const wgl_model_t *m, uint32_t i)
{
    static const uint8_t least[18] = { 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 1, 1, 1 };
    static const uint8_t most[18] = { 0, 3, 2, 2, 2, 2, 2, 4, 3, 3, 1, 1, 2, 2, 2, 1, 1, 1 };
    wgl_op_t op;
    wgl_tensor_t x[4], y;
    uint8_t k;
    if (wgl_read_operation(m, i, &op) != WGL_OK || op.n < least[op.code] || op.n > most[op.code])
        return WGL_E_OPERATION;
    for (k = 0; k < op.n; k++)
        if (op.in[k] >= m->n_tensors)
            return WGL_E_OPERATION;
    if (op.out >= m->n_tensors || !wgl_settings_ok(&op))
        return WGL_E_OPERATION;
    for (k = 0; k < op.n; k++)
        (void)wgl_read_tensor(m, op.in[k], &x[k]);
    (void)wgl_read_tensor(m, op.out, &y);
    if (y.kind == WGL_WEIGHTS)
        return WGL_E_OPERATION;
    if (!wgl_shapes_ok(&op, x, &y))
        return WGL_E_SHAPE;
    for (k = 0; k < op.n; k++)
        if (wgl_overlaps(&op, k, &x[k], &y))
            return WGL_E_OVERLAP;
    return wgl_range_ok(m, &op, x) ? WGL_OK : WGL_E_RANGE;
}

/* Every tensor lies inside its block. */
static uint8_t wgl_check_blocks(const wgl_model_t *m)
{
    wgl_tensor_t t;
    uint32_t i, block;
    for (i = 0; i < m->n_tensors; i++) {
        (void)wgl_read_tensor(m, i, &t);
        block = t.kind == WGL_ARENA ? m->arena_size : t.kind == WGL_STATE ? m->state_size : m->size - m->weights_start;
        if (t.bytes > block || t.offset > block - t.bytes)
            return WGL_E_TENSOR;
    }
    return WGL_OK;
}

static uint8_t wgl_check_io(const wgl_model_t *m)
{
    wgl_tensor_t t;
    uint32_t i;
    for (i = 0; i < (uint32_t)m->n_inputs + m->n_outputs; i++) {
        uint16_t index = wgl_io(m, i);
        if (index >= m->n_tensors)
            return WGL_E_IO;
        (void)wgl_read_tensor(m, index, &t);
        if (i < m->n_inputs ? t.kind != WGL_ARENA : t.kind == WGL_WEIGHTS)
            return WGL_E_IO;
    }
    return WGL_OK;
}

uint8_t wgl_check(const wgl_model_t *m)
{
    wgl_tensor_t t;
    wgl_op_t op;
    uint32_t i;
    uint8_t reason;
    for (i = 0; i < m->n_tensors; i++)
        if (wgl_read_tensor(m, i, &t) != WGL_OK)
            return WGL_E_TENSOR;
    for (i = 0; i < m->n_ops; i++)
        if (wgl_read_operation(m, i, &op) != WGL_OK)
            return WGL_E_OPERATION;
    if (m->arena_size > WGL_MAX_BYTES || m->state_size > WGL_MAX_BYTES)
        return WGL_E_HEADER;
    reason = wgl_check_blocks(m);
    if (reason == WGL_OK)
        reason = wgl_check_io(m);
    for (i = 0; reason == WGL_OK && i < m->n_ops; i++)
        reason = wgl_check_operation(m, i);
    return reason == WGL_OK ? wgl_check_learn(m) : reason;
}
