/* The proof that no sum leaves 22 bits, whatever the inputs hold (DESIGN.md, section 10).
 * waggle/export/checks.py does the same with the same numbers. */
#include "wgl_internal.h"

/* The sum of the sizes of the n numbers of one weight row. At most 65535 numbers of size 128. */
uint32_t wgl_row_size(const uint8_t *row, uint8_t dtype, uint32_t n)
{
    uint32_t total = 0, i;
    for (i = 0; i < n; i++) {
        int32_t v;
        if (dtype == WGL_I4) {
            uint8_t code = (uint8_t)((i & 1u) ? row[i >> 1] >> 4 : row[i >> 1] & 15u);
            v = (int32_t)(code ^ 8u) - 8;
        } else if (dtype == WGL_T2) {
            uint8_t code = (uint8_t)((row[i >> 2] >> (2u * (i & 3u))) & 3u);
            v = (int32_t)(code ^ 2u) - 2;
        } else {
            v = (int8_t)row[i];
        }
        total += (uint32_t)(v < 0 ? -v : v);
    }
    return total;
}

/* |bias| + 128 * size stays within the limit: 128 because a caller may write -128 into an activation. */
bool wgl_row_fits(uint32_t size, int32_t bias)
{
    uint32_t magnitude = (uint32_t)(bias < 0 ? -bias : bias);
    return magnitude <= (uint32_t)WGL_SUM_LIMIT && size <= ((uint32_t)WGL_SUM_LIMIT - magnitude) / 128u;
}

/* LINEAR, CONV2D and DWCONV2D: one row of weights and one bias for every output. */
static bool wgl_weighted_fits(const wgl_model_t *m, const wgl_op_t *op, const wgl_tensor_t *x)
{
    const wgl_tensor_t *w = &x[1];
    uint32_t rows = w->d[0], n = w->count / rows, o;
    uint32_t stride = w->dtype == WGL_I4 ? (n + 1) / 2 : w->dtype == WGL_T2 ? (n + 3) / 4 : n;
    const uint8_t *weights = m->file + m->weights_start + w->offset;
    /* only what is in the file can be proved */
    if (w->kind != WGL_WEIGHTS || (op->n > 2 && x[2].kind != WGL_WEIGHTS))
        return false;
    for (o = 0; o < rows; o++) {
        int32_t bias = op->n > 2 ? wgl_rd24s(m->file + m->weights_start + x[2].offset + 3 * o) : 0;
        if (!wgl_row_fits(wgl_row_size(weights + o * stride, w->dtype, n), bias))
            return false;
    }
    return true;
}

/* t rows of one table are added: t times the largest number in the table. */
static bool wgl_embed_sum_fits(const wgl_model_t *m, const wgl_tensor_t *x)
{
    const wgl_tensor_t *table = &x[1];
    const uint8_t *p = m->file + m->weights_start + table->offset;
    uint32_t largest = 0, i;
    if (table->kind != WGL_WEIGHTS)
        return false;
    for (i = 0; i < table->count; i++) {
        uint32_t size = wgl_row_size(p + i, WGL_I8, 1);
        if (size > largest)
            largest = size;
    }
    return largest == 0 || x[0].d[0] <= (uint32_t)WGL_SUM_LIMIT / largest;
}

/* The operation's shapes are already checked. */
bool wgl_range_ok(const wgl_model_t *m, const wgl_op_t *op, const wgl_tensor_t *x)
{
    uint32_t side = (uint32_t)op->p[0];
    switch (op->code) {
    case WGL_LINEAR:
    case WGL_CONV2D:
    case WGL_DWCONV2D:
        return wgl_weighted_fits(m, op, x);
    case WGL_EMBED_SUM:
        return wgl_embed_sum_fits(m, x);
    case WGL_AVGPOOL2D:
        return side * side <= (uint32_t)WGL_SUM_LIMIT / 128u;
    case WGL_MATMUL:
    case WGL_WSUM:
        return x[0].d[1] <= (uint32_t)WGL_SUM_LIMIT / (128u * 128u);
    default: /* nothing else adds up more than a few numbers */
        return true;
    }
}
