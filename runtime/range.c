/* The proof that no sum leaves 22 bits, whatever the inputs hold (DESIGN.md, section 10).
 * waggle/export/checks.py does the same with the same numbers. */
#include "wgl_internal.h"

/* |v| of a 4-bit code (two's complement, low nibble first in a byte) and of the two 2-bit codes of a nibble. */
static const uint8_t wgl_i4_size[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1 };
static const uint8_t wgl_t2_size[16] = { 0, 1, 2, 1, 1, 2, 3, 2, 2, 3, 4, 3, 1, 2, 3, 2 };

/* The sum of the sizes of the n numbers of one weight row. n is at most WGL_MAX_TERMS, so the sum is at most
 * 65535 * 128 = 8,388,480 and fits the 24 bits of wgl_count_t: no 32-bit arithmetic, which the eZ80 does in
 * software (LAB.md, W-023). Padding codes after the n-th number are not counted, as in checks.py. */
uint32_t wgl_row_size(const uint8_t *row, uint8_t dtype, uint32_t n)
{
    wgl_count_t total = 0, i, whole, left;
    if (n > WGL_MAX_TERMS)
        return UINT32_MAX; /* never fits; the shape checks keep this from happening */
    if (dtype == WGL_I4) {
        whole = (wgl_count_t)n >> 1;
        for (i = 0; i < whole; i++)
            total += (wgl_count_t)wgl_i4_size[row[i] & 15u] + wgl_i4_size[row[i] >> 4];
        if (n & 1u)
            total += wgl_i4_size[row[whole] & 15u];
    } else if (dtype == WGL_T2) {
        whole = (wgl_count_t)n >> 2;
        for (i = 0; i < whole; i++)
            total += (wgl_count_t)wgl_t2_size[row[i] & 15u] + wgl_t2_size[row[i] >> 4];
        left = (wgl_count_t)n & 3u;
        if (left > 0)
            total += left == 1 ? wgl_t2_size[row[whole] & 3u]
                   : left == 2 ? wgl_t2_size[row[whole] & 15u]
                               : (wgl_count_t)wgl_t2_size[row[whole] & 15u] + wgl_t2_size[(row[whole] >> 4) & 3u];
    } else {
        for (i = 0; i < (wgl_count_t)n; i++) {
            int8_t v = (int8_t)row[i];
            total += (wgl_count_t)(uint8_t)(v < 0 ? -v : v);
        }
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
