/* The operations. Everything here was checked by check.c: shapes fit and every place is inside its block. */
#include <string.h>

#include "wgl_internal.h"

typedef struct {
    wgl_op_t op;
    wgl_tensor_t t[4], y;
    const uint8_t *x[4];
    uint8_t *out;
    wgl_scale_t scale;
} wgl_call_t;

static const int8_t *wgl_i8(const uint8_t *p)
{
    return (const int8_t *)p;
}

/* Bytes of one weight row of n numbers: every row starts on a new byte. */
static uint32_t wgl_row_bytes(uint8_t dtype, uint32_t n)
{
    return dtype == WGL_I4 ? (n + 1) / 2 : dtype == WGL_T2 ? (n + 3) / 4 : n;
}

static wgl_sum_t wgl_dot(const int8_t *x, const uint8_t *w, uint8_t wtype, uint32_t first, uint32_t n)
{
    if (wtype == WGL_I4)
        return wgl_dot_i4(x, w, first, n);
    if (wtype == WGL_T2)
        return wgl_dot_t2(x, w, first, n);
    return wgl_dot_i8(x, w, first, n);
}

static wgl_sum_t wgl_bias(const wgl_call_t *c, uint32_t i)
{
    const uint8_t *p;
    int32_t v;
    if (c->op.n < 3)
        return 0;
    p = c->x[2] + 3 * i;
    v = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16));
    return (wgl_sum_t)(v >= 0x800000L ? v - 0x1000000L : v);
}

static void wgl_emit(const wgl_call_t *c, uint32_t i, wgl_sum_t sum)
{
    wgl_put(c->out, i, wgl_requant(sum, &c->scale), c->scale.wide);
}

static void wgl_linear(const wgl_call_t *c)
{
    const wgl_tensor_t *a = &c->t[0], *w = &c->t[1];
    uint32_t n = a->d[a->ndim - 1], rows = a->count / n, outputs = w->d[0];
    uint32_t stride = wgl_row_bytes(w->dtype, n), r, o;
    for (r = 0; r < rows; r++)
        for (o = 0; o < outputs; o++) {
            wgl_sum_t sum = wgl_dot(wgl_i8(c->x[0]) + r * n, c->x[1] + o * stride, w->dtype, 0, n);
            wgl_emit(c, r * outputs + o, (wgl_sum_t)(wgl_bias(c, o) + sum));
        }
}

static uint8_t wgl_embed(const wgl_call_t *c)
{
    uint32_t t = c->t[0].d[0], rows = c->t[1].d[0], d = c->t[1].d[1], i;
    const uint8_t *ids = c->x[0];
    for (i = 0; i < t; i++)
        if (ids[i] >= rows)
            return WGL_E_ID;
    if (c->op.code == WGL_EMBED)
        for (i = 0; i < t; i++)
            wgl_copy(c->out + i * d, c->x[1] + ids[i] * d, d);
    else
        for (i = 0; i < d; i++)
            wgl_emit(c, i, wgl_column_rows(wgl_i8(c->x[1]) + i, ids, t, d));
    return WGL_OK;
}

/* ADD has its two multipliers in the sum already, so what is left is to round, shift and clamp. */
static void wgl_add(const wgl_call_t *c)
{
    const int8_t *a = wgl_i8(c->x[0]), *b = wgl_i8(c->x[1]);
    wgl_scale_t s = c->scale;
    uint32_t i;
    s.mult = 1;
    for (i = 0; i < c->y.count; i++) {
        wgl_sum_t sum = (wgl_sum_t)(a[i] * c->op.mult + b[i] * (int)c->op.p[0]);
        wgl_put(c->out, i, wgl_requant(sum, &s), s.wide);
    }
}

static void wgl_mul(const wgl_call_t *c)
{
    const int8_t *a = wgl_i8(c->x[0]), *b = wgl_i8(c->x[1]);
    uint32_t i;
    for (i = 0; i < c->y.count; i++)
        wgl_emit(c, i, (wgl_sum_t)(a[i] * b[i]));
}

static void wgl_concat(const wgl_call_t *c)
{
    uint8_t last = (uint8_t)(c->y.ndim - 1), k;
    uint32_t rows = c->y.count / c->y.d[last], r;
    uint8_t *out = c->out;
    for (r = 0; r < rows; r++)
        for (k = 0; k < c->op.n; k++) {
            uint32_t n = c->t[k].d[last];
            wgl_copy(out, c->x[k] + r * n, n);
            out += n;
        }
}

/* One output of a convolution: only the part of the window that lies on the picture, the rest is 0. */
static wgl_sum_t wgl_window_sum(const wgl_call_t *c, int32_t top, int32_t left, uint32_t o)
{
    const wgl_tensor_t *a = &c->t[0], *w = &c->t[1];
    bool depthwise = c->op.code == WGL_DWCONV2D;
    int32_t height = (int32_t)a->d[0], width = (int32_t)a->d[1];
    int32_t kh = (int32_t)w->d[1], kw = (int32_t)w->d[2];
    int32_t x0 = left < 0 ? -left : 0, x1 = width - left < kw ? width - left : kw;
    int32_t y = top < 0 ? -top : 0, y1 = height - top < kh ? height - top : kh;
    uint32_t channels = a->d[2], deep = depthwise ? 1 : channels;
    const uint8_t *row = c->x[1] + o * wgl_row_bytes(w->dtype, (uint32_t)kh * (uint32_t)kw * deep);
    wgl_sum_t sum = 0;
    if (x1 <= x0)
        return 0;
    for (; y < y1; y++) {
        uint32_t at = ((uint32_t)(top + y) * (uint32_t)width + (uint32_t)(left + x0)) * channels;
        uint32_t first = ((uint32_t)y * (uint32_t)kw + (uint32_t)x0) * deep;
        uint32_t n = (uint32_t)(x1 - x0) * deep;
        if (depthwise)
            sum += wgl_dot_step(wgl_i8(c->x[0]) + at + o, channels, row, w->dtype, first, n);
        else
            sum += wgl_dot(wgl_i8(c->x[0]) + at, row, w->dtype, first, n);
    }
    return sum;
}

static void wgl_conv(const wgl_call_t *c)
{
    uint32_t i, j, o, outputs = c->y.d[2], at = 0;
    for (i = 0; i < c->y.d[0]; i++)
        for (j = 0; j < c->y.d[1]; j++) {
            int32_t top = (int32_t)i * c->op.p[0] - c->op.p[1];
            int32_t left = (int32_t)j * c->op.p[0] - c->op.p[1];
            for (o = 0; o < outputs; o++, at++)
                wgl_emit(c, at, (wgl_sum_t)(wgl_bias(c, o) + wgl_window_sum(c, top, left, o)));
        }
}

/* One output of a pooling: the window of one channel, starting at `p`. */
static void wgl_pool_one(const wgl_call_t *c, const int8_t *p, uint32_t at)
{
    uint32_t size = (uint32_t)c->op.p[0], channels = c->t[0].d[2], row = c->t[0].d[1] * channels, y, x;
    wgl_sum_t sum = 0;
    int8_t largest = p[0];
    if (c->op.code == WGL_AVGPOOL2D) {
        for (y = 0; y < size; y++)
            sum += wgl_column_sum(p + y * row, channels, size);
        wgl_emit(c, at, sum);
        return;
    }
    for (y = 0; y < size; y++)
        for (x = 0; x < size; x++)
            if (p[y * row + x * channels] > largest)
                largest = p[y * row + x * channels];
    c->out[at] = (uint8_t)largest;
}

static void wgl_pool(const wgl_call_t *c)
{
    uint32_t stride = (uint32_t)c->op.p[1], width = c->t[0].d[1], channels = c->t[0].d[2];
    uint32_t i, j, k, at = 0;
    for (i = 0; i < c->y.d[0]; i++)
        for (j = 0; j < c->y.d[1]; j++) {
            const int8_t *corner = wgl_i8(c->x[0]) + (i * stride * width + j * stride) * channels;
            for (k = 0; k < channels; k++, at++)
                wgl_pool_one(c, corner + k, at);
        }
}

static void wgl_matmul(const wgl_call_t *c)
{
    uint32_t m = c->t[0].d[0], k = c->t[0].d[1], n = c->t[1].d[0], i, j;
    for (i = 0; i < m; i++)
        for (j = 0; j < n; j++)
            wgl_emit(c, i * n + j, wgl_dot_i8(wgl_i8(c->x[0]) + i * k, c->x[1] + j * k, 0, k));
}

static void wgl_wsum(const wgl_call_t *c)
{
    uint32_t m = c->t[0].d[0], n = c->t[0].d[1], d = c->t[1].d[1], i, j;
    for (i = 0; i < m; i++)
        for (j = 0; j < d; j++)
            wgl_emit(c, i * d + j, wgl_dot_step(wgl_i8(c->x[1]) + j, d, c->x[0] + i * n, WGL_I8, 0, n));
}

static void wgl_softmax_row(const int8_t *x, const uint8_t *table, int8_t *out, uint32_t n)
{
    int top = x[0];
    uint32_t total = 0, i;
    for (i = 1; i < n; i++)
        if (x[i] > top)
            top = x[i];
    /* top - x is at most 255, the last place of the table */
    for (i = 0; i < n; i++)
        total += table[top - x[i]];
    for (i = 0; i < n; i++)
        out[i] = total == 0 ? 0 : (int8_t)(((uint32_t)table[top - x[i]] * 127 + total / 2) / total);
}

static void wgl_softmax(const wgl_call_t *c)
{
    uint32_t n = c->t[0].d[c->t[0].ndim - 1], rows = c->t[0].count / n, r;
    for (r = 0; r < rows; r++) {
        uint32_t counted = (c->op.flags & WGL_CAUSAL) && r + 1 < n ? r + 1 : n;
        int8_t *out = (int8_t *)c->out + r * n;
        wgl_softmax_row(wgl_i8(c->x[0]) + r * n, c->x[1], out, counted);
        memset(out + counted, 0, n - counted);
    }
}

static int32_t wgl_value(const uint8_t *p, uint8_t dtype, uint32_t i)
{
    int32_t v;
    if (dtype == WGL_I8)
        return wgl_i8(p)[i];
    v = wgl_rd16(p + 2 * i);
    return v >= 32768L ? v - 65536L : v;
}

static void wgl_argmax(const wgl_call_t *c)
{
    uint32_t n = c->t[0].d[c->t[0].ndim - 1], rows = c->t[0].count / n, r, i;
    for (r = 0; r < rows; r++) {
        uint32_t best = 0;
        for (i = 1; i < n; i++)
            if (wgl_value(c->x[0], c->t[0].dtype, r * n + i) > wgl_value(c->x[0], c->t[0].dtype, r * n + best))
                best = i;
        c->out[r] = (uint8_t)best;
    }
}

static uint8_t wgl_dispatch(const wgl_call_t *c)
{
    switch (c->op.code) {
    case WGL_LINEAR: wgl_linear(c); break;
    case WGL_EMBED:
    case WGL_EMBED_SUM: return wgl_embed(c);
    case WGL_LUT: wgl_lut((int8_t *)c->out, wgl_i8(c->x[0]), wgl_i8(c->x[1]), c->y.count); break;
    case WGL_ADD: wgl_add(c); break;
    case WGL_MUL: wgl_mul(c); break;
    case WGL_CONCAT: wgl_concat(c); break;
    case WGL_CONV2D:
    case WGL_DWCONV2D: wgl_conv(c); break;
    case WGL_MAXPOOL2D:
    case WGL_AVGPOOL2D: wgl_pool(c); break;
    case WGL_MATMUL: wgl_matmul(c); break;
    case WGL_SOFTMAX: wgl_softmax(c); break;
    case WGL_WSUM: wgl_wsum(c); break;
    case WGL_ARGMAX: wgl_argmax(c); break;
    case WGL_COPY: wgl_copy(c->out, c->x[0], c->y.bytes); break;
    default: wgl_requant_row(c->out, c->x[0], c->t[0].dtype, c->y.count, &c->scale); break;
    }
    return WGL_OK;
}

uint8_t wgl_run_operation(const wgl_model_t *m, uint32_t i)
{
    wgl_call_t c;
    uint8_t k;
    (void)wgl_read_operation(m, i, &c.op);
    for (k = 0; k < c.op.n; k++) {
        (void)wgl_read_tensor(m, c.op.in[k], &c.t[k]);
        if (c.t[k].kind == WGL_WEIGHTS)
            c.x[k] = m->file + m->weights_start + c.t[k].offset;
        else
            c.x[k] = m->memory + (c.t[k].kind == WGL_STATE ? m->arena_size : 0) + c.t[k].offset;
    }
    (void)wgl_read_tensor(m, c.op.out, &c.y);
    c.out = m->memory + (c.y.kind == WGL_STATE ? m->arena_size : 0) + c.y.offset;
    c.scale.wide = (c.op.flags & WGL_WIDE) != 0;
    c.scale.high = c.scale.wide ? 32767 : 127;
    c.scale.low = (c.op.flags & WGL_RELU) ? 0 : (int16_t)-c.scale.high;
    c.scale.mult = c.op.mult;
    c.scale.shift = c.op.shift;
    return wgl_dispatch(&c);
}
