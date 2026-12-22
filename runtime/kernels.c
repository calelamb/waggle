/* The portable kernels. Left out with -DWGL_EZ80. */
#include <string.h>

#include "kernels.h"

#ifndef WGL_EZ80

static int wgl_get_i4(const uint8_t *w, wgl_count_t i)
{
    unsigned byte = w[i >> 1];
    unsigned code = (i & 1) ? byte >> 4 : byte & 15u;
    return (int)(code ^ 8u) - 8;
}

static int wgl_get_t2(const uint8_t *w, wgl_count_t i)
{
    unsigned code = ((unsigned)w[i >> 2] >> (2 * (unsigned)(i & 3))) & 3u;
    return (int)(code ^ 2u) - 2;
}

wgl_sum_t wgl_dot_i8(const int8_t *x, const uint8_t *w, wgl_count_t first, wgl_count_t n)
{
    const int8_t *weights = (const int8_t *)w + first;
    wgl_sum_t sum = 0;
    wgl_count_t i;
    for (i = 0; i < n; i++)
        sum += x[i] * weights[i];
    return sum;
}

wgl_sum_t wgl_dot_i4(const int8_t *x, const uint8_t *w, wgl_count_t first, wgl_count_t n)
{
    wgl_sum_t sum = 0;
    wgl_count_t i;
    for (i = 0; i < n; i++)
        sum += x[i] * wgl_get_i4(w, first + i);
    return sum;
}

wgl_sum_t wgl_dot_t2(const int8_t *x, const uint8_t *w, wgl_count_t first, wgl_count_t n)
{
    wgl_sum_t sum = 0;
    wgl_count_t i;
    for (i = 0; i < n; i++)
        sum += x[i] * wgl_get_t2(w, first + i);
    return sum;
}

wgl_sum_t wgl_dot_step(const int8_t *x, wgl_count_t step, const uint8_t *w, uint8_t wtype, wgl_count_t first,
                       wgl_count_t n)
{
    wgl_sum_t sum = 0;
    wgl_count_t i;
    for (i = 0; i < n; i++) {
        wgl_count_t k = first + i;
        int weight = wtype == WGL_I4 ? wgl_get_i4(w, k)
                   : wtype == WGL_T2 ? wgl_get_t2(w, k)
                                     : ((const int8_t *)w)[k];
        sum += x[i * step] * weight;
    }
    return sum;
}

wgl_sum_t wgl_column_sum(const int8_t *x, wgl_count_t step, wgl_count_t n)
{
    wgl_sum_t sum = 0;
    wgl_count_t i;
    for (i = 0; i < n; i++)
        sum += x[i * step];
    return sum;
}

wgl_sum_t wgl_column_rows(const int8_t *column, const uint8_t *ids, wgl_count_t t, wgl_count_t d)
{
    wgl_sum_t sum = 0;
    wgl_count_t i;
    for (i = 0; i < t; i++)
        sum += column[ids[i] * d];
    return sum;
}

int32_t wgl_requant(wgl_sum_t a, const wgl_scale_t *s)
{
    int32_t v = a;
    if (v > WGL_SUM_LIMIT)
        v = WGL_SUM_LIMIT;
    if (v < -WGL_SUM_LIMIT)
        v = -WGL_SUM_LIMIT;
    v = v * s->mult + ((int32_t)1 << (s->shift - 1));
    /* >> of a negative number is up to the compiler; this always rounds down */
    v = v < 0 ? ~(~v >> s->shift) : v >> s->shift;
    return v < s->low ? s->low : v > s->high ? s->high : v;
}

void wgl_requant_row(uint8_t *out, const uint8_t *in, uint8_t in_type, wgl_count_t n, const wgl_scale_t *s)
{
    wgl_count_t i;
    for (i = 0; i < n; i++) {
        int32_t v;
        if (in_type == WGL_I16) {
            v = (int32_t)((uint32_t)in[2 * i] | ((uint32_t)in[2 * i + 1] << 8));
            v = v >= 32768L ? v - 65536L : v;
        } else {
            v = ((const int8_t *)in)[i];
        }
        wgl_put(out, i, wgl_requant((wgl_sum_t)v, s), s->wide);
    }
}

void wgl_copy(uint8_t *out, const uint8_t *in, wgl_count_t n)
{
    memmove(out, in, n);
}

void wgl_lut(int8_t *out, const int8_t *x, const int8_t *table, wgl_count_t n)
{
    wgl_count_t i;
    for (i = 0; i < n; i++)
        out[i] = table[x[i] + 128];
}

#else
typedef int wgl_kernels_are_elsewhere; /* C99 wants something in every file */
#endif
