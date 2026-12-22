/* Waggle kernels: the inner loops.
 *
 * kernels.c has them in portable C. Compiled with -DWGL_EZ80 that C is left out and somebody else
 * (eZ80 assembly) provides the functions below. Both have to give the same bytes.
 *
 * I8 data is read as int8_t. Weight pointers are uint8_t: the start of one packed row (or of one I8 row),
 * and `first` counts numbers, not bytes, from there. No alignment is promised for any pointer.
 */
#ifndef WGL_KERNELS_H
#define WGL_KERNELS_H

#include <stdint.h>

#if defined(WGL_EZ80) && !defined(WGL_SUM24)
#define WGL_SUM24
#endif

#ifdef WGL_SUM24
typedef int24_t wgl_sum_t;      /* a sum of products; the exporter proves it stays within 22 bits */
typedef uint24_t wgl_count_t;
#else
typedef int32_t wgl_sum_t;
typedef uint32_t wgl_count_t;
#endif

#define WGL_SUM_LIMIT 4194303L  /* 2^22 - 1: larger sums are cut off before scaling, so 32 bits are enough */

enum { WGL_I8 = 0, WGL_I16 = 1, WGL_I24 = 2, WGL_U8 = 3, WGL_I4 = 4, WGL_T2 = 5 };

/* The way back from a sum: (a * mult + half) >> shift, clamped to low..high. wide: the result has two bytes. */
typedef struct {
    int16_t low, high;
    uint8_t mult, shift, wide;
} wgl_scale_t;

/* Sum of x[i] * w[first + i] for i < n, with I8 weights. */
wgl_sum_t wgl_dot_i8(const int8_t *x, const uint8_t *w, wgl_count_t first, wgl_count_t n);
/* The same with I4 weights: two in a byte, the low half first. */
wgl_sum_t wgl_dot_i4(const int8_t *x, const uint8_t *w, wgl_count_t first, wgl_count_t n);
/* The same with T2 weights: four in a byte, the lowest bits first, two's complement (3 is -1). */
wgl_sum_t wgl_dot_t2(const int8_t *x, const uint8_t *w, wgl_count_t first, wgl_count_t n);
/* Sum of x[i * step] * w[first + i] for i < n; wtype is WGL_I8, WGL_I4 or WGL_T2 (depthwise, weighted sum). */
wgl_sum_t wgl_dot_step(const int8_t *x, wgl_count_t step, const uint8_t *w, uint8_t wtype, wgl_count_t first,
                       wgl_count_t n);
/* Sum of x[i * step] for i < n: one channel of one pooling window row. */
wgl_sum_t wgl_column_sum(const int8_t *x, wgl_count_t step, wgl_count_t n);
/* Sum of column[ids[i] * d] for i < t: one column of the rows an embedding picks. The caller checked the ids. */
wgl_sum_t wgl_column_rows(const int8_t *column, const uint8_t *ids, wgl_count_t t, wgl_count_t d);
/* One sum back to 8 or 16 bits. */
int32_t wgl_requant(wgl_sum_t a, const wgl_scale_t *s);
/* out[i] = requant(in[i]) for i < n; in is I8 or I16 (in_type), out I8 or I16. out may be in if not wider. */
void wgl_requant_row(uint8_t *out, const uint8_t *in, uint8_t in_type, wgl_count_t n, const wgl_scale_t *s);
/* n bytes; out and in may be the same place. */
void wgl_copy(uint8_t *out, const uint8_t *in, wgl_count_t n);
/* out[i] = table[x[i] + 128] for i < n; out may be x. */
void wgl_lut(int8_t *out, const int8_t *x, const int8_t *table, wgl_count_t n);

/* Stores result number i, low byte first. */
static inline void wgl_put(uint8_t *out, uint32_t i, int32_t v, uint8_t wide)
{
    if (wide) {
        out[2 * i] = (uint8_t)v;
        out[2 * i + 1] = (uint8_t)((uint32_t)v >> 8);
    } else {
        out[i] = (uint8_t)v;
    }
}

#endif
