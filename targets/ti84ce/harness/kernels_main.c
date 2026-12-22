/* Calls one kernel of runtime/kernels.h per case and keeps what it returned, for tests/test_ez80_kernels.py
 * (which describes the same formats; keep them in step). There is no TI code here.
 *
 *   cases    flash 0x100000: u32 count, then per case the header below, the x bytes and the w bytes
 *   results  RAM 0xD06000: u32 DONE (written last), 4 unused bytes, then per case 3 bytes (a sum or a number) or, for
 *            requant_row, the bytes it wrote
 */
#include <stdint.h>
#include <string.h>

#include "kernels.h"

#define CASES ((const uint8_t *)0x100000)
#define RESULTS ((uint8_t *)0xD06000)
#define RESULTS_BYTES 0xDFD8u
#define DONE 0x57474C44ul
#define FIELD_BYTES 17u     /* of the header Python packs: case_t up to the scale */
#define SCALE_BYTES 7u      /* and the wgl_scale_t after it; copied apart, so that padding does not matter */

enum { DOT_I8, DOT_I4, DOT_T2, DOT_STEP, REQUANT, REQUANT_ROW };

typedef struct {
    uint8_t kind, type;                        /* type: wtype of dot_step, in_type of requant_row */
    uint24_t step, first, n, x_bytes, w_bytes; /* requant: `first` is the sum */
    wgl_scale_t scale;
} case_t;

static uint24_t used = 8;   /* the mark, and 4 bytes the reader skips (main.c keeps its overhead there) */

static void put(const void *p, uint24_t n)
{
    memcpy(RESULTS + used, p, n);
    used += n;
}

static void run(const case_t *c, const uint8_t *x_bytes, const uint8_t *w)
{
    const int8_t *x = (const int8_t *)x_bytes;
    int24_t value = 0;
    if (c->kind == REQUANT_ROW) {
        wgl_requant_row(RESULTS + used, x_bytes, c->type, c->n, &c->scale);
        used += c->scale.wide ? 2u * c->n : c->n;
        return;
    }
    switch (c->kind) {
    case DOT_I8: value = wgl_dot_i8(x, w, c->first, c->n); break;
    case DOT_I4: value = wgl_dot_i4(x, w, c->first, c->n); break;
    case DOT_T2: value = wgl_dot_t2(x, w, c->first, c->n); break;
    case DOT_STEP: value = wgl_dot_step(x, c->step, w, c->type, c->first, c->n); break;
    case REQUANT: value = (int24_t)wgl_requant((wgl_sum_t)c->first, &c->scale); break;
    default: break;
    }
    put(&value, 3);
}

int main(void)
{
    const uint8_t *at = CASES;
    uint32_t count, i, done = DONE;
    memcpy(&count, at, 4);
    at += 4;
    for (i = 0; i < count; i++) {
        case_t c;
        memcpy(&c, at, FIELD_BYTES);
        memcpy(&c.scale, at + FIELD_BYTES, SCALE_BYTES);
        at += FIELD_BYTES + SCALE_BYTES;
        if (used + 3u > RESULTS_BYTES)
            return 1;       /* no DONE: the caller sent too much */
        run(&c, at, at + c.x_bytes);
        at += c.x_bytes + c.w_bytes;
    }
    memcpy(RESULTS, &done, 4);
    return 0;
}
