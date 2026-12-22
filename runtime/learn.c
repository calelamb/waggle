/* Learning on the device (DESIGN.md, section 11). waggle/learn.py does the same, number for number.
 *
 * `int` has 24 bits on the eZ80, so every product that can pass 16 bits is made in int32_t.
 *
 * The learn memory: steps u32, skipped u32, receipt u32, then for each record W i8[out, n], M i16[out, n],
 * B i24[out] and G i8[out]. Low byte first, nothing aligned. */
#include <stddef.h>
#include <string.h>

#include "wgl_internal.h"

#define WGL_MASTER_LIMIT 32639L
#define WGL_MASTER_LIMIT24 ((wgl_sum_t)32639)
#define WGL_BIAS_LIMIT 8388607L

/* One record with its operation and its places in the learn memory. */
typedef struct {
    wgl_record_t r;
    wgl_op_t op;
    uint8_t *w, *mw, *b, *g;
    uint32_t n, out;
} wgl_layer_t;

/* Fills in record k. Returns where the next record's part of `block` begins. */
static uint32_t wgl_layer_at(const wgl_model_t *m, uint32_t k, uint32_t start, uint8_t *block, wgl_layer_t *l)
{
    wgl_tensor_t w;
    uint32_t count;
    wgl_read_record(m, k, &l->r);
    (void)wgl_read_operation(m, l->r.op, &l->op);
    (void)wgl_read_tensor(m, l->op.in[1], &w);
    l->out = w.d[0];
    l->n = w.d[1];
    count = l->out * l->n;
    if (block != NULL) {
        l->w = block + start;
        l->mw = l->w + count;
        l->b = l->mw + 2 * count;
        l->g = l->b + 3 * l->out;
    }
    return start + 3 * count + 4 * l->out;
}

static void wgl_layer(const wgl_model_t *m, uint8_t *block, uint32_t which, wgl_layer_t *l)
{
    uint32_t k, at = WGL_LEARN_HEAD;
    for (k = 0; k <= which; k++)
        at = wgl_layer_at(m, k, at, block, l);
}

uint32_t wgl_learn_memory(const wgl_model_t *m)
{
    wgl_layer_t l;
    uint32_t k, at = WGL_LEARN_HEAD;
    if (m->file == NULL || m->n_learn == 0)
        return 0;
    for (k = 0; k < m->n_learn; k++)
        at = wgl_layer_at(m, k, at, NULL, &l);
    return at;
}

bool wgl_learned(const wgl_model_t *m, uint32_t i, const uint8_t **w, const uint8_t **b)
{
    wgl_record_t r;
    wgl_layer_t l;
    uint32_t k;
    if (m->learn == NULL)
        return false;
    for (k = 0; k < m->n_learn; k++) {
        wgl_read_record(m, k, &r);
        if (r.op == i) {
            wgl_layer(m, m->learn, k, &l);
            *w = l.w;
            *b = l.b;
            return true;
        }
    }
    return false;
}

static void wgl_wr16(uint8_t *p, int32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)((uint32_t)v >> 8);
}

static void wgl_wr24(uint8_t *p, int32_t v)
{
    wgl_wr16(p, v);
    p[2] = (uint8_t)((uint32_t)v >> 16);
}

static void wgl_wr32(uint8_t *p, uint32_t v)
{
    wgl_wr16(p, (int32_t)(v & 0xFFFFu));
    wgl_wr16(p + 2, (int32_t)(v >> 16));
}

/* (a + half) >> shift, rounding down also for negative numbers. */
static int32_t wgl_round_shift(int32_t a, uint8_t shift)
{
    a += (int32_t)1 << (shift - 1);
    return a < 0 ? ~(~a >> shift) : a >> shift;
}

static int32_t wgl_clamp(int32_t v, int32_t limit)
{
    return v < -limit ? -limit : v > limit ? limit : v;
}

/* Weights and bias of the file into the block; the master weights start in the middle of their step. */
static void wgl_fill(const wgl_model_t *m, const wgl_layer_t *l)
{
    wgl_tensor_t w, b;
    const uint8_t *weights = m->file + m->weights_start;
    uint32_t count = l->out * l->n, i;
    (void)wgl_read_tensor(m, l->op.in[1], &w);
    (void)wgl_read_tensor(m, l->op.in[2], &b);
    memcpy(l->w, weights + w.offset, count);
    for (i = 0; i < count; i++)
        wgl_wr16(l->mw + 2 * i, (int32_t)(int8_t)l->w[i] * 256);
    memcpy(l->b, weights + b.offset, 3 * l->out);
    memset(l->g, 0, l->out);
}

/* From now on the model reads `mem`; a new run is needed before the next step. */
static void wgl_attach(wgl_model_t *m, uint8_t *mem)
{
    m->learn = mem;
    m->ran = false;
    m->next = 0;
}

uint8_t wgl_learn_start(wgl_model_t *m, uint8_t *mem)
{
    wgl_layer_t l;
    uint32_t k, at = WGL_LEARN_HEAD;
    wgl_attach(m, NULL);
    if (m->file == NULL || m->n_learn == 0 || mem == NULL)
        return WGL_E_LEARN;
    memset(mem, 0, WGL_LEARN_HEAD); /* no steps, nothing skipped, receipt 0 */
    for (k = 0; k < m->n_learn; k++) {
        at = wgl_layer_at(m, k, at, mem, &l);
        wgl_fill(m, &l);
    }
    wgl_attach(m, mem);
    return WGL_OK;
}

/* A saved row is one a learning step could have left behind. */
static bool wgl_row_saved_ok(const wgl_layer_t *l, uint32_t o)
{
    uint32_t i, at = o * l->n;
    int32_t bias = wgl_rd24s(l->b + 3 * o);
    for (i = 0; i < l->n; i++, at++) {
        int32_t master = wgl_rd16s(l->mw + 2 * at);
        if (master < -WGL_MASTER_LIMIT || master > WGL_MASTER_LIMIT)
            return false;
        if ((int8_t)l->w[at] != wgl_round_shift(master, 8))
            return false;
    }
    return bias >= -WGL_BIAS_LIMIT && bias <= WGL_BIAS_LIMIT
        && wgl_row_fits(wgl_row_size(l->w + o * l->n, WGL_I8, l->n), bias);
}

uint8_t wgl_learn_resume(wgl_model_t *m, uint8_t *mem)
{
    wgl_layer_t l;
    uint32_t k, o, at = WGL_LEARN_HEAD;
    wgl_attach(m, NULL);
    if (m->file == NULL || m->n_learn == 0 || mem == NULL)
        return WGL_E_LEARN;
    for (k = 0; k < m->n_learn; k++) {
        at = wgl_layer_at(m, k, at, mem, &l);
        for (o = 0; o < l.out; o++)
            if (!wgl_row_saved_ok(&l, o))
                return WGL_E_LEARN;
    }
    wgl_attach(m, mem);
    return WGL_OK;
}

/* Step 1: softmax of the logits minus the target, in 127ths, into G of the last record. */
static void wgl_gradient(const wgl_model_t *m, const wgl_layer_t *l, uint8_t target)
{
    const uint8_t *z = wgl_data(m, l->op.out);
    const uint8_t *e = wgl_data(m, l->r.table);
    bool wide = (l->op.flags & WGL_WIDE) != 0;
    int32_t top = wgl_logit(z, wide, 0), below;
    uint32_t total = 0, j;
    for (j = 1; j < l->out; j++)
        if (wgl_logit(z, wide, j) > top)
            top = wgl_logit(z, wide, j);
    for (j = 0; j < l->out; j++) {
        below = top - wgl_logit(z, wide, j);
        total += e[below > 255 ? 255 : below];
    }
    for (j = 0; j < l->out; j++) {
        int32_t p;
        below = top - wgl_logit(z, wide, j);
        p = (int32_t)(((uint32_t)e[below > 255 ? 255 : below] * 127u + total / 2) / total);
        l->g[j] = (uint8_t)(p - (j == target ? 127 : 0));
    }
}

/* (a + half) >> shift in wgl_sum_t, 24 bits on the eZ80. Every number of one weight's update fits: |g| <= 127,
 * |x| <= 128 and w_mult <= 255, so |g * x * w_mult| <= 4,145,280 < 2^23 (LAB.md, W-023). */
static wgl_sum_t wgl_round_shift24(wgl_sum_t a, uint8_t shift)
{
    a += (wgl_sum_t)1 << (shift - 1);
    return a < 0 ? ~(~a >> shift) : a >> shift;
}

/* Step 2: the gradient at the input of `l`, scaled into G of the record `before` it. A record that hands a
 * gradient back has at most 256 outputs, so the sum h stays within 128 * 127 * 256 < 2^23. */
static void wgl_back(const wgl_model_t *m, const wgl_layer_t *l, const wgl_layer_t *before)
{
    const uint8_t *y = wgl_data(m, before->op.out);
    bool relu = (before->op.flags & WGL_RELU) != 0;
    uint32_t i, o;
    for (i = 0; i < l->n; i++) {
        wgl_sum_t h = 0;
        int32_t g;
        const uint8_t *w = l->w + i;
        for (o = 0; o < l->out; o++, w += l->n)
            if (l->g[o] != 0) /* most are 0 (LAB.md, W-024) */
                h += (wgl_sum_t)(int8_t)*w * (int8_t)l->g[o];
        g = wgl_clamp(wgl_round_shift((int32_t)h * l->r.back_mult, l->r.back_shift), 127);
        before->g[i] = (uint8_t)(relu && y[i] == 0 ? 0 : g);
    }
}

/* The new master weight from the old one at mw, for g * w_mult (gw) and the input x. */
static wgl_sum_t wgl_new_master(const uint8_t *mw, wgl_sum_t gw, int8_t x, uint8_t shift)
{
    wgl_sum_t m = (wgl_sum_t)(int16_t)(uint16_t)(mw[0] | (uint16_t)mw[1] << 8);
    m -= wgl_round_shift24(gw * x, shift);
    return m < -WGL_MASTER_LIMIT24 ? -WGL_MASTER_LIMIT24 : m > WGL_MASTER_LIMIT24 ? WGL_MASTER_LIMIT24 : m;
}

/* Step 3, one row: first try it, then write it, unless it would break section 10. All in 24 bits but the bias:
 * the 32-bit arithmetic the eZ80 does in software cost 16,000 cycles a weight (LAB.md, W-006).
 *
 * Nothing changes where g or x is 0: the change rounds to 0, so the master weight, the weight and the bias stay
 * as they are. A row with g = 0 is left at once. It fits, as every row of the learn memory does (wgl_open or
 * wgl_learn_resume proved it, and every step since checked it), so the full computation would also have kept
 * it, byte for byte. In example 04, 89% of the products are 0 (LAB.md, W-024). */
static bool wgl_update_row(const wgl_layer_t *l, const int8_t *x, uint32_t o)
{
    int32_t g = (int8_t)l->g[o];
    int32_t bias;
    if (g == 0)
        return true;
    bias = wgl_clamp(wgl_rd24s(l->b + 3 * o) - wgl_round_shift(g * l->r.b_mult, l->r.b_shift),
                             WGL_BIAS_LIMIT);
    wgl_sum_t gw = (wgl_sum_t)g * l->r.w_mult;
    uint8_t shift = l->r.w_shift;
    uint8_t *w = l->w + o * l->n, *mw = l->mw + 2 * o * l->n;
    wgl_count_t n = (wgl_count_t)l->n, size = 0, i;
    for (i = 0; i < n; i++) {
        wgl_sum_t weight = x[i] == 0 ? (int8_t)w[i] : wgl_round_shift24(wgl_new_master(mw + 2 * i, gw, x[i], shift), 8);
        size += (wgl_count_t)(weight < 0 ? -weight : weight);
    }
    if (!wgl_row_fits(size, bias))
        return false;
    for (i = 0; i < n; i++) {
        wgl_sum_t master;
        if (x[i] == 0)
            continue;
        master = wgl_new_master(mw + 2 * i, gw, x[i], shift);
        mw[2 * i] = (uint8_t)master;
        mw[2 * i + 1] = (uint8_t)((unsigned int)master >> 8);
        w[i] = (uint8_t)wgl_round_shift24(master, 8);
    }
    wgl_wr24(l->b + 3 * o, bias);
    return true;
}

/* receipt = CRC-32(receipt, low byte first || x || target), x the input of the first record: all that this
 * step depended on besides the file and the block (DESIGN.md, section 13). */
static void wgl_sign(const wgl_model_t *m, uint8_t target)
{
    wgl_layer_t first;
    uint32_t crc;
    wgl_layer(m, m->learn, 0, &first);
    crc = wgl_crc32_update(0, m->learn + WGL_LEARN_RECEIPT, 4);
    crc = wgl_crc32_update(crc, wgl_data(m, first.op.in[0]), first.n);
    crc = wgl_crc32_update(crc, &target, 1);
    wgl_wr32(m->learn + WGL_LEARN_RECEIPT, crc);
}

uint8_t wgl_learn(wgl_model_t *m, uint8_t target)
{
    wgl_layer_t l, before;
    uint32_t k, o, skipped = 0;
    if (m->learn == NULL || !m->ran)
        return WGL_E_LEARN;
    wgl_layer(m, m->learn, m->n_learn - 1u, &l);
    if (target >= l.out)
        return WGL_E_ID;
    wgl_gradient(m, &l, target);
    for (k = m->n_learn - 1u; k > 0; k--) { /* all of it with the weights from before this step */
        wgl_layer(m, m->learn, k - 1, &before);
        wgl_back(m, &l, &before);
        l = before;
    }
    for (k = 0; k < m->n_learn; k++) {
        wgl_layer(m, m->learn, k, &l);
        for (o = 0; o < l.out; o++)
            if (!wgl_update_row(&l, (const int8_t *)wgl_data(m, l.op.in[0]), o))
                skipped++;
    }
    wgl_wr32(m->learn, wgl_rd32(m->learn) + 1);
    wgl_wr32(m->learn + WGL_LEARN_SKIPPED, wgl_rd32(m->learn + WGL_LEARN_SKIPPED) + skipped);
    wgl_sign(m, target);
    m->ran = false; /* the activations are stale now */
    return WGL_OK;
}
