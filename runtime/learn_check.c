/* The learn records of a file (DESIGN.md, section 11). waggle/export/learn_checks.py does the same.
 * Called after every operation has passed its own checks. */
#include <string.h>

#include "wgl_internal.h"

static bool wgl_steps_ok(const wgl_record_t *r, uint32_t k)
{
    if (r->w_mult < 1 || r->w_shift < 1 || r->w_shift > 15 || r->b_mult < 1 || r->b_shift < 1 || r->b_shift > 15)
        return false;
    if (k == 0) /* the first record hands no gradient back */
        return r->back_mult == 0 && r->back_shift == 0;
    return r->back_mult >= 1 && r->back_shift >= 1 && r->back_shift <= 22;
}

/* A LINEAR with I8 weights [out, n], a 1-D input and a bias. -128 has no place in the master weights. memchr,
 * not a loop with a 32-bit counter, which the eZ80 compares in software (LAB.md, W-027). The tensor lies inside
 * the file, so its count fits size_t, 24 bits there. */
static bool wgl_trainable_ok(const wgl_model_t *m, const wgl_op_t *op, const wgl_tensor_t *x, const wgl_tensor_t *w)
{
    if (op->n != 3 || x->ndim != 1 || w->dtype != WGL_I8)
        return false;
    return memchr(m->file + m->weights_start + w->offset, 0x80, (size_t)w->count) == NULL;
}

static bool wgl_table_ok(const wgl_model_t *m, uint16_t index)
{
    wgl_tensor_t t;
    if (index >= m->n_tensors)
        return false;
    (void)wgl_read_tensor(m, index, &t);
    return t.dtype == WGL_U8 && t.kind == WGL_WEIGHTS && t.ndim == 1 && t.d[0] == 256
        && m->file[m->weights_start + t.offset] > 0;
}

/* The last trainable output is the logits: an output of the model, or what an ARGMAX reads. */
static bool wgl_is_logits(const wgl_model_t *m, uint16_t tensor, uint32_t after)
{
    wgl_op_t op;
    uint32_t i;
    for (i = 0; i < m->n_outputs; i++)
        if (wgl_io(m, (uint32_t)m->n_inputs + i) == tensor)
            return true;
    for (i = after + 1; i < m->n_ops; i++) {
        (void)wgl_read_operation(m, i, &op);
        if (op.code == WGL_ARGMAX && op.in[0] == tensor)
            return true;
    }
    return false;
}

static bool wgl_share(const wgl_tensor_t *a, const wgl_tensor_t *b)
{
    return a->kind == b->kind && a->offset < b->offset + b->bytes && b->offset < a->offset + a->bytes;
}

/* Learning reads the input and the output after the run, so no later operation may write there. */
static bool wgl_kept(const wgl_model_t *m, uint32_t after, const wgl_tensor_t *x, const wgl_tensor_t *y)
{
    wgl_op_t op;
    wgl_tensor_t t;
    uint32_t i;
    for (i = after + 1; i < m->n_ops; i++) {
        (void)wgl_read_operation(m, i, &op);
        (void)wgl_read_tensor(m, op.out, &t);
        if (wgl_share(&t, x) || wgl_share(&t, y))
            return false;
    }
    return true;
}

/* Record k; `previous` holds the operation of the record before and is updated. */
static bool wgl_record_ok(const wgl_model_t *m, uint32_t k, uint32_t *previous, uint16_t *previous_out)
{
    wgl_record_t r;
    wgl_op_t op;
    wgl_tensor_t x, w, y;
    bool last = k + 1 == m->n_learn;
    wgl_read_record(m, k, &r);
    if (r.zero != 0 || r.op >= m->n_ops || (k > 0 && r.op <= *previous) || !wgl_steps_ok(&r, k))
        return false;
    (void)wgl_read_operation(m, r.op, &op);
    if (op.code != WGL_LINEAR)
        return false;
    (void)wgl_read_tensor(m, op.in[0], &x);
    (void)wgl_read_tensor(m, op.in[1], &w);
    (void)wgl_read_tensor(m, op.out, &y);
    if (!wgl_trainable_ok(m, &op, &x, &w))
        return false;
    /* the chain; a record that hands a gradient back adds up at most 256 products */
    if (k > 0 && (op.in[0] != *previous_out || w.d[0] > 256))
        return false;
    if (last ? !wgl_table_ok(m, r.table) || (op.flags & WGL_RELU) || !wgl_is_logits(m, op.out, r.op)
             : r.table != WGL_NONE)
        return false;
    *previous = r.op;
    *previous_out = op.out;
    return wgl_kept(m, r.op, &x, &y);
}

uint8_t wgl_check_learn(const wgl_model_t *m)
{
    uint32_t k, previous = 0;
    uint16_t previous_out = 0;
    if (m->n_learn > WGL_MAX_LEARN)
        return WGL_E_LEARN;
    for (k = 0; k < m->n_learn; k++)
        if (!wgl_record_ok(m, k, &previous, &previous_out))
            return WGL_E_LEARN;
    return WGL_OK;
}
